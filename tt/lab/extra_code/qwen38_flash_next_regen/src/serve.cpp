// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "serve.h"

#include "chat.h"
#include "json.h"
#include "sampling.h"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <netinet/in.h>
#include <optional>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

constexpr size_t header_limit = 64 * 1024;
constexpr size_t body_limit = 64 * 1024 * 1024;
constexpr size_t stop_limit = 4;
// Connections held beside the running requests, for waiting completions and probes; more wait in the listen
// backlog.
constexpr size_t connection_limit = 256;
constexpr const char *fingerprint = "tt-lab";
constexpr size_t echo_logprobs_limit = 8192; // The longest prompt whose logprobs a completion echoes.

// The length of `text` without a trailing incomplete UTF-8 sequence.
size_t utf8_complete(std::string_view text) {
    for (size_t back = 1; back <= 3 && back <= text.size(); ++back) {
        const uint8_t byte = uint8_t(text[text.size() - back]);
        if ((byte & 0xc0) == 0x80) {
            continue;
        }
        const size_t length = byte >= 0xf0 ? 4 : byte >= 0xe0 ? 3 : byte >= 0xc0 ? 2 : 1;
        return length > back ? text.size() - back : text.size();
    }
    return text.size();
}

std::string_view trim(std::string_view text) {
    const size_t begin = text.find_first_not_of(" \t\n\r");
    return begin == std::string_view::npos ? std::string_view()
                                           : text.substr(begin, text.find_last_not_of(" \t\n\r") + 1 - begin);
}

bool send_all(int fd, std::string_view data) {
    while (!data.empty()) {
        const ssize_t sent = send(fd, data.data(), data.size(), MSG_NOSIGNAL);
        if (sent < 0 && errno == EINTR) {
            continue;
        }
        if (sent <= 0) {
            return false;
        }
        data.remove_prefix(size_t(sent));
    }
    return true;
}

void send_response(int fd, int status, std::string_view body) {
    const char *reason = status == 200 ? "OK" : status == 404 ? "Not Found" : "Bad Request";
    std::string response = "HTTP/1.1 " + std::to_string(status) + " " + reason +
                           "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                           "\r\nConnection: close\r\n\r\n";
    response += body;
    send_all(fd, response);
}

std::string error_json(std::string_view message) {
    std::string out = "{\"error\":{\"message\":";
    append_json(out, message);
    return out + ",\"type\":\"invalid_request_error\"}}";
}

struct HttpRequest {
    std::string method, path, body;
};

// Parses one request from the bytes received so far on `fd`: false while it is incomplete. Answers an expected
// 100-continue once the header is in.
bool parse_request(int fd, const std::string &data, HttpRequest &request) {
    const size_t header_end = data.find("\r\n\r\n");
    if (header_end == std::string::npos) {
        if (data.size() > header_limit) {
            throw RequestError("request header too large");
        }
        return false;
    }
    const std::string_view head(data.data(), header_end);
    const std::string_view line = head.substr(0, head.find("\r\n"));
    const size_t method_end = line.find(' ');
    const size_t path_end = method_end == std::string_view::npos ? method_end : line.find(' ', method_end + 1);
    if (path_end == std::string_view::npos) {
        throw RequestError("malformed request line");
    }
    request.method = line.substr(0, method_end);
    request.path = line.substr(method_end + 1, path_end - method_end - 1);
    size_t length = 0;
    bool expect_continue = false;
    for (size_t at = line.size(); at < head.size();) {
        const size_t next = std::min(head.find("\r\n", at + 2), head.size());
        const std::string_view header = head.substr(at + 2, next - at - 2);
        at = next;
        const size_t colon = header.find(':');
        std::string name(header.substr(0, colon));
        std::transform(name.begin(), name.end(), name.begin(),
                       [](char c) { return c >= 'A' && c <= 'Z' ? char(c | 32) : c; });
        const std::string value(trim(colon == std::string_view::npos ? "" : header.substr(colon + 1)));
        if (name == "content-length") {
            char *end = nullptr;
            length = size_t(std::strtoull(value.c_str(), &end, 10));
            if (value.empty() || *end != '\0' || length > body_limit) {
                throw RequestError("invalid or too large Content-Length");
            }
        } else if (name == "expect") {
            expect_continue = value.find("100-continue") != std::string::npos;
        } else if (name == "transfer-encoding") {
            throw RequestError("chunked request bodies are not supported");
        }
    }
    request.body = data.substr(header_end + 4);
    // Later calls see more bytes, so only the call that completes the header finds the body empty.
    if (expect_continue && request.body.empty() && length) {
        send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    }
    if (request.body.size() < length) {
        return false;
    }
    request.body.resize(length);
    return true;
}

// Receives into `data` once: false when the client closed, failed or timed out.
bool receive(int fd, std::string &data) {
    std::array<char, 65536> buffer;
    const ssize_t got = recv(fd, buffer.data(), buffer.size(), 0);
    if (got <= 0) {
        return false;
    }
    data.append(buffer.data(), size_t(got));
    return true;
}

// Throws for fields whose results serve cannot honor, when present and not null, false, empty or their neutral number.
void reject_unsupported(const Json &body) {
    for (const char *key : {"prompt_logprobs", "use_beam_search", "logit_bias", "stop_token_ids", "bad_words",
                            "guided_json", "guided_regex", "guided_choice", "guided_grammar", "structured_outputs"}) {
        const Json *value = body.find(key);
        const bool off = !value || value->type == Json::Type::null ||
                         (value->type == Json::Type::boolean && !value->boolean) ||
                         (value->type == Json::Type::object && value->fields.empty()) ||
                         (value->type == Json::Type::array && value->items.empty());
        if (!off) {
            throw RequestError(std::string(key) + " is not supported");
        }
    }
    if (const Json *format = body.find("response_format"); format && format->type != Json::Type::null) {
        const Json *type = format->type == Json::Type::object ? format->find("type") : nullptr;
        if (!type || type->type != Json::Type::string || type->text != "text") {
            throw RequestError("response_format other than text is not supported");
        }
    }
    constexpr std::pair<const char *, double> neutral[] = {{"best_of", 1.0}, {"min_tokens", 0.0}, {"typical_p", 1.0}};
    for (const auto &[key, number] : neutral) {
        const Json *value = body.find(key);
        if (value && value->type != Json::Type::null &&
            !(value->type == Json::Type::number && value->number == number)) {
            throw RequestError(std::string(key) + " is not supported");
        }
    }
}

bool whole(double x) {
    return x == std::floor(x);
}

// The number `key` of `body`, or `absent` without it; throws unless `valid` holds for it.
double number_field(const Json &body, const char *key, double absent, bool (*valid)(double), const char *rule) {
    const Json *value = field(body, key, Json::Type::number, "a number");
    if (!value) {
        return absent;
    }
    if (!valid(value->number)) {
        throw RequestError(std::string(key) + " must be " + rule);
    }
    return value->number;
}

bool valid_temperature(double x) {
    return x >= 0.0 && x <= 2.0;
}

bool valid_top_p(double x) {
    return x > 0.0 && x <= 1.0;
}

bool valid_min_p(double x) {
    return x >= 0.0 && x <= 1.0;
}

bool valid_repetition_penalty(double x) {
    return x > 0.0 && x <= 2.0;
}

// A top_k as vLLM takes it, where -1 and 0 keep every token; throws `error` unless it is an integer from -1 to
// `vocabulary`.
size_t top_k_value(double top_k, size_t vocabulary, const std::string &error) {
    if (!whole(top_k) || top_k < -1.0 || top_k > double(vocabulary)) {
        throw RequestError(error + " must be an integer from -1 to " + std::to_string(vocabulary) +
                           ", where -1 and 0 keep every token");
    }
    return top_k > 0.0 ? size_t(top_k) : 0;
}

// GGUF number `key` as the decimal its converter wrote: a float32's shortest round-trip decimal, so 0.95 stays 0.95.
double gguf_decimal(const GgufFile &file, std::string_view key) {
    if (file.find(key)->type != GgufType::f32) {
        return file.number(key);
    }
    char text[32];
    *std::to_chars(text, text + sizeof(text) - 1, float(file.number(key))).ptr = '\0';
    return std::strtod(text, nullptr);
}

// The request's sampling and logprobs settings over `vocabulary` logits. Fields the request leaves out or sets to null
// take the server's `defaults`, as vLLM takes its default sampling parameters.
SamplingParams sampling_params(const Json &body, bool chat, size_t vocabulary, const SamplingParams &defaults) {
    SamplingParams params;
    params.temperature = number_field(body, "temperature", defaults.temperature, valid_temperature, "from 0 to 2");
    params.top_p = number_field(body, "top_p", defaults.top_p, valid_top_p, "above 0 and at most 1");
    const Json *top_k = field(body, "top_k", Json::Type::number, "a number");
    params.top_k = top_k ? top_k_value(top_k->number, vocabulary, "top_k") : defaults.top_k;
    params.min_p = number_field(body, "min_p", defaults.min_p, valid_min_p, "from 0 to 1");
    params.presence_penalty =
        number_field(body, "presence_penalty", 0.0, [](double x) { return x >= -2.0 && x <= 2.0; }, "from -2 to 2");
    params.frequency_penalty =
        number_field(body, "frequency_penalty", 0.0, [](double x) { return x >= -2.0 && x <= 2.0; }, "from -2 to 2");
    params.repetition_penalty = number_field(body, "repetition_penalty", defaults.repetition_penalty,
                                             valid_repetition_penalty, "above 0 and at most 2");
    if (const Json *seed = field(body, "seed", Json::Type::number, "a number")) {
        if (!whole(seed->number) || std::fabs(seed->number) > 0x1p53) {
            throw RequestError("seed must be an integer from -2^53 to 2^53");
        }
        params.seeded = true;
        params.seed = uint64_t(int64_t(seed->number));
    }
    const auto top_count = [](double x) { return whole(x) && x >= 0.0 && x <= double(sampling_top_logprobs); };
    if (!chat) {
        if (body.find("top_logprobs")) {
            throw RequestError("top_logprobs is for chat; completions take an integer logprobs");
        }
        const Json *logprobs = field(body, "logprobs", Json::Type::number, "an integer");
        params.logprobs = logprobs != nullptr;
        params.top_logprobs = size_t(number_field(body, "logprobs", 0.0, top_count, "an integer from 0 to 20"));
        return params;
    }
    const Json *logprobs = field(body, "logprobs", Json::Type::boolean, "a boolean");
    params.logprobs = logprobs && logprobs->boolean;
    if (field(body, "top_logprobs", Json::Type::number, "a number") && !params.logprobs) {
        throw RequestError("top_logprobs needs logprobs set to true");
    }
    params.top_logprobs = size_t(number_field(body, "top_logprobs", 0.0, top_count, "an integer from 0 to 20"));
    return params;
}

void append_float(std::string &out, float value) {
    char text[32];
    out.append(text, std::to_chars(text, text + sizeof(text), value).ptr);
}

// A running completion's sampler and, with logprobs, each content token's own logprob then its top_logprobs, and where
// its text begins in `content` in bytes and in codepoints. With echo, the prompt tokens after the first are logged
// likewise, and prompt_chars holds where each prompt token's text begins in codepoints, then the prompt's length.
struct ServePicks {
    Sampler sampler;
    std::vector<TokenLogprob> logged, prompt_logged;
    std::vector<size_t> offsets, chars, prompt_chars;

    ServePicks(size_t max_tokens, size_t vocabulary) : sampler(vocabulary) {
        logged.reserve(max_tokens * (1 + sampling_top_logprobs));
        offsets.reserve(max_tokens);
        chars.reserve(max_tokens);
        prompt_logged.reserve(echo_logprobs_limit * (1 + sampling_top_logprobs));
        prompt_chars.reserve(echo_logprobs_limit + 1);
    }
    ServePicks(const ServePicks &) = delete;
    ServePicks &operator=(const ServePicks &) = delete;
};

// The tokens of the completion prompt: a string or token ids below `vocabulary`, alone or in an array of one.
std::vector<int32_t> prompt_tokens(const Json &body, const Tokenizer &tokenizer, size_t vocabulary) {
    const Json *prompt = body.find("prompt");
    if (prompt && prompt->type == Json::Type::array && prompt->items.size() == 1 &&
        prompt->items[0].type != Json::Type::number) {
        prompt = &prompt->items[0];
    }
    if (prompt && prompt->type == Json::Type::string) {
        return tokenizer.encode(prompt->text);
    }
    if (!prompt || prompt->type != Json::Type::array) {
        throw RequestError("prompt must be a string or token ids, alone or in an array of one");
    }
    std::vector<int32_t> tokens;
    for (const Json &id : prompt->items) {
        if (id.type != Json::Type::number || !whole(id.number) || id.number < 0.0 || id.number >= double(vocabulary)) {
            throw RequestError("prompt token ids must be integers from 0 to " + std::to_string(vocabulary - 1));
        }
        tokens.push_back(int32_t(id.number));
    }
    return tokens;
}

// The completion budget a request asks for, if any: chat's max_completion_tokens before max_tokens, as vLLM takes them.
std::optional<size_t> requested_limit(const Json &body, bool chat, size_t max_tokens) {
    const Json *value = chat ? field(body, "max_completion_tokens", Json::Type::number, "a number") : nullptr;
    if (!value) {
        value = field(body, "max_tokens", Json::Type::number, "a number");
    }
    if (!value) {
        return std::nullopt;
    }
    if (value->number < 1 || value->number > double(max_tokens) || value->number != std::floor(value->number)) {
        throw RequestError("max_tokens must be an integer from 1 to the server's -n of " + std::to_string(max_tokens));
    }
    return size_t(value->number);
}

// The completion budget of a prompt of `prompt` tokens in `context` positions: the requested one, or else -n capped
// to the positions left. Throws vLLM's messages when they do not fit.
size_t turn_limit(std::optional<size_t> requested, size_t max_tokens, size_t prompt, size_t context) {
    if (prompt == 0) {
        throw RequestError("the prompt must have at least one token");
    }
    if (prompt >= context) {
        throw RequestError("This model's maximum context length is " + std::to_string(context) +
                           " tokens. However, your request has " + std::to_string(prompt) +
                           " input tokens. Please reduce the length of the input messages.");
    }
    if (requested && *requested > context - prompt) {
        throw RequestError("'max_tokens' or 'max_completion_tokens' is too large: " + std::to_string(*requested) +
                           ". This model's maximum context length is " + std::to_string(context) +
                           " tokens and your request has " + std::to_string(prompt) + " input tokens (" +
                           std::to_string(*requested) + " > " + std::to_string(context) + " - " +
                           std::to_string(prompt) + ").");
    }
    return requested ? *requested : std::min(max_tokens, context - prompt);
}

std::vector<std::string> stop_strings(const Json &body) {
    const Json *stop = body.find("stop");
    std::vector<std::string> out;
    if (!stop || stop->type == Json::Type::null) {
        return out;
    }
    if (stop->type != Json::Type::string && stop->type != Json::Type::array) {
        throw RequestError("stop must be a string or an array of strings");
    }
    if (stop->type == Json::Type::string) {
        out.push_back(stop->text);
    }
    for (const Json &item : stop->type == Json::Type::array ? stop->items : std::vector<Json>()) {
        if (item.type != Json::Type::string) {
            throw RequestError("stop must be a string or an array of strings");
        }
        out.push_back(item.text);
    }
    const bool empty = std::any_of(out.begin(), out.end(), [](const std::string &s) { return s.empty(); });
    if (out.size() > stop_limit || empty) {
        throw RequestError("stop must hold at most four nonempty strings");
    }
    return out;
}

// What requests read of the server: its configuration, the model's tokenizer and chat template, and the engine's
// vocabulary and prompt logits.
struct Serving {
    const ServeConfig &config;
    const Tokenizer &tokenizer;
    const ChatTemplate &chat_template;
    size_t vocabulary;
    SamplingParams sampling; // A request's defaults
    bool prompt_logits;      // Whether echoed completions may ask for logprobs
};

// One client connection and its completion.
struct ServeRequest {
    const Serving &serving;
    const Tokenizer &tokenizer;
    const ServeConfig &config;
    int client = -1;
    bool chat = false, stream = false, stream_usage = false, stopped = false, connected = false, echo = false;
    bool ignore_eos = false; // The end-of-sequence tokens do not end generation.
    std::string id, model;
    long long created = 0;
    std::vector<int32_t> tokens;
    std::vector<std::string> stops;
    size_t hold = 0, limit = 0, completion_tokens = 0, reasoning_sent = 0, content_sent = 0;
    // Picks so far and the last, which a stop token leaves unemitted.
    size_t picked = 0;
    int32_t picked_token = -1;
    std::chrono::steady_clock::time_point admitted;
    double first_token = 0; // Seconds from admission to the first token.
    // A chat's `content` is the part of its reply's content a stream can send.
    std::string content, event, echo_text;
    std::unique_ptr<ChatReply> reply;
    // Calls are reported with tools and tool_choice auto.
    bool parse_tools = false, parallel_tools = true;
    size_t calls_sent = 0;
    std::array<char, 8192> decoded{};
    SamplingParams sampling;
    uint64_t entropy = 0;
    ServePicks *picks = nullptr; // While running
    // How many logged tokens a stream has sent, and the content bytes and codepoints counted for text offsets.
    size_t logged_sent = 0, counted_bytes = 0, counted_chars = 0;

    explicit ServeRequest(const Serving &server)
        : serving(server), tokenizer(server.tokenizer), config(server.config) {}
    ServeRequest(const ServeRequest &) = delete;
    ServeRequest &operator=(const ServeRequest &) = delete;

    ~ServeRequest() {
        close_client();
    }

    void close_client() {
        if (client >= 0) {
            close(client);
            client = -1;
        }
    }

    void start_event() {
        event = "data: {\"id\":\"" + id + "\",\"object\":\"" + (chat ? "chat.completion.chunk" : "text_completion") +
                "\",\"created\":" + std::to_string(created) + ",\"system_fingerprint\":\"" + fingerprint +
                "\",\"model\":";
        append_json(event, model);
        event += ",\"choices\":";
    }

    // Counts the stop token that ended the turn among the completion tokens, as vLLM does.
    std::string usage_json() const {
        return "\"usage\":{\"prompt_tokens\":" + std::to_string(tokens.size()) +
               ",\"completion_tokens\":" + std::to_string(picked) +
               ",\"total_tokens\":" + std::to_string(tokens.size() + picked) + "}";
    }

    // True once the client closed its side or the connection failed.
    bool client_gone() const {
        char byte = 0;
        const ssize_t got = recv(client, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
        return got == 0 || (got < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
    }

    void append_token(std::string &out, int32_t token, bool bytes) {
        const std::string_view text(decoded.data(), tokenizer.decode_to(token, decoded.data(), decoded.size(), true));
        append_json(out, text);
        if (!bytes) {
            return;
        }
        out += ",\"bytes\":[";
        for (size_t i = 0; i < text.size(); ++i) {
            out += (i ? "," : "") + std::to_string(uint8_t(text[i]));
        }
        out += "]";
    }

    // A logprob as JSON, which has no infinities; OpenAI reports -9999 for the least likely tokens.
    static float finite(float logprob) {
        return std::max(logprob, -9999.0f);
    }

    // Appends `text`, or null when it is empty as vLLM's is, as JSON.
    static void append_text_or_null(std::string &out, std::string_view text) {
        if (text.empty()) {
            out += "null";
        } else {
            append_json(out, text);
        }
    }

    // Appends `text` as both the reasoning field of vLLM's chat messages and deltas and the reasoning_content field
    // that older vLLM wrote.
    static void append_reasoning(std::string &out, std::string_view text) {
        out += "\"reasoning\":";
        append_text_or_null(out, text);
        out += ",\"reasoning_content\":";
        append_text_or_null(out, text);
    }

    // Appends an unclosed chat logprob object for `entry`.
    void append_chat_logprob(std::string &out, TokenLogprob entry) {
        out += "{\"token\":";
        append_token(out, entry.token, true);
        out += ",\"logprob\":";
        append_float(out, finite(entry.logprob));
    }

    // Appends the logprobs field and a comma for the unsent logged tokens: a chat's all, a completion's those that
    // begin before `end` in `content`.
    void append_logprobs(std::string &out, size_t end) {
        const size_t stride = 1 + sampling.top_logprobs;
        size_t last = chat ? picks->offsets.size() : logged_sent;
        while (last < picks->offsets.size() && picks->offsets[last] < end) {
            ++last;
        }
        const std::span<const TokenLogprob> all(picks->logged);
        if (chat) {
            out += "\"logprobs\":{\"content\":[";
            for (size_t i = logged_sent; i < last; ++i) {
                out += i > logged_sent ? "," : "";
                append_chat_logprob(out, all[i * stride]);
                out += ",\"top_logprobs\":[";
                for (size_t j = 1; j < stride; ++j) {
                    out += j > 1 ? "," : "";
                    append_chat_logprob(out, all[i * stride + j]);
                    out += "}";
                }
                out += "]}";
            }
            out += "]},";
        } else {
            // With echo, the prompt's rows lead, the first without logprobs.
            const size_t echoed = echo ? tokens.size() : 0, rows = echoed + last - logged_sent;
            const size_t shift = echo ? picks->prompt_chars[echoed] : 0;
            const auto logged = [&](size_t k) -> const TokenLogprob * {
                if (k >= echoed) {
                    return &all[(logged_sent + k - echoed) * stride];
                }
                return k ? &picks->prompt_logged[(k - 1) * stride] : nullptr;
            };
            out += "\"logprobs\":{\"tokens\":[";
            for (size_t k = 0; k < rows; ++k) {
                out += k ? "," : "";
                append_token(out, k < echoed ? tokens[k] : logged(k)->token, false);
            }
            out += "],\"token_logprobs\":[";
            for (size_t k = 0; k < rows; ++k) {
                out += k ? "," : "";
                if (logged(k)) {
                    append_float(out, finite(logged(k)->logprob));
                } else {
                    out += "null";
                }
            }
            out += "],\"top_logprobs\":[";
            for (size_t k = 0; k < rows; ++k) {
                out += k ? "," : "";
                const TokenLogprob *row = logged(k);
                if (!row) {
                    out += "null";
                    continue;
                }
                out += "{";
                for (size_t j = 1; j < stride; ++j) {
                    out += j > 1 ? "," : "";
                    append_token(out, row[j].token, false);
                    out += ":";
                    append_float(out, finite(row[j].logprob));
                }
                out += "}";
            }
            out += "],\"text_offset\":[";
            for (size_t k = 0; k < rows; ++k) {
                const size_t chars =
                    k < echoed ? picks->prompt_chars[k] : shift + picks->chars[logged_sent + k - echoed];
                out += (k ? "," : "") + std::to_string(chars);
            }
            out += "]},";
        }
        logged_sent = last;
    }

    // Streams the unsent bytes of `text`, the reasoning or the content, holding back an incomplete UTF-8 sequence and,
    // unless `final`, bytes that may begin a stop string. A chat's events carry its unsent logprobs.
    void flush(std::string_view text, size_t &sent, bool final) {
        size_t end = text.size();
        if (!final) {
            end = utf8_complete(text.substr(0, end - std::min(hold, end - sent)));
        }
        if (end <= sent || !stream) {
            return;
        }
        start_event();
        const std::string_view delta = text.substr(sent, end - sent);
        if (!chat) {
            event += "[{\"index\":0,\"text\":";
            append_json(event, delta);
        } else if (&sent == &reasoning_sent) {
            event += "[{\"index\":0,\"delta\":{";
            append_reasoning(event, delta);
        } else {
            event += "[{\"index\":0,\"delta\":{\"content\":";
            append_json(event, delta);
        }
        event += chat ? "}," : ",";
        if (sampling.logprobs && (chat || &sent == &content_sent)) {
            append_logprobs(event, end);
        }
        event += "\"finish_reason\":null}]}\n\n";
        sent = end;
        connected = connected && send_all(client, event);
    }

    // The reply's tool calls that the response reports.
    size_t reported_calls() const {
        if (!parse_tools) {
            return 0;
        }
        return parallel_tools ? reply->calls().size() : std::min(reply->calls().size(), size_t(1));
    }

    std::string tool_call_json(size_t index) const {
        std::string out = "{\"id\":\"call_" + id.substr(id.find('-') + 1) + "_" + std::to_string(index) +
                          "\",\"type\":\"function\",\"function\":{\"name\":";
        append_json(out, reply->calls()[index].name);
        out += ",\"arguments\":";
        append_json(out, reply->calls()[index].arguments);
        return out + "}}";
    }

    // Streams the reported tool calls not yet sent.
    void send_tool_calls() {
        for (; calls_sent < reported_calls() && stream; ++calls_sent) {
            start_event();
            event += "[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" + std::to_string(calls_sent) + "," +
                     tool_call_json(calls_sent).substr(1) + "]},\"finish_reason\":null}]}\n\n";
            connected = connected && send_all(client, event);
        }
    }

    void begin(const HttpRequest &request, bool is_chat, size_t &requests) {
        const Json body = parse_json(request.body);
        if (body.type != Json::Type::object) {
            throw RequestError("the request body must be a JSON object");
        }
        reject_unsupported(body);
        const SamplingParams request_sampling = sampling_params(body, is_chat, serving.vocabulary, serving.sampling);
        const Json *echoing = field(body, "echo", Json::Type::boolean, "a boolean");
        const bool request_echo = echoing && echoing->boolean;
        const Json *n = field(body, "n", Json::Type::number, "a number");
        if (n && n->number != 1) {
            throw RequestError("only n = 1 is supported");
        }
        const Json *name = field(body, "model", Json::Type::string, "a string");
        const Json *streaming = field(body, "stream", Json::Type::boolean, "a boolean");
        const Json *request_ignore_eos = field(body, "ignore_eos", Json::Type::boolean, "a boolean");
        const std::optional<size_t> requested = requested_limit(body, is_chat, config.max_tokens);
        std::vector<std::string> request_stops = stop_strings(body);
        const ChatRequest request_chat = is_chat ? chat_request(body) : ChatRequest();
        if (request_echo && (is_chat || (streaming && streaming->boolean))) {
            throw RequestError("echo is supported for completions without stream");
        }
        if (request_echo && request_sampling.logprobs && !serving.prompt_logits) {
            throw RequestError(std::string("echo with logprobs is not supported ") +
                               (config.users ? "with users" : "over one context") + " by this model");
        }
        bool request_usage = false;
        if (const Json *options = field(body, "stream_options", Json::Type::object, "an object")) {
            const Json *usage = field(*options, "include_usage", Json::Type::boolean, "a boolean");
            request_usage = usage && usage->boolean;
        }
        ChatPrompt prompt;
        try {
            prompt = is_chat ? serving.chat_template.render(request_chat, body) : ChatPrompt();
            tokens = is_chat ? tokenizer.encode(prompt.text) : prompt_tokens(body, tokenizer, serving.vocabulary);
            echo_text.clear();
            for (size_t i = 0; request_echo && i < tokens.size(); ++i) {
                echo_text.append(decoded.data(), tokenizer.decode_to(tokens[i], decoded.data(), decoded.size(), true));
            }
        } catch (const RequestError &) {
            throw;
        } catch (const std::runtime_error &error) {
            throw RequestError(error.what());
        }
        if (is_chat && !prompt.reply) {
            throw std::logic_error("the chat template rendered no reply parser");
        }
        const size_t request_limit = turn_limit(requested, config.max_tokens, tokens.size(), config.context);
        if (request_echo && request_sampling.logprobs && tokens.size() > echo_logprobs_limit) {
            throw RequestError("echo with logprobs takes prompts of up to " + std::to_string(echo_logprobs_limit) +
                               " tokens");
        }
        chat = is_chat;
        echo = request_echo;
        stream = streaming && streaming->boolean;
        stream_usage = stream && request_usage;
        ignore_eos = request_ignore_eos && request_ignore_eos->boolean;
        parse_tools = request_chat.tools.type != Json::Type::null && !request_chat.tool_choice_none;
        parallel_tools = request_chat.parallel_tool_calls;
        stopped = false;
        connected = true;
        model = name ? name->text : std::string(config.model);
        id = (is_chat ? "chatcmpl-" : "cmpl-") + std::to_string(++requests);
        created = (long long)std::time(nullptr);
        stops = std::move(request_stops);
        hold = 0;
        for (const std::string &stop : stops) {
            hold = std::max(hold, stop.size() - 1);
        }
        limit = request_limit;
        completion_tokens = reasoning_sent = content_sent = picked = calls_sent = 0;
        first_token = 0;
        content.clear();
        reply = std::move(prompt.reply);
        sampling = request_sampling;
        entropy = uint64_t(std::chrono::system_clock::now().time_since_epoch().count()) ^ requests;
        logged_sent = counted_bytes = counted_chars = 0;
    }

    // Starts running with `running_picks`.
    void begin_picks(ServePicks &running_picks) {
        picks = &running_picks;
        picks->sampler.begin(sampling, tokens, entropy);
        picks->logged.clear();
        picks->offsets.clear();
        picks->chars.clear();
        picks->prompt_logged.clear();
        picks->prompt_chars.clear();
        if (!prompt_logits()) {
            return;
        }
        size_t chars = 0;
        for (const int32_t token : tokens) {
            picks->prompt_chars.push_back(chars);
            const size_t size = tokenizer.decode_to(token, decoded.data(), decoded.size(), true);
            for (size_t i = 0; i < size; ++i) {
                chars += (uint8_t(decoded[i]) & 0xc0) != 0x80;
            }
        }
        picks->prompt_chars.push_back(chars);
    }

    // Whether the engine returns the likeliest logits of each prompt position, for echoed prompt logprobs.
    bool prompt_logits() const {
        return echo && sampling.logprobs;
    }

    // Logs the logprob of prompt token position + 1 and the top_logprobs of `position` from its likeliest logits.
    void log_prompt(size_t position, const TopLogits &top) {
        const size_t stride = 1 + sampling.top_logprobs;
        if (picks->prompt_logged.size() != position * stride || top.count < sampling.top_logprobs) {
            throw std::logic_error("prompt logits arrive out of order or short");
        }
        picks->prompt_logged.push_back({tokens[position + 1], float(double(top.target) - top.normalizer)});
        for (size_t j = 0; j < sampling.top_logprobs; ++j) {
            picks->prompt_logged.push_back({top.top[j].token, float(double(top.top[j].logit) - top.normalizer)});
        }
    }

    // The next token from its greedy token and the full or the likeliest logits.
    int32_t pick(const uint16_t *logits, const TopLogits *top, int32_t greedy) {
        ++picked;
        picked_token = top ? picks->sampler.pick_top(*top, greedy) : picks->sampler.pick(logits, greedy);
        return picked_token;
    }

    // Logs `token`, the last pick, whose text begins at byte `previous` of `content`.
    void log_pick(int32_t token, size_t previous) {
        picks->logged.push_back({token, picks->sampler.logprob()});
        picks->logged.insert(picks->logged.end(), picks->sampler.top().begin(), picks->sampler.top().end());
        picks->offsets.push_back(previous);
        for (; counted_bytes < previous; ++counted_bytes) {
            counted_chars += (uint8_t(content[counted_bytes]) & 0xc0) != 0x80;
        }
        picks->chars.push_back(counted_chars);
    }

    // What this request's picks read beside the greedy token.
    LogitsNeed logits_need() const {
        if (!sampling_needs_logits(sampling)) {
            return LogitsNeed::greedy;
        }
        if (!sampling_top_suffices(sampling)) {
            return LogitsNeed::full;
        }
        return sampling.logprobs ? LogitsNeed::top_sum : LogitsNeed::top;
    }

    // Begins a completion from `request`, numbered from `requests`, or answers any other request: true for a
    // completion.
    bool take(const HttpRequest &request, size_t &requests) {
        const bool is_chat = request.path == "/v1/chat/completions";
        if (request.method == "POST" && (is_chat || request.path == "/v1/completions")) {
            begin(request, is_chat, requests);
            return true;
        }
        if (request.method == "GET" && request.path == "/health") {
            send_response(client, 200, "{\"status\":\"ok\"}");
        } else if (request.method == "GET" && request.path == "/v1/models") {
            std::string body = "{\"object\":\"list\",\"data\":[{\"id\":";
            append_json(body, config.model);
            send_response(client, 200,
                          body + ",\"object\":\"model\",\"owned_by\":\"tt-lab\",\"max_model_len\":" +
                              std::to_string(config.context) + "}]}");
        } else {
            send_response(client, 404, error_json("unknown endpoint " + request.method + " " + request.path));
        }
        return false;
    }

    // Sends a stream's response head and, for chat, its assistant role. A client times its first token from the first
    // chunk, so this waits for that token.
    void open_stream() {
        if (stream) {
            connected = send_all(client, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: "
                                         "no-cache\r\nConnection: close\r\n\r\n");
        }
        if (stream && chat) {
            start_event();
            event += "[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
            connected = connected && send_all(client, event);
        }
    }

    bool emit(int32_t token) {
        ++completion_tokens;
        if (completion_tokens == 1) {
            first_token = std::chrono::duration<double>(std::chrono::steady_clock::now() - admitted).count();
            open_stream();
        }
        connected = connected && !client_gone();
        if (!connected) {
            return false;
        }
        const std::string_view piece(decoded.data(), tokenizer.decode_to(token, decoded.data(), decoded.size(), true));
        const size_t previous = content.size();
        // A chat logs every token of the last pick, as vLLM's chat logprobs cover every generated token; a completion
        // logs it unless a stop string cut all its text.
        if (chat) {
            reply->read(token, piece);
            if (sampling.logprobs) {
                log_pick(token, previous);
            }
            flush(reply->reasoning(), reasoning_sent, false);
            take_content(reply->content(false), previous);
        } else {
            take_content(content + std::string(piece), previous);
            if (sampling.logprobs && (!stopped || content.size() > previous)) {
                log_pick(token, previous);
            }
        }
        flush(content, content_sent, stopped);
        send_tool_calls();
        return !stopped;
    }

    // Takes `text`, which extends `content` from byte `from` on, into `content` up to its first stop string.
    void take_content(std::string text, size_t from) {
        for (const std::string &stop : stops) {
            const size_t at = text.find(stop, from >= stop.size() ? from - stop.size() + 1 : 0);
            if (at != std::string::npos) {
                text.resize(at);
                stopped = true;
                break;
            }
        }
        content = std::move(text);
    }

    void end_turn() {
        // Logprobs end with the stop token that ended the turn, as vLLM's do.
        if (sampling.logprobs && picked > completion_tokens) {
            log_pick(picked_token, content.size());
        }
        if (chat) {
            reply->end();
        }
        if (chat && !stopped) {
            take_content(reply->content(true), 0);
        }
        const bool ended = stopped || completion_tokens < limit;
        const char *finish = !ended ? "length" : reported_calls() == 0 ? "stop" : "tool_calls";
        if (completion_tokens == 0) {
            open_stream();
        }
        if (stream) {
            flush(chat ? reply->reasoning() : "", reasoning_sent, true);
            flush(content, content_sent, true);
            send_tool_calls();
            start_event();
            event += chat ? "[{\"index\":0,\"delta\":{}," : "[{\"index\":0,\"text\":\"\",";
            if (sampling.logprobs && logged_sent < picks->offsets.size()) {
                append_logprobs(event, content.size() + 1);
            }
            event += "\"finish_reason\":\"" + std::string(finish) + "\"}]}\n\n";
            connected = connected && send_all(client, event);
            if (stream_usage) {
                start_event();
                event += "[]," + usage_json() + "}\n\n";
                connected = connected && send_all(client, event);
            }
            connected = connected && send_all(client, "data: [DONE]\n\n");
        } else {
            std::string body = "{\"id\":\"" + id + "\",\"object\":\"" + (chat ? "chat.completion" : "text_completion") +
                               "\",\"created\":" + std::to_string(created) + ",\"system_fingerprint\":\"" +
                               fingerprint + "\",\"model\":";
            append_json(body, model);
            body += ",\"choices\":[{\"index\":0,";
            if (chat) {
                body += "\"message\":{\"role\":\"assistant\",\"content\":";
                append_text_or_null(body, content);
                body += ",";
                append_reasoning(body, reply->reasoning());
                for (size_t i = 0; i < reported_calls(); ++i) {
                    body +=
                        (i ? "," : ",\"tool_calls\":[") + tool_call_json(i) + (i + 1 == reported_calls() ? "]" : "");
                }
                body += "},";
            } else {
                body += "\"text\":";
                append_json(body, echo ? echo_text + content : content);
                body += ",";
            }
            if (sampling.logprobs) {
                append_logprobs(body, content.size() + 1);
            }
            body += "\"finish_reason\":\"" + std::string(finish) + "\"}]," + usage_json() + "}";
            send_response(client, 200, body);
        }
        std::fprintf(stderr, "serve: %s finished (%s) after %zu tokens, the first %.3f s after admission%s\n",
                     id.c_str(), finish, completion_tokens, first_token, connected ? "" : "; the client disconnected");
        close_client();
    }
};

// Accepts the next connection on `listener`, with send and receive timeouts of `seconds`.
int accept_client(int listener, long seconds) {
    for (;;) {
        const int client = accept(listener, nullptr, nullptr);
        if (client < 0 && errno == EINTR) {
            continue;
        }
        if (client < 0) {
            throw std::runtime_error(std::string("accept failed: ") + std::strerror(errno));
        }
        const timeval timeout{.tv_sec = seconds, .tv_usec = 0};
        setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        // A client that stops reading ends its turn instead of blocking the server.
        setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        return client;
    }
}

// Client connections from accept to response. A request other than a completion is answered once it arrives, also
// between decode steps and prefill ticks, and a completion waits until the server starts it, oldest first. The listener
// refuses connections until the model has loaded, and holds them in its backlog while every connection here is in use.
struct Clients {
    enum class State {
        idle,
        reading, // Accepted, its request not yet complete.
        waiting, // A completion the server has not started.
        running
    };
    int listener = -1;
    bool listening = false;
    long timeout_seconds = 0;
    size_t requests = 0, arrivals = 0;
    std::deque<ServeRequest> slots;
    std::vector<State> states;
    std::vector<size_t> arrived;
    std::vector<std::string> received;
    std::vector<pollfd> polls;

    // `seconds` bounds each send, after which a client counts as gone.
    Clients(const Serving &serving, size_t capacity, long seconds)
        : timeout_seconds(seconds), states(capacity, State::idle), arrived(capacity), received(capacity) {
        for (size_t c = 0; c < capacity; ++c) {
            slots.emplace_back(serving);
            received[c].reserve(header_limit);
        }
        polls.reserve(capacity + 1);
    }

    ~Clients() {
        if (listener >= 0) {
            close(listener);
        }
    }

    size_t none() const {
        return slots.size();
    }

    void release(size_t c) {
        slots[c].close_client();
        states[c] = State::idle;
    }

    // Moves connection c's received bytes on: a completion waits, any other request is answered and its connection
    // freed.
    void parse(size_t c) {
        try {
            HttpRequest request;
            if (!parse_request(slots[c].client, received[c], request)) {
                return;
            }
            if (slots[c].take(request, requests)) {
                states[c] = State::waiting;
                arrived[c] = arrivals++;
                return;
            }
        } catch (const RequestError &error) {
            std::fprintf(stderr, "serve: rejected a request: %s\n", error.what());
            send_response(slots[c].client, 400, error_json(error.what()));
        }
        release(c);
    }

    size_t slot_of(int fd) const {
        size_t c = 0;
        while (slots[c].client != fd) {
            ++c;
        }
        return c;
    }

    // Accepts into a free connection and receives on reading ones, waiting for one of them with `wait`. Returns
    // whether any was ready.
    bool receive_all(bool wait) {
        const auto idle = std::find(states.begin(), states.end(), State::idle);
        polls.clear();
        if (idle != states.end()) {
            polls.push_back({listener, POLLIN, 0});
        }
        for (size_t c = 0; c < slots.size(); ++c) {
            if (states[c] == State::reading) {
                polls.push_back({slots[c].client, POLLIN, 0});
            }
        }
        if (polls.empty() || poll(polls.data(), polls.size(), wait ? -1 : 0) <= 0) {
            return false;
        }
        for (const pollfd &ready : polls) {
            if (!(ready.revents & (POLLIN | POLLHUP | POLLERR))) {
                continue;
            }
            if (ready.fd == listener) {
                const size_t c = size_t(idle - states.begin());
                slots[c].client = accept_client(listener, timeout_seconds);
                states[c] = State::reading;
                received[c].clear();
                continue;
            }
            const size_t c = slot_of(ready.fd);
            if (receive(ready.fd, received[c])) {
                parse(c);
            } else {
                release(c);
            }
        }
        return true;
    }

    // Accepts and receives until nothing is ready, first waiting for a connection or bytes with `block`. The first
    // call, once the model has loaded, starts listening.
    void receive_ready(bool block) {
        // Clients beyond the free connections wait in the backlog: one that overflows it retries its connection
        // seconds later, or is reset.
        if (!listening && listen(listener, SOMAXCONN) != 0) {
            throw std::runtime_error(std::string("listen failed: ") + std::strerror(errno));
        }
        if (!listening) {
            listening = true;
            std::fprintf(stderr, "serve: accepting requests\n");
        }
        // A pass accepts one connection, so passes continue while any is ready and requests that arrived together
        // are started together.
        bool wait = block;
        while (receive_all(wait)) {
            wait = false;
        }
    }

    // The waiting completion that arrived first, or none(). Frees waiting completions whose client left.
    size_t next_waiting() {
        for (;;) {
            size_t first = none();
            for (size_t c = 0; c < slots.size(); ++c) {
                if (states[c] == State::waiting && (first == none() || arrived[c] < arrived[first])) {
                    first = c;
                }
            }
            if (first == none() || !slots[first].client_gone()) {
                return first;
            }
            std::fprintf(stderr, "serve: %s skipped; the client disconnected before it started\n",
                         slots[first].id.c_str());
            release(first);
        }
    }

    // Starts waiting completion c with `picks`.
    ServeRequest &start(size_t c, ServePicks &picks) {
        states[c] = State::running;
        slots[c].admitted = std::chrono::steady_clock::now();
        slots[c].begin_picks(picks);
        return slots[c];
    }

    void end(size_t c) {
        slots[c].end_turn();
        release(c);
    }
};

// Where chat request `request` starts its reply (see ChatTurn), or zero for a completion.
size_t chat_checkpoint(const Serving &serving, const ServeRequest &request) {
    return request.chat ? serving.chat_template.checkpoint(request.tokens) : 0;
}

// Serves one context, one request at a time.
struct Server {
    const Serving &serving;
    Clients clients;
    ServePicks picks;
    size_t current = 0;
    bool chunked; // Chat prompts run through chunked prefill.

    Server(const Serving &server_serving, bool chunked_prefill)
        : serving(server_serving), clients(serving, connection_limit, 30),
          picks(serving.config.max_tokens, serving.vocabulary), chunked(chunked_prefill) {}

    ChatTurn next_turn(std::vector<int32_t> &context) {
        clients.receive_ready(false);
        for (current = clients.next_waiting(); current == clients.none(); current = clients.next_waiting()) {
            clients.receive_ready(true);
        }
        return extend_or_replace(clients.start(current, picks), context);
    }

    bool emit(int32_t token) {
        clients.receive_ready(false);
        return clients.slots[current].emit(token);
    }

    // Logs the running completion, if any, when generation fails.
    void log_failure() const {
        if (clients.states[current] != Clients::State::running) {
            return;
        }
        const ServeRequest &request = clients.slots[current];
        std::fprintf(stderr, "serve: %s failed after %zu generated tokens on %zu prompt tokens\n", request.id.c_str(),
                     request.completion_tokens, request.tokens.size());
    }

    ChatTurn extend_or_replace(const ServeRequest &request, std::vector<int32_t> &context) {
        const std::vector<int32_t> &tokens = request.tokens;
        const size_t checkpoint = chat_checkpoint(serving, request);
        // With chunked prefill, a chat turn prefills the same way whether or not the previous turn is still live, so
        // its reply does not depend on what the server ran before it.
        const bool extends = !(chunked && checkpoint) && !request.prompt_logits() && !context.empty() &&
                             tokens.size() > context.size() &&
                             std::equal(context.begin(), context.end(), tokens.begin());
        std::fprintf(stderr, "serve: %s %s, %zu prompt tokens, %zu reused from the context\n", request.id.c_str(),
                     request.stream ? "streaming" : "complete", tokens.size(), extends ? context.size() : size_t(0));
        if (extends) {
            context.insert(context.end(), tokens.begin() + std::ptrdiff_t(context.size()), tokens.end());
        } else {
            context.assign(tokens.begin(), tokens.end());
        }
        return {.limit = request.limit,
                .restart = !extends,
                .checkpoint = checkpoint,
                .logits = request.logits_need(),
                .ignore_eos = request.ignore_eos,
                .prompt_logits = request.prompt_logits()};
    }
};

// Serves up to config.users requests at once, each completion as the user it starts on.
struct MultiServer {
    const Serving &serving;
    Clients clients;
    std::vector<size_t> running;  // The connection each user runs, or clients.none().
    std::deque<ServePicks> picks; // Each user's

    explicit MultiServer(const Serving &server_serving)
        : serving(server_serving), clients(serving, serving.config.users + connection_limit, 2),
          running(serving.config.users, clients.none()) {
        for (size_t user = 0; user < serving.config.users; ++user) {
            picks.emplace_back(serving.config.max_tokens, serving.vocabulary);
        }
    }

    void admit(std::vector<ServeAdmission> &admissions, size_t most, bool block) {
        for (;;) {
            clients.receive_ready(block && clients.next_waiting() == clients.none());
            for (uint32_t user = 0; user < serving.config.users && admissions.size() < most; ++user) {
                const size_t c = running[user] == clients.none() ? clients.next_waiting() : clients.none();
                if (c == clients.none()) {
                    continue;
                }
                const ServeRequest &request = clients.start(c, picks[user]);
                std::fprintf(stderr, "serve: %s %s, %zu prompt tokens, user %u\n", request.id.c_str(),
                             request.stream ? "streaming" : "complete", request.tokens.size(), unsigned(user));
                running[user] = c;
                admissions.push_back({user, request.tokens.data(), request.tokens.size(), request.limit,
                                      chat_checkpoint(serving, request), request.logits_need(), request.ignore_eos,
                                      request.prompt_logits()});
            }
            if (!block || !admissions.empty()) {
                return;
            }
        }
    }

    void end(uint32_t user) {
        clients.end(running[user]);
        running[user] = clients.none();
    }
};

// A socket bound to 127.0.0.1:port, which listens once the model has loaded.
int bind_listener(uint16_t port) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        throw std::runtime_error(std::string("socket failed: ") + std::strerror(errno));
    }
    const int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(fd, (const sockaddr *)&address, sizeof(address)) != 0) {
        const int error = errno;
        close(fd);
        throw std::runtime_error("cannot bind 127.0.0.1:" + std::to_string(port) + ": " + std::strerror(error));
    }
    return fd;
}

// Throws unless `config` is one that `engine` can serve.
void check_config(const ServeConfig &config, const Engine &engine) {
    if (config.port == 0 || config.max_tokens == 0 || config.model.empty()) {
        throw std::runtime_error("serve needs a port, a nonzero max_tokens and a model name");
    }
    if (config.context == 0 || config.context > engine.positions()) {
        throw std::runtime_error("serve context " + std::to_string(config.context) +
                                 " must be from 1 to the engine's " + std::to_string(engine.positions()) +
                                 " positions");
    }
}

} // namespace

SamplingParams serve_sampling(const GgufFile &file, size_t vocabulary) {
    SamplingParams params;
    params.temperature = 1.0;
    constexpr std::string_view prefix = "general.sampling.";
    for (const std::string_view key : file.keys()) {
        if (!key.starts_with(prefix)) {
            continue;
        }
        const std::string_view name = key.substr(prefix.size());
        const double value = gguf_decimal(file, key);
        bool valid = true;
        if (name == "temp") {
            params.temperature = value;
            valid = valid_temperature(value);
        } else if (name == "top_p") {
            params.top_p = value;
            valid = valid_top_p(value);
        } else if (name == "top_k") {
            params.top_k = top_k_value(value, vocabulary, std::string(key));
        } else if (name == "min_p") {
            params.min_p = value;
            valid = valid_min_p(value);
        } else if (name == "penalty_repeat") {
            params.repetition_penalty = value;
            valid = valid_repetition_penalty(value);
        } else {
            throw std::runtime_error("serve does not apply GGUF key " + std::string(key) +
                                     ", which vLLM does not take from generation_config");
        }
        if (!valid) {
            throw std::runtime_error("GGUF key " + std::string(key) + " is outside what a request may set");
        }
    }
    return params;
}

void run_serve(const GgufFile &file, const Tokenizer &tokenizer, const ChatTemplate &chat_template, Engine &engine,
               ServeConfig config) {
    check_config(config, engine);
    const Serving serving{.config = config,
                          .tokenizer = tokenizer,
                          .chat_template = chat_template,
                          .vocabulary = engine.vocabulary(),
                          .sampling = serve_sampling(file, engine.vocabulary()),
                          .prompt_logits = engine.prompt_logits(config.users)};
    std::fprintf(stderr,
                 "serve: default sampling temperature %g, top_p %g, top_k %zu, min_p %g, repetition_penalty %g\n",
                 serving.sampling.temperature, serving.sampling.top_p, serving.sampling.top_k, serving.sampling.min_p,
                 serving.sampling.repetition_penalty);
    if (config.users) {
        MultiServer server(serving);
        server.clients.listener = bind_listener(config.port);
        std::fprintf(stderr, "serve: http://127.0.0.1:%u for %zu users accepts requests once the model loads\n",
                     unsigned(config.port), config.users);
        engine.load(config.users, config.context);
        ServeIo io;
        io.admit = [&](std::vector<ServeAdmission> &admissions, size_t most, bool block) {
            server.admit(admissions, most, block);
        };
        io.pick = [&](uint32_t user, const uint16_t *logits, const TopLogits *top, int32_t greedy) {
            return server.clients.slots[server.running[user]].pick(logits, top, greedy);
        };
        io.prompt = [&](uint32_t user, size_t position, const TopLogits &top) {
            server.clients.slots[server.running[user]].log_prompt(position, top);
        };
        io.emit = [&](uint32_t user, int32_t token) { return server.clients.slots[server.running[user]].emit(token); };
        io.end = [&](uint32_t user) { server.end(user); };
        io.poll = [&] { server.clients.receive_ready(false); };
        engine.run_serve(io);
        return;
    }
    Server server(serving, engine.chunked_prefill());
    server.clients.listener = bind_listener(config.port);
    std::fprintf(stderr, "serve: http://127.0.0.1:%u accepts requests once the model loads\n", unsigned(config.port));
    engine.load(0, config.context);
    ChatIo io;
    io.next_turn = [&](std::vector<int32_t> &context) { return server.next_turn(context); };
    io.pick = [&](const uint16_t *logits, const TopLogits *top, int32_t greedy) {
        return server.clients.slots[server.current].pick(logits, top, greedy);
    };
    io.prompt = [&](size_t position, const TopLogits &top) {
        server.clients.slots[server.current].log_prompt(position, top);
    };
    io.emit = [&](int32_t token) { return server.emit(token); };
    io.end_turn = [&] { server.clients.end(server.current); };
    io.poll = [&] { server.clients.receive_ready(false); };
    try {
        engine.run_chat(io);
    } catch (const std::exception &) {
        server.log_failure();
        throw;
    }
}
