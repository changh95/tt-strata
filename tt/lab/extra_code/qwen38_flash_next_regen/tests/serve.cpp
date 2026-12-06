// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Runs serve's HTTP layer over a stub engine and chat template with a synthetic byte vocabulary, which the test writes
// as a GGUF, and checks chat completions streamed and not, reasoning, tool calls, stop strings, sampling defaults,
// usage, logprobs, echo, refused requests, and multi-user serve against one context's. The stub replies to a chat
// with the text of its last user message, and to a completion with its prompt, then <|end|>, from logits that favor
// each reply token by far. Usage: test-serve.

#include "serve.h"
#include "unicode.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <netinet/in.h>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

// The vocabulary: the 256 byte tokens, then these special tokens, padded to a multiple of 8.
constexpr const char *specials[] = {"<|user|>", "<|assistant|>", "</think>", "<|call|>",
                                    "<|end|>",  "<|pad1|>",      "<|pad2|>", "<|pad3|>"};
constexpr int32_t user_token = 256, assistant_token = 257, think_end = 258, call_token = 259, end_token = 260;
constexpr size_t stub_vocabulary = 256 + std::size(specials);
constexpr size_t stub_positions = 4096;
constexpr float reply_logit = 20.0f;

// GPT-2's printable codepoint for `byte`, as the tokenizer's byte tokens spell it.
uint32_t byte_codepoint(uint8_t byte) {
    const auto printable = [](uint32_t b) { return (b >= '!' && b <= '~') || (b >= 0xa1 && b <= 0xac) || b >= 0xae; };
    if (printable(byte)) {
        return byte;
    }
    uint32_t extra = 0;
    for (uint32_t b = 0; b < byte; ++b) {
        extra += !printable(b);
    }
    return 256 + extra;
}

// GGUF metadata, written as a file without tensors.
struct GgufWriter {
    std::string bytes;
    uint64_t keys = 0;

    template<class T> void put(T value) {
        bytes.append((const char *)&value, sizeof(value));
    }
    void put_string(std::string_view text) {
        put(uint64_t(text.size()));
        bytes += text;
    }
    void key(std::string_view name, GgufType type) {
        put_string(name);
        put(uint32_t(type));
        ++keys;
    }
    void string(std::string_view name, std::string_view value) {
        key(name, GgufType::string);
        put_string(value);
    }
    void f32(std::string_view name, float value) {
        key(name, GgufType::f32);
        put(value);
    }
    void array(std::string_view name, GgufType element, uint64_t count) {
        key(name, GgufType::array);
        put(uint32_t(element));
        put(count);
    }
    void write(const std::string &path) const {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write("GGUF", 4);
        const uint32_t version = 3;
        const uint64_t tensors = 0;
        file.write((const char *)&version, 4);
        file.write((const char *)&tensors, 8);
        file.write((const char *)&keys, 8);
        file.write(bytes.data(), std::streamsize(bytes.size()));
        // The empty tensor data begins at the next 32-byte boundary.
        const std::string padding((32 - (24 + bytes.size()) % 32) % 32, '\0');
        file.write(padding.data(), std::streamsize(padding.size()));
    }
};

// The stub vocabulary's tokenizer with generation_config defaults of temperature 0.6 and top_p 0.95, and `extra`
// metadata.
void write_vocabulary(const std::string &path, const std::function<void(GgufWriter &)> &extra) {
    GgufWriter gguf;
    gguf.string("tokenizer.ggml.model", "gpt2");
    gguf.string("tokenizer.ggml.pre", "gpt-4o");
    gguf.array("tokenizer.ggml.tokens", GgufType::string, stub_vocabulary);
    for (uint32_t byte = 0; byte < 256; ++byte) {
        std::string token;
        append_utf8(token, byte_codepoint(uint8_t(byte)));
        gguf.put_string(token);
    }
    for (const char *special : specials) {
        gguf.put_string(special);
    }
    gguf.array("tokenizer.ggml.token_type", GgufType::i32, stub_vocabulary);
    for (size_t i = 0; i < stub_vocabulary; ++i) {
        gguf.put(int32_t(i < 256 ? 1 : 3));
    }
    gguf.array("tokenizer.ggml.merges", GgufType::string, 0);
    gguf.f32("general.sampling.temp", 0.6f);
    gguf.f32("general.sampling.top_p", 0.95f);
    extra(gguf);
    gguf.write(path);
}

// The stub's BF16 logits that favor `token` by far: reply_logit for it, -i/32 for each other token i.
std::vector<uint16_t> stub_logits(int32_t token) {
    std::vector<uint16_t> logits(stub_vocabulary);
    for (size_t i = 0; i < logits.size(); ++i) {
        const float value = int32_t(i) == token ? reply_logit : -float(i) / 32.0f;
        uint32_t bits;
        std::memcpy(&bits, &value, 4);
        logits[i] = uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    }
    return logits;
}

float bf16_value(uint16_t bits) {
    const uint32_t widened = uint32_t(bits) << 16;
    float value;
    std::memcpy(&value, &widened, 4);
    return value;
}

// The likeliest of `logits`, ties by lower id, their log-sum-exp and the logit of `target` unless it is negative.
TopLogits top_logits(const std::vector<uint16_t> &logits, int32_t target) {
    std::vector<int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return bf16_value(logits[size_t(a)]) > bf16_value(logits[size_t(b)]);
    });
    TopLogits top;
    for (; top.count < top.top.size(); ++top.count) {
        top.top[top.count] = {order[top.count], bf16_value(logits[size_t(order[top.count])])};
    }
    double sum = 0.0;
    for (const uint16_t logit : logits) {
        sum += std::exp(double(bf16_value(logit)));
    }
    top.normalizer = std::log(sum);
    top.target = target < 0 ? NAN : bf16_value(logits[size_t(target)]);
    return top;
}

const char *need_name(LogitsNeed need) {
    return need == LogitsNeed::greedy    ? "greedy"
           : need == LogitsNeed::top     ? "top"
           : need == LogitsNeed::top_sum ? "top_sum"
                                         : "full";
}

// The stub's reply to `context`: the tokens after its last <|user|> up to the next <|assistant|>, or all of them
// without a <|user|>, then <|end|>.
std::vector<int32_t> stub_reply(const std::vector<int32_t> &context) {
    const auto user = std::find(context.rbegin(), context.rend(), user_token);
    const auto first = user == context.rend() ? context.begin() : user.base();
    std::vector<int32_t> reply(first, std::find(first, context.end(), assistant_token));
    reply.push_back(end_token);
    return reply;
}

// Generates up to `limit` tokens of stub_reply(context), each from `pick` with what `need` names, stopping at <|end|>
// unless `ignore_eos`, or once `emit` returns false.
void stub_generate(const std::vector<int32_t> &context, size_t limit, bool ignore_eos, LogitsNeed need,
                   const Pick &pick, const std::function<bool(int32_t token)> &emit) {
    const std::vector<int32_t> reply = stub_reply(context);
    std::fprintf(stderr, "stub: a turn of %zu tokens picks from %s logits\n", context.size(), need_name(need));
    for (size_t at = 0, generated = 0; generated < limit; ++at) {
        const int32_t greedy = reply[std::min(at, reply.size() - 1)];
        const std::vector<uint16_t> logits = stub_logits(greedy);
        const TopLogits top = top_logits(logits, -1);
        const bool likeliest = need == LogitsNeed::top || need == LogitsNeed::top_sum;
        const int32_t token =
            pick(need == LogitsNeed::full ? logits.data() : nullptr, likeliest ? &top : nullptr, greedy);
        if (token == end_token && !ignore_eos) {
            return;
        }
        ++generated;
        if (!emit(token)) {
            return;
        }
    }
}

// Each context position but the last's likeliest logits, which favor the next context token.
void stub_prompt(const std::vector<int32_t> &context, const std::function<void(size_t, const TopLogits &)> &prompt) {
    for (size_t position = 0; position + 1 < context.size(); ++position) {
        prompt(position, top_logits(stub_logits(context[position + 1]), context[position + 1]));
    }
}

// Prompt logits over one context, not with users.
class StubEngine : public Engine {
  public:
    size_t vocabulary() const override {
        return stub_vocabulary;
    }
    size_t positions() const override {
        return stub_positions;
    }
    bool chunked_prefill() const override {
        return false;
    }
    bool prompt_logits(size_t users) const override {
        return users == 0;
    }
    void load(size_t users, size_t context) override {
        std::fprintf(stderr, "stub: loaded for %zu users of %zu positions\n", users, context);
        users_ = users;
    }
    void run_chat(const ChatIo &io) override {
        std::vector<int32_t> context, previous;
        for (ChatTurn turn = io.next_turn(context); turn.limit; turn = io.next_turn(context)) {
            if (!turn.restart &&
                (context.size() <= previous.size() || !std::equal(previous.begin(), previous.end(), context.begin()))) {
                throw std::runtime_error("a turn that extends the context does not begin with it");
            }
            if (turn.prompt_logits) {
                stub_prompt(context, io.prompt);
            }
            stub_generate(context, turn.limit, turn.ignore_eos, turn.logits, io.pick, [&](int32_t token) {
                context.push_back(token);
                return io.emit(token);
            });
            io.end_turn();
            previous = context;
        }
    }
    // Each admitted request generates whole before the next.
    void run_serve(const ServeIo &io) override {
        std::vector<ServeAdmission> admissions;
        for (;;) {
            admissions.clear();
            io.admit(admissions, 1, true);
            for (const ServeAdmission &a : admissions) {
                if (a.prompt_logits || a.user >= users_) {
                    throw std::runtime_error("an admission asks for prompt logits or an unloaded user");
                }
                const std::vector<int32_t> context(a.tokens, a.tokens + a.count);
                const Pick pick = [&](const uint16_t *logits, const TopLogits *top, int32_t greedy) {
                    return io.pick(a.user, logits, top, greedy);
                };
                stub_generate(context, a.limit, a.ignore_eos, a.logits, pick,
                              [&](int32_t token) { return io.emit(a.user, token); });
                io.end(a.user);
            }
        }
    }

  private:
    size_t users_ = 0;
};

// Reasoning up to </think>, then content, then with tools each <|call|> opening a call of a name, a space and JSON
// arguments.
class StubReply : public ChatReply {
  public:
    StubReply(bool thinking, bool parse_calls)
        : state_(thinking ? State::reasoning : State::content), parse_calls_(parse_calls) {}
    void read(int32_t token, std::string_view text) override {
        if (state_ == State::reasoning && token == think_end) {
            state_ = State::content;
            return;
        }
        if (parse_calls_ && token == call_token) {
            end();
            state_ = State::call;
            return;
        }
        (state_ == State::reasoning ? reasoning_ : state_ == State::content ? content_ : call_) += text;
    }
    void end() override {
        if (state_ != State::call) {
            return;
        }
        const size_t space = std::min(call_.find(' '), call_.size());
        calls_.push_back({call_.substr(0, space), space < call_.size() ? call_.substr(space + 1) : "{}"});
        call_.clear();
    }
    std::string_view reasoning() const override {
        return reasoning_;
    }
    std::string content(bool) const override {
        return content_;
    }
    const std::vector<ToolCall> &calls() const override {
        return calls_;
    }

  private:
    enum class State {
        reasoning,
        content,
        call
    };
    State state_;
    bool parse_calls_;
    std::string reasoning_, content_, call_;
    std::vector<ToolCall> calls_;
};

// Each user, system or tool message as <|user|> and its content, each assistant message as <|assistant|>, its
// reasoning, </think> and its content, then <|assistant|>, and </think> with chat_template_kwargs.enable_thinking
// false.
class StubTemplate : public ChatTemplate {
  public:
    ChatPrompt render(const ChatRequest &request, const Json &body) const override {
        bool thinking = true;
        if (const Json *kwargs = field(body, "chat_template_kwargs", Json::Type::object, "an object")) {
            const Json *enable = field(*kwargs, "enable_thinking", Json::Type::boolean, "a boolean");
            thinking = !enable || enable->boolean;
        }
        std::string text;
        for (const ChatMessage &message : request.messages) {
            text += message.role == "assistant" ? "<|assistant|>" + message.reasoning + "</think>" + message.content
                                                : "<|user|>" + message.content;
        }
        text += thinking ? "<|assistant|>" : "<|assistant|></think>";
        const bool calls = request.tools.type != Json::Type::null && !request.tool_choice_none;
        return {std::move(text), std::make_unique<StubReply>(thinking, calls)};
    }
    size_t checkpoint(const std::vector<int32_t> &prompt) const override {
        const auto last = std::find(prompt.rbegin(), prompt.rend(), assistant_token);
        return last == prompt.rend() ? 0 : size_t(prompt.rend() - last) - 1;
    }
};

int failures = 0;

void fail(const std::string &name, const std::string &what) {
    std::cerr << "FAIL " << name << ": " << what << '\n';
    ++failures;
}

struct Response {
    int status = 0;
    std::string body;
};

// One request to 127.0.0.1:`port`, retried while the server does not listen yet.
Response request(uint16_t port, const std::string &method, const std::string &path, const std::string &body) {
    int fd = -1;
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    for (int attempt = 0; fd < 0; ++attempt) {
        fd = socket(AF_INET, SOCK_STREAM, 0);
        if (connect(fd, (const sockaddr *)&address, sizeof(address)) == 0) {
            break;
        }
        close(fd);
        fd = -1;
        if (attempt == 400) {
            throw std::runtime_error("the server does not listen");
        }
        usleep(50000);
    }
    const std::string out = method + " " + path + " HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n" +
                            "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    if (send(fd, out.data(), out.size(), 0) != ssize_t(out.size())) {
        throw std::runtime_error("send failed");
    }
    std::string in;
    char buffer[65536];
    for (ssize_t got; (got = recv(fd, buffer, sizeof(buffer), 0)) > 0;) {
        in.append(buffer, size_t(got));
    }
    close(fd);
    const size_t head = in.find("\r\n\r\n");
    if (in.compare(0, 9, "HTTP/1.1 ") || head == std::string::npos) {
        throw std::runtime_error("malformed response: " + in);
    }
    return {std::stoi(in.substr(9, 3)), in.substr(head + 4)};
}

Json post(uint16_t port, const std::string &path, const std::string &body, const std::string &name) {
    const Response response = request(port, "POST", path, body);
    if (response.status != 200) {
        fail(name, "status " + std::to_string(response.status) + ": " + response.body);
        return Json();
    }
    return parse_json(response.body);
}

// The events of a stream, without the closing [DONE].
std::vector<Json> post_stream(uint16_t port, const std::string &path, const std::string &body,
                              const std::string &name) {
    const Response response = request(port, "POST", path, body);
    std::vector<Json> events;
    if (response.status != 200) {
        fail(name, "status " + std::to_string(response.status) + ": " + response.body);
        return events;
    }
    bool done = false;
    for (size_t at = 0; at < response.body.size();) {
        const size_t end = response.body.find("\n\n", at);
        const std::string event = response.body.substr(at, end - at);
        at = end == std::string::npos ? response.body.size() : end + 2;
        if (event.compare(0, 6, "data: ")) {
            fail(name, "an event without data: " + event);
            continue;
        }
        if (event == "data: [DONE]") {
            done = true;
            continue;
        }
        events.push_back(parse_json(event.substr(6)));
    }
    if (!done) {
        fail(name, "the stream does not end with [DONE]");
    }
    return events;
}

std::string text_of(const Json *value) {
    return value && value->type == Json::Type::string ? value->text : "";
}

std::string dump(const Json &value) {
    std::string out;
    append_python_json(out, value);
    return out;
}

// `text` as a JSON string.
std::string quoted(std::string_view text) {
    std::string out;
    append_json(out, text);
    return out;
}

const Json &choice(const Json &response) {
    static const Json none;
    const Json *choices = response.find("choices");
    return choices && !choices->items.empty() ? choices->items[0] : none;
}

struct Reply {
    std::string reasoning, content, calls, finish;
    bool null_reasoning = false, null_content = false;
    size_t logprobs = 0;
};

Reply whole_reply(const Json &response, const std::string &name) {
    Reply reply;
    const Json *message = choice(response).find("message");
    if (!message) {
        fail(name, "no message");
        return reply;
    }
    reply.reasoning = text_of(message->find("reasoning"));
    if (reply.reasoning != text_of(message->find("reasoning_content"))) {
        fail(name, "reasoning and reasoning_content differ");
    }
    reply.null_reasoning = message->find("reasoning")->type == Json::Type::null;
    reply.content = text_of(message->find("content"));
    reply.null_content = message->find("content")->type == Json::Type::null;
    if (const Json *calls = message->find("tool_calls")) {
        for (const Json &call : calls->items) {
            const Json *function = call.find("function");
            reply.calls += text_of(function->find("name")) + " " + text_of(function->find("arguments")) + "\n";
        }
    }
    reply.finish = text_of(choice(response).find("finish_reason"));
    if (const Json *logprobs = choice(response).find("logprobs"); logprobs && logprobs->type != Json::Type::null) {
        reply.logprobs = logprobs->find("content")->items.size();
    }
    return reply;
}

Reply streamed_reply(const std::vector<Json> &events, const std::string &name) {
    Reply reply;
    std::vector<std::string> names, arguments;
    for (const Json &event : events) {
        const Json &first = choice(event);
        if (const Json *finish = first.find("finish_reason"); finish && finish->type == Json::Type::string) {
            reply.finish = finish->text;
        }
        if (const Json *logprobs = first.find("logprobs"); logprobs && logprobs->type != Json::Type::null) {
            reply.logprobs += logprobs->find("content")->items.size();
        }
        const Json *delta = first.find("delta");
        if (!delta) {
            continue;
        }
        if (text_of(delta->find("reasoning")) != text_of(delta->find("reasoning_content"))) {
            fail(name, "a delta's reasoning and reasoning_content differ");
        }
        reply.reasoning += text_of(delta->find("reasoning"));
        reply.content += text_of(delta->find("content"));
        const Json *calls = delta->find("tool_calls");
        for (const Json &call : calls ? calls->items : std::vector<Json>()) {
            const size_t index = size_t(call.find("index")->number);
            names.resize(std::max(names.size(), index + 1));
            arguments.resize(names.size());
            const Json *function = call.find("function");
            names[index] += text_of(function->find("name"));
            arguments[index] += text_of(function->find("arguments"));
        }
    }
    for (size_t i = 0; i < names.size(); ++i) {
        reply.calls += names[i] + " " + arguments[i] + "\n";
    }
    return reply;
}

// A chat request whose one user message is `user`, with `extra` fields.
std::string chat_body(std::string_view user, const std::string &extra) {
    return R"({"messages": [{"role": "user", "content": )" + quoted(user) + "}]" + extra + "}";
}

struct ChatCase {
    std::string name, user, extra;
    const char *reasoning; // Null where the reply's is.
    const char *content;
    std::string calls, finish;
};

// A chat through chat completions, whole and streamed. The whole reply's empty reasoning and content are null.
void check_chat(uint16_t port, const ChatCase &test) {
    const std::string reasoning = test.reasoning ? test.reasoning : "", content = test.content ? test.content : "";
    const Reply whole =
        whole_reply(post(port, "/v1/chat/completions", chat_body(test.user, test.extra), test.name), test.name);
    if (whole.reasoning != reasoning || whole.content != content || whole.calls != test.calls ||
        whole.finish != test.finish) {
        fail(test.name, "whole reply differs: " + whole.reasoning + "\n" + whole.content + "\n" + whole.calls +
                            whole.finish + "\n--- expected ---\n" + reasoning + "\n" + content + "\n" + test.calls +
                            test.finish);
    }
    if (whole.null_reasoning != !test.reasoning || whole.null_content != !test.content) {
        fail(test.name, "reasoning or content is null where it should not be, or the reverse");
    }
    const std::vector<Json> events =
        post_stream(port, "/v1/chat/completions", chat_body(test.user, test.extra + R"(, "stream": true)"), test.name);
    const Reply streamed = streamed_reply(events, test.name);
    if (streamed.reasoning != reasoning || streamed.content != content || streamed.calls != test.calls ||
        streamed.finish != test.finish) {
        fail(test.name, "streamed reply differs: " + streamed.reasoning + "\n" + streamed.content + "\n" +
                            streamed.calls + streamed.finish);
    }
}

void check_chats(uint16_t port) {
    const std::string tools =
        R"(, "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}},
                       {"type": "function", "function": {"name": "get_time"}}])";
    const std::string calling =
        "Checking.</think>Let me look.<|call|>get_weather {\"city\": \"Paris\"}<|call|>get_time";
    const std::string both = "get_weather {\"city\": \"Paris\"}\nget_time {}\n";
    const ChatCase cases[] = {
        {"reasoning", "Some thought.</think>The answer is 4.", "", "Some thought.", "The answer is 4.", "", "stop"},
        {"open reasoning", "Still thinking", "", "Still thinking", nullptr, "", "stop"},
        {"no thinking", "Just content.", R"(, "chat_template_kwargs": {"enable_thinking": false})", nullptr,
         "Just content.", "", "stop"},
        {"utf-8", "Ünïcödé 中文 👋</think>naïve ☕", "", "Ünïcödé 中文 👋", "naïve ☕", "", "stop"},
        {"tool calls", calling, tools, "Checking.", "Let me look.", both, "tool_calls"},
        {"one tool call", calling, tools + R"(, "parallel_tool_calls": false)", "Checking.", "Let me look.",
         "get_weather {\"city\": \"Paris\"}\n", "tool_calls"},
        {"tool_choice none", calling, tools + R"(, "tool_choice": "none")", "Checking.",
         "Let me look.<|call|>get_weather {\"city\": \"Paris\"}<|call|>get_time", "", "stop"},
        {"only a tool call", "</think><|call|>get_time", tools, nullptr, nullptr, "get_time {}\n", "tool_calls"},
        {"stop string", "</think>one two three four", R"(, "stop": ["three", "zzz"])", nullptr, "one two ", "", "stop"},
        {"length", "</think>one two three four", R"(, "max_tokens": 7)", nullptr, "one tw", "", "length"},
    };
    for (const ChatCase &test : cases) {
        check_chat(port, test);
    }
}

size_t usage_tokens(const Json &response) {
    const Json *usage = response.find("usage");
    return usage ? size_t(usage->find("completion_tokens")->number) : 0;
}

// Usage counts the stop token, and chat logprobs cover every generated token, streamed and not.
void check_usage_and_logprobs(uint16_t port) {
    const std::string user = "Short thought.</think>The answer is 4.";
    const size_t generated = std::string_view(user).size() - std::strlen("</think>") + 2;
    const Json whole = post(port, "/v1/chat/completions",
                            chat_body(user, R"(, "logprobs": true, "top_logprobs": 3, "seed": 7)"), "usage");
    if (usage_tokens(whole) != generated) {
        fail("usage", "completion_tokens " + std::to_string(usage_tokens(whole)) + ", expected " +
                          std::to_string(generated) + " with the stop token");
    }
    const Reply reply = whole_reply(whole, "chat logprobs");
    if (reply.logprobs != generated || reply.reasoning != "Short thought." || reply.content != "The answer is 4.") {
        fail("chat logprobs", std::to_string(reply.logprobs) + " entries, expected one per generated token");
    }
    const Json *logprobs = choice(whole).find("logprobs");
    if (!logprobs || logprobs->type != Json::Type::object) {
        fail("chat logprobs", "no logprobs");
        return;
    }
    const Json &first = logprobs->find("content")->items[0];
    const double logprob = first.find("logprob")->number;
    if (first.find("top_logprobs")->items.size() != 3 || logprob > 0.0 || logprob < -0.01 ||
        text_of(first.find("token")) != "S") {
        fail("chat logprobs", "the first token's logprob or top_logprobs: " + dump(first));
    }
    const std::vector<Json> events =
        post_stream(port, "/v1/chat/completions",
                    chat_body(user, R"(, "logprobs": true, "stream": true, "stream_options": {"include_usage": true})"),
                    "streamed usage");
    if (streamed_reply(events, "streamed logprobs").logprobs != generated || events.empty() ||
        usage_tokens(events.back()) != generated) {
        fail("streamed logprobs", "expected one logprob per generated token and usage with the stop token");
    }
    const Json limited = post(port, "/v1/chat/completions", chat_body(user, R"(, "max_tokens": 3)"), "length usage");
    if (usage_tokens(limited) != 3 || text_of(choice(limited).find("finish_reason")) != "length") {
        fail("length usage", "max_tokens 3 must end with length after 3 tokens");
    }
}

// Completions return their prompt's stub reply; ignore_eos generates past <|end|>, and top_k sampling picks from the
// likeliest logits.
void check_completions(uint16_t port) {
    const Json plain = post(port, "/v1/completions", R"({"prompt": "hello"})", "completion");
    if (text_of(choice(plain).find("text")) != "hello" || text_of(choice(plain).find("finish_reason")) != "stop") {
        fail("completion", dump(plain));
    }
    const Json ids =
        post(port, "/v1/completions", R"({"prompt": [104, 105], "max_tokens": 5, "ignore_eos": true})", "ignore_eos");
    if (text_of(choice(ids).find("text")) != "hi<|end|><|end|><|end|>" ||
        text_of(choice(ids).find("finish_reason")) != "length") {
        fail("ignore_eos", dump(ids));
    }
    const Json top = post(port, "/v1/completions", R"({"prompt": "top", "temperature": 0.5, "top_k": 5})", "top_k");
    if (text_of(choice(top).find("text")) != "top") {
        fail("top_k", dump(top));
    }
}

// An echoing completion with logprobs, as lm-eval's loglikelihood sends it: the prompt's rows, the first without
// logprobs, then the generated token's.
void check_echo(uint16_t port) {
    const Json response = post(port, "/v1/completions",
                               R"({"prompt": [104, 101, 108, 112], "echo": true, "logprobs": 1, "max_tokens": 1,
                                  "temperature": 0})",
                               "echo");
    const Json *logprobs = choice(response).find("logprobs");
    if (!logprobs || logprobs->type != Json::Type::object) {
        fail("echo", "no logprobs");
        return;
    }
    const std::vector<Json> &values = logprobs->find("token_logprobs")->items;
    const std::vector<Json> &tops = logprobs->find("top_logprobs")->items;
    if (values.size() != 5 || values[0].type != Json::Type::null || tops[0].type != Json::Type::null) {
        fail("echo", "expected 5 rows, the first null: " + dump(*logprobs));
        return;
    }
    for (size_t i = 1; i < values.size(); ++i) {
        if (values[i].type != Json::Type::number || values[i].number > 0.0 || values[i].number < -0.01 ||
            tops[i].fields.size() != 1) {
            fail("echo", "row " + std::to_string(i) + " is not the likeliest token's: " + dump(*logprobs));
        }
    }
    if (text_of(choice(response).find("text")) != "helph") {
        fail("echo", "the text does not echo the prompt: " + dump(response));
    }
}

// Requests that serve cannot honor answer 400.
void check_refusals(uint16_t port) {
    const std::string user = R"("messages": [{"role": "user", "content": "x"}])";
    const std::string tool = R"("tools": [{"type": "function", "function": {"name": "f"}}])";
    const std::pair<const char *, std::string> refused[] = {
        {"/v1/chat/completions", "{" + user + R"(, "logit_bias": {"1": 5}})"},
        {"/v1/chat/completions", "{" + user + R"(, "n": 2})"},
        {"/v1/chat/completions", "{" + user + R"(, "prompt_logprobs": 1})"},
        {"/v1/chat/completions", "{" + user + R"(, "response_format": {"type": "json_object"}})"},
        {"/v1/chat/completions", "{" + user + R"(, "top_logprobs": 2})"},
        {"/v1/chat/completions", "{" + user + R"(, "max_tokens": 257})"},
        {"/v1/chat/completions", "{" + user + R"(, "top_k": 265})"},
        {"/v1/chat/completions", "{" + user + R"(, "temperature": 3})"},
        {"/v1/chat/completions", "{" + user + ", " + tool + R"(, "tool_choice": "required"})"},
        {"/v1/chat/completions", "{" + user + R"(, "tool_choice": "auto"})"},
        {"/v1/chat/completions", "{" + user + R"(, "tools": []})"},
        {"/v1/chat/completions", R"({"messages": [{"role": "wizard", "content": "x"}]})"},
        {"/v1/chat/completions", R"({"messages": []})"},
        {"/v1/chat/completions", "{" + user + R"(, "echo": true})"},
        {"/v1/completions", R"({"prompt": "x", "echo": true, "stream": true})"},
        {"/v1/completions", R"({"prompt": [264]})"},
        {"/v1/completions", R"({"prompt": "x", "top_logprobs": 1})"},
        {"/v1/completions", R"({"prompt": ")" + std::string(stub_positions, 'x') + R"("})"},
        {"/v1/completions", R"({"prompt": "x", "max_tokens": 256, "min_tokens": 3})"},
    };
    for (const auto &[path, body] : refused) {
        const Response response = request(port, "POST", path, body);
        if (response.status != 400 || !parse_json(response.body).find("error")) {
            fail("refusal", std::to_string(response.status) + " for " + body.substr(0, 120) + ": " + response.body);
        }
    }
    const Response overflow =
        request(port, "POST", "/v1/completions", R"({"prompt": ")" + std::string(stub_positions, 'x') + R"("})");
    if (overflow.body.find("This model's maximum context length is 4096 tokens") == std::string::npos) {
        fail("context overflow", "not vLLM's message: " + overflow.body);
    }
}

void check_endpoints(uint16_t port) {
    const Response health = request(port, "GET", "/health", "");
    const Response models = request(port, "GET", "/v1/models", "");
    const Response missing = request(port, "GET", "/v1/nothing", "");
    const Json listed = models.status == 200 ? parse_json(models.body) : Json();
    const Json *data = listed.find("data");
    if (health.status != 200 || missing.status != 404 || !data || data->items.size() != 1 ||
        text_of(data->items[0].find("id")) != "stub" || data->items[0].find("max_model_len")->number != 4096) {
        fail("endpoints", health.body + "\n" + models.body + "\n" + missing.body);
    }
}

// A chat that continues the previous one extends the context instead of replacing it.
void check_continued_chat(uint16_t port) {
    post(port, "/v1/chat/completions", chat_body("Hm.</think>First.", R"(, "temperature": 0)"), "first turn");
    const std::string body =
        R"({"messages": [{"role": "user", "content": "Hm.</think>First."},
                         {"role": "assistant", "reasoning": "Hm.", "content": "First."},
                         {"role": "user", "content": "</think>Second."}], "temperature": 0})";
    const Reply reply = whole_reply(post(port, "/v1/chat/completions", body, "second turn"), "second turn");
    if (reply.content != "Second.") {
        fail("second turn", reply.content);
    }
}

// Multi-user serve against one context: a seeded sampled chat with logprobs gives the same reply and logprobs, and
// usage and logprobs hold as with one context; an echo with logprobs is refused, as the stub has no prompt logits
// with users.
void check_users(uint16_t port, uint16_t users_port) {
    const std::string body =
        chat_body("Some thought.</think>Paris.", R"(, "logprobs": true, "top_logprobs": 5, "seed": 11,
                  "temperature": 0.7, "top_k": 10)");
    const Json one = post(port, "/v1/chat/completions", body, "users one context");
    const Json users = post(users_port, "/v1/chat/completions", body, "users");
    if (dump(*choice(one).find("message")) != dump(*choice(users).find("message")) ||
        dump(*choice(one).find("logprobs")) != dump(*choice(users).find("logprobs"))) {
        fail("users", "a seeded sampled reply differs from one context's");
    }
    check_usage_and_logprobs(users_port);
    check_chats(users_port);
    const Response echo = request(users_port, "POST", "/v1/completions",
                                  R"({"prompt": [100, 200], "echo": true, "logprobs": 1, "max_tokens": 1})");
    if (echo.status != 400) {
        fail("users echo", "an echo with logprobs answered " + std::to_string(echo.status));
    }
}

// The server log holds the GGUF's defaults, and requests without a temperature sample with them from the full
// logits while greedy ones read none.
void check_log(const std::string &log) {
    const char *expected[] = {
        "default sampling temperature 0.6, top_p 0.95, top_k 0, min_p 0, repetition_penalty 1\n",
        "stub: loaded for 0 users of 4096 positions\n",
        "stub: loaded for 2 users of 512 positions\n",
        "picks from full logits\n",
        "picks from greedy logits\n",
        "picks from top logits\n",
        "picks from top_sum logits\n",
        "reused from the context\n",
    };
    for (const char *line : expected) {
        if (log.find(line) == std::string::npos) {
            fail("log", std::string("no ") + line + "in the server log:\n" + log);
        }
    }
    bool reused = false;
    std::istringstream lines(log);
    for (std::string line; std::getline(lines, line);) {
        const size_t end = line.find(" reused from the context");
        if (end == std::string::npos) {
            continue;
        }
        const size_t begin = line.rfind(' ', end - 1) + 1;
        reused = reused || line.substr(begin, end - begin) != "0";
    }
    if (!reused) {
        fail("log", "no continued chat reused the context");
    }
}

// serve_sampling refuses a generation_config key that vLLM does not take.
void check_sampling_keys(const std::string &path) {
    write_vocabulary(path, [](GgufWriter &gguf) { gguf.f32("general.sampling.mirostat_tau", 5.0f); });
    try {
        const GgufFile file(path.c_str());
        serve_sampling(file, stub_vocabulary);
        fail("sampling keys", "serve_sampling took general.sampling.mirostat_tau");
    } catch (const std::runtime_error &error) {
        if (std::string(error.what()).find("mirostat_tau") == std::string::npos) {
            fail("sampling keys", error.what());
        }
    }
}

// A loopback port that is free now, which the kernel picks.
uint16_t free_port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t size = sizeof(address);
    if (fd < 0 || bind(fd, (const sockaddr *)&address, size) != 0 ||
        getsockname(fd, (sockaddr *)&address, &size) != 0) {
        throw std::runtime_error(std::string("cannot find a free port: ") + std::strerror(errno));
    }
    close(fd);
    return ntohs(address.sin_port);
}

} // namespace

int main() {
    try {
        char log_path[] = "/tmp/test-serve-XXXXXX";
        const int log = mkstemp(log_path);
        const std::string vocabulary_path = std::string(log_path) + ".gguf";
        write_vocabulary(vocabulary_path, [](GgufWriter &) {});
        const GgufFile file(vocabulary_path.c_str());
        const Tokenizer tokenizer(file);
        const StubTemplate chat_template{};
        const uint16_t port = free_port(), users_port = free_port();
        // A server that dies with the test, so a failed test leaves none running.
        const auto start = [&](uint16_t at, size_t users, size_t context) {
            std::fflush(nullptr);
            const pid_t server = fork();
            if (server != 0) {
                return server;
            }
            prctl(PR_SET_PDEATHSIG, SIGKILL);
            dup2(log, STDERR_FILENO);
            try {
                StubEngine engine;
                run_serve(file, tokenizer, chat_template, engine,
                          {.port = at, .max_tokens = 256, .users = users, .context = context, .model = "stub"});
            } catch (const std::exception &error) {
                std::fprintf(stderr, "serve failed: %s\n", error.what());
            }
            _exit(1);
        };
        const pid_t server = start(port, 0, stub_positions), users_server = start(users_port, 2, 512);
        try {
            check_endpoints(port);
            check_chats(port);
            check_usage_and_logprobs(port);
            check_completions(port);
            check_echo(port);
            check_refusals(port);
            check_continued_chat(port);
            check_users(port, users_port);
        } catch (const std::exception &error) {
            fail("requests", error.what());
        }
        for (const pid_t pid : {server, users_server}) {
            kill(pid, SIGTERM);
            waitpid(pid, nullptr, 0);
        }
        std::ifstream log_file(log_path);
        const std::string server_log((std::istreambuf_iterator<char>(log_file)), {});
        check_log(server_log);
        check_sampling_keys(vocabulary_path);
        unlink(log_path);
        unlink(vocabulary_path.c_str());
        close(log);
        std::cout << "serve: " << failures << " failed\n";
    } catch (const std::exception &error) {
        std::cerr << "test-serve: " << error.what() << '\n';
        return 1;
    }
    return failures ? 1 : 0;
}
