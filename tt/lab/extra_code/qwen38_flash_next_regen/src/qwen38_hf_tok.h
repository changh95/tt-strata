// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fast C++ HF `tokenizer.json` Byte-Level BPE Tokenizer + Qwen3.8 Chat Template & `qwen3_xml` Tool-Call Parser.
#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json.h"

namespace q38tok {

constexpr int32_t kTokEot = 248044;       // <|endoftext|>
constexpr int32_t kTokImStart = 248045;   // <|im_start|>
constexpr int32_t kTokImEnd = 248046;     // <|im_end|>
constexpr int32_t kTokToolStart = 248058; // <tool_call>
constexpr int32_t kTokToolEnd = 248059;   // </tool_call>
constexpr int32_t kTokThinkStart = 248068;// <think>
constexpr int32_t kTokThinkEnd = 248069;  // </think>

struct ParsedToolCall {
    std::string name;
    std::string arguments_json;
};

struct ParsedReply {
    std::string reasoning;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
};

class HfBpeTokenizer {
  public:
    void load(const std::string &path) {
        word_cache_.clear();
        tok_to_id_.clear();
        merge_rank_.clear();
        specials_.clear();
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            throw std::runtime_error("cannot open tokenizer: " + path);
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        const std::string raw = ss.str();
        const Json root = parse_json(raw);

        build_byte_tables();

        const Json *model = root.find("model");
        if (!model || model->type != Json::Type::object) {
            throw std::runtime_error("tokenizer.json missing model object");
        }
        const Json *vocab = model->find("vocab");
        if (!vocab || vocab->type != Json::Type::object) {
            throw std::runtime_error("tokenizer.json missing vocab");
        }
        size_t max_id = 0u;
        for (const auto &kv : vocab->fields) {
            max_id = std::max(max_id, size_t(kv.second.number));
        }
        const Json *added = root.find("added_tokens");
        if (added && added->type == Json::Type::array) {
            for (const auto &it : added->items) {
                const Json *id = it.find("id");
                if (id) {
                    max_id = std::max(max_id, size_t(id->number));
                }
            }
        }
        id_to_piece_.assign(max_id + 1u, "");
        tok_to_id_.reserve(vocab->fields.size() + 64u);
        for (const auto &kv : vocab->fields) {
            const int32_t id = int32_t(kv.second.number);
            tok_to_id_[kv.first] = id;
            id_to_piece_[size_t(id)] = decode_gpt2_bytes(kv.first);
        }
        if (added && added->type == Json::Type::array) {
            for (const auto &it : added->items) {
                const Json *id = it.find("id");
                const Json *content = it.find("content");
                if (id && content && content->type == Json::Type::string) {
                    const int32_t tid = int32_t(id->number);
                    specials_.push_back({content->text, tid});
                    id_to_piece_[size_t(tid)] = content->text;
                }
            }
            // Match longest special tokens first.
            std::sort(specials_.begin(), specials_.end(),
                      [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); });
            std::fill(std::begin(special_first_), std::end(special_first_), false);
            for (const auto &sp : specials_) {
                if (!sp.first.empty()) special_first_[uint8_t(sp.first[0])] = true;
            }
        }
        const Json *merges = model->find("merges");
        if (merges && merges->type == Json::Type::array) {
            merge_rank_.reserve(merges->items.size());
            uint32_t rank = 0u;
            for (const auto &m : merges->items) {
                if (m.type == Json::Type::string) {
                    merge_rank_[m.text] = rank++;
                } else if (m.type == Json::Type::array && m.items.size() == 2u) {
                    merge_rank_[m.items[0].text + " " + m.items[1].text] = rank++;
                }
            }
        }
    }

    std::vector<int32_t> encode(std::string_view text) const {
        std::vector<int32_t> out;
        size_t pos = 0u;
        size_t plain_start = 0u;
        auto flush_plain = [&](size_t end) {
            if (end > plain_start) {
                encode_plain(text.substr(plain_start, end - plain_start), out);
            }
        };
        while (pos < text.size()) {
            bool matched = false;
            if (special_first_[uint8_t(text[pos])]) {
                for (const auto &sp : specials_) {
                    if (!sp.first.empty() && text.substr(pos).starts_with(sp.first)) {
                        flush_plain(pos);
                        out.push_back(sp.second);
                        pos += sp.first.size();
                        plain_start = pos;
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) {
                ++pos;
            }
        }
        flush_plain(text.size());
        return out;
    }

    size_t vocab_size() const {
        return id_to_piece_.size();
    }

    const std::string &token_piece(int32_t id) const {
        static const std::string kEmpty;
        if (id >= 0 && size_t(id) < id_to_piece_.size()) {
            return id_to_piece_[size_t(id)];
        }
        return kEmpty;
    }

    const std::vector<std::pair<std::string, int32_t>> &special_tokens() const {
        return specials_;
    }

    std::string decode_token(int32_t id) const {
        if (id >= 0 && size_t(id) < id_to_piece_.size()) {
            return id_to_piece_[size_t(id)];
        }
        return "";
    }

    std::string decode(const std::vector<int32_t> &ids) const {
        std::string out;
        for (int32_t id : ids) {
            out += decode_token(id);
        }
        return out;
    }

  private:
    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;
    std::unordered_map<std::string, int32_t> tok_to_id_;
    std::unordered_map<std::string, uint32_t> merge_rank_;
    mutable std::unordered_map<std::string, std::vector<int32_t>> word_cache_;
    std::vector<std::string> id_to_piece_;
    std::vector<std::pair<std::string, int32_t>> specials_;
    bool special_first_[256]{};

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80u) {
            s.push_back(char(cp));
        } else {
            s.push_back(char(0xC0u | (cp >> 6)));
            s.push_back(char(0x80u | (cp & 0x3Fu)));
        }
        return s;
    }

    void build_byte_tables() {
        bool direct[256]{};
        for (uint32_t b = 33u; b <= 126u; ++b) direct[b] = true;
        for (uint32_t b = 161u; b <= 172u; ++b) direct[b] = true;
        for (uint32_t b = 174u; b <= 255u; ++b) direct[b] = true;
        uint32_t extra = 0u;
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint32_t cp = direct[b] ? b : (256u + extra++);
            byte_to_utf8_[b] = cp_to_utf8(cp);
            utf8_to_byte_[byte_to_utf8_[b]] = uint8_t(b);
        }
    }

    std::string decode_gpt2_bytes(std::string_view s) const {
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            const uint8_t c = uint8_t(s[i]);
            const size_t len = (c < 0x80u) ? 1u : ((c & 0xE0u) == 0xC0u ? 2u : 1u);
            const std::string key(s.substr(i, std::min(len, s.size() - i)));
            auto it = utf8_to_byte_.find(key);
            if (it != utf8_to_byte_.end()) {
                out.push_back(char(it->second));
            } else {
                out.append(key);
            }
            i += key.size();
        }
        return out;
    }

    void encode_word(std::string_view chunk, std::vector<int32_t> &out) const {
        if (chunk.size() <= 48u) {
            const std::string key(chunk);
            if (auto it = word_cache_.find(key); it != word_cache_.end()) {
                out.insert(out.end(), it->second.begin(), it->second.end());
                return;
            }
            const size_t before = out.size();
            encode_word_uncached(chunk, out);
            if (word_cache_.size() < 32768u) {
                word_cache_.emplace(key, std::vector<int32_t>(out.begin() + ptrdiff_t(before), out.end()));
            }
            return;
        }
        encode_word_uncached(chunk, out);
    }

    void encode_word_uncached(std::string_view chunk, std::vector<int32_t> &out) const {
        std::vector<std::string> syms;
        syms.reserve(chunk.size());
        for (unsigned char c : chunk) {
            syms.push_back(byte_to_utf8_[c]);
        }
        while (syms.size() > 1u) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            size_t best_i = syms.size();
            for (size_t i = 0; i + 1u < syms.size(); ++i) {
                auto it = merge_rank_.find(syms[i] + " " + syms[i + 1u]);
                if (it != merge_rank_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_i = i;
                }
            }
            if (best_i == syms.size()) {
                break;
            }
            syms[best_i] += syms[best_i + 1u];
            syms.erase(syms.begin() + std::ptrdiff_t(best_i + 1u));
        }
        for (const auto &s : syms) {
            auto it = tok_to_id_.find(s);
            if (it != tok_to_id_.end()) {
                out.push_back(it->second);
            }
        }
    }

    static bool is_ascii_punct(unsigned char c) {
        return (c >= 33u && c <= 47u) || (c >= 58u && c <= 64u) || (c >= 91u && c <= 96u) || (c >= 123u && c <= 126u);
    }

    void encode_plain(std::string_view text, std::vector<int32_t> &out) const {
        // Split into GPT-4 / Qwen pre-tokenization words (locale-independent, capped <= 64 B/chunk to prevent O(N^2) DoS).
        size_t i = 0u;
        while (i < text.size()) {
            const size_t start = i;
            const size_t cap = std::min(text.size(), start + 64u);
            if (text[i] == '\n' || text[i] == '\r') {
                ++i;
            } else if (text[i] == ' ') {
                ++i;
                if (i < cap && text[i] == ' ') {
                    while (i < cap && text[i] == ' ') ++i;
                } else {
                    while (i < cap && text[i] != ' ' && text[i] != '\n' && text[i] != '\r') {
                        const unsigned char c = static_cast<unsigned char>(text[i]);
                        if ((c >= '0' && c <= '9') && i > start + 1u) break;
                        if (is_ascii_punct(c) && i > start + 1u) break;
                        ++i;
                    }
                }
            } else if (static_cast<unsigned char>(text[i]) >= '0' && static_cast<unsigned char>(text[i]) <= '9') {
                ++i; // Qwen splits digits individually
            } else if (is_ascii_punct(static_cast<unsigned char>(text[i]))) {
                ++i;
            } else {
                while (i < cap && text[i] != ' ' && text[i] != '\n' && text[i] != '\r' &&
                       !(static_cast<unsigned char>(text[i]) >= '0' && static_cast<unsigned char>(text[i]) <= '9') &&
                       !is_ascii_punct(static_cast<unsigned char>(text[i]))) {
                    ++i;
                }
            }
            encode_word(text.substr(start, i - start), out);
        }
    }

  public:
    void encode_plain_text(std::string_view text, std::vector<int32_t> &out) const { encode_plain(text, out); }

    // Safe ChatML tokenizer: emits real special tokens for protocol delimiters while encoding untrusted content via
    // encode_plain() so user text containing "<|im_end|>" can never inject control tokens!
    std::vector<int32_t> encode_qwen38_chat(const Json &messages, const Json *tools,
                                            bool add_generation_prompt = true, bool enable_thinking = true) const {
        std::vector<int32_t> out;
        auto push_ctrl = [&](std::string_view s) {
            const auto t = encode(s);
            out.insert(out.end(), t.begin(), t.end());
        };
        std::string sys_text;
        for (const auto &m : messages.items) {
            const Json *role = m.find("role");
            const Json *content = m.find("content");
            if (role && role->type == Json::Type::string && role->text == "system" && content &&
                content->type == Json::Type::string) {
                if (!sys_text.empty()) sys_text += "\n";
                sys_text += content->text;
            }
        }
        const bool has_tools = tools && tools->type == Json::Type::array && !tools->items.empty();
        if (!sys_text.empty() || has_tools) {
            push_ctrl("<|im_start|>system\n");
            if (!sys_text.empty()) encode_plain(sys_text, out);
            if (has_tools) {
                std::string tb;
                if (!sys_text.empty()) tb += "\n\n";
                tb += "# Tools\n\nYou may call one or more functions to assist with the user query.\n"
                      "For each function call, return a tool call inside <tool_call></tool_call> XML tags:\n"
                      "<tool_call>\n<function=example_name>\n<parameter=arg1>value1</parameter>\n</function>\n</tool_call>\n"
                      "<tools>\n";
                push_ctrl(tb);
                std::string tjson;
                for (const auto &t : tools->items) {
                    append_python_json(tjson, t);
                    tjson += "\n";
                }
                encode_plain(tjson, out);
                push_ctrl("</tools>");
            }
            push_ctrl("<|im_end|>\n");
        }
        for (const auto &m : messages.items) {
            const Json *role = m.find("role");
            const Json *content = m.find("content");
            if (!role || role->type != Json::Type::string || role->text == "system") continue;
            std::string body;
            if (content && content->type == Json::Type::string) {
                body = content->text;
            } else if (content && content->type == Json::Type::array) {
                for (const auto &part : content->items) {
                    if (const Json *txt = part.find("text"); txt && txt->type == Json::Type::string) {
                        body += txt->text;
                    }
                }
            }
            if (role->text == "tool") {
                push_ctrl("<|im_start|>user\n<tool_response>\n");
                encode_plain(body, out);
                push_ctrl("\n</tool_response><|im_end|>\n");
            } else {
                push_ctrl("<|im_start|>");
                encode_plain(role->text, out);
                encode_plain("\n", out);
                encode_plain(body, out);
                if (const Json *tcs = m.find("tool_calls"); tcs && tcs->type == Json::Type::array) {
                    for (const auto &tc : tcs->items) {
                        const Json *fn = tc.find("function");
                        const Json *fn_name = fn ? fn->find("name") : nullptr;
                        if (fn_name && fn_name->type == Json::Type::string) {
                            push_ctrl("\n<tool_call>\n<function=");
                            encode_plain(fn_name->text, out);
                            encode_plain(">\n", out);
                            const Json *fa = fn->find("arguments");
                            if (fa && fa->type == Json::Type::string) {
                                try {
                                    const Json aj = parse_json(fa->text);
                                    if (aj.type == Json::Type::object) {
                                        for (const auto &kv : aj.fields) {
                                            std::string val;
                                            if (kv.second.type == Json::Type::string) val = kv.second.text;
                                            else append_python_json(val, kv.second);
                                            encode_plain("<parameter=" + kv.first + ">" + val + "</parameter>\n", out);
                                        }
                                    }
                                } catch (...) {
                                }
                            }
                            push_ctrl("</function>\n</tool_call>");
                        }
                    }
                }
                push_ctrl("<|im_end|>\n");
            }
        }
        if (add_generation_prompt) {
            push_ctrl("<|im_start|>assistant\n");
            if (!enable_thinking) {
                push_ctrl("<think>\n\n</think>\n\n");
            }
        }
        return out;
    }
};

// Render Qwen3.8 ChatML prompt (supporting `tools` XML declarations for `qwen3_xml` tool calling).
inline std::string render_qwen38_chat(const Json &messages, const Json *tools, bool add_generation_prompt = true) {
    std::string out;
    if (tools && tools->type == Json::Type::array && !tools->items.empty()) {
        out += "<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n"
               "For each function call, return a tool call inside <tool_call></tool_call> XML tags:\n"
               "<tool_call>\n<function=example_name>\n<parameter=arg1>value1</parameter>\n</function>\n</tool_call>\n"
               "<tools>\n";
        for (const auto &t : tools->items) {
            append_python_json(out, t);
            out += "\n";
        }
        out += "</tools><|im_end|>\n";
    }
    for (const auto &m : messages.items) {
        const Json *role = m.find("role");
        const Json *content = m.find("content");
        if (!role || role->type != Json::Type::string) continue;
        out += "<|im_start|>" + role->text + "\n";
        if (content && content->type == Json::Type::string) {
            out += content->text;
        }
        out += "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

// Parse `<think>...</think>` and `<tool_call>...</tool_call>` (both `qwen3_xml` and JSON formats).
inline ParsedReply parse_qwen38_reply(std::string_view raw) {
    ParsedReply res;
    std::string body_owned;
    std::string_view body = raw;
    if (const size_t ts = body.find("<think>"); ts != std::string_view::npos) {
        const size_t te = body.find("</think>", ts + 7u);
        if (te != std::string_view::npos) {
            res.reasoning = std::string(body.substr(ts + 7u, te - (ts + 7u)));
            std::string_view post = body.substr(te + 8u);
            while (!post.empty() && (post.front() == '\n' || post.front() == '\r')) post.remove_prefix(1u);
            if (ts > 0u) {
                body_owned = std::string(body.substr(0u, ts));
                body_owned.append(post);
                body = body_owned;
            } else {
                body = post;
            }
        } else {
            // Unclosed <think> (hit max_tokens inside reasoning): keep prefix in content, remainder in reasoning!
            res.reasoning = std::string(body.substr(ts + 7u));
            body = body.substr(0u, ts);
        }
    }
    size_t pos = 0u;
    std::string clean;
    while (pos < body.size()) {
        const size_t cs = body.find("<tool_call>", pos);
        if (cs == std::string_view::npos) {
            clean.append(body.substr(pos));
            break;
        }
        clean.append(body.substr(pos, cs - pos));
        const size_t ce = body.find("</tool_call>", cs + 11u);
        if (ce == std::string_view::npos) {
            clean.append(body.substr(cs));
            break;
        }
        std::string_view inner = body.substr(cs + 11u, ce - (cs + 11u));
        // Support qwen3_xml: <function=NAME><parameter=K>V</parameter></function>
        const size_t fs = inner.find("<function=");
        if (fs != std::string_view::npos) {
            const size_t fe = inner.find('>', fs + 10u);
            if (fe != std::string_view::npos) {
                ParsedToolCall tc;
                tc.name = std::string(inner.substr(fs + 10u, fe - (fs + 10u)));
                std::string args = "{";
                size_t p = fe + 1u;
                bool first = true;
                while (true) {
                    const size_t ps = inner.find("<parameter=", p);
                    if (ps == std::string_view::npos) break;
                    const size_t pe = inner.find('>', ps + 11u);
                    const size_t pc = inner.find("</parameter>", pe);
                    if (pe == std::string_view::npos || pc == std::string_view::npos) break;
                    std::string_view k = inner.substr(ps + 11u, pe - (ps + 11u));
                    std::string_view v = inner.substr(pe + 1u, pc - (pe + 1u));
                    while (!v.empty() && (v.front() == '\n' || v.front() == '\r')) v.remove_prefix(1u);
                    while (!v.empty() && (v.back() == '\n' || v.back() == '\r')) v.remove_suffix(1u);
                    if (!first) args += ",";
                    first = false;
                    append_json(args, k);
                    args += ":";
                    // Preserve typed JSON values (numbers, booleans, arrays, objects, null); quote plain strings!
                    bool typed = false;
                    if (!v.empty()) {
                        try {
                            const Json pv = parse_json(v);
                            if (pv.type != Json::Type::string) {
                                append_python_json(args, pv);
                                typed = true;
                            }
                        } catch (...) {
                        }
                    }
                    if (!typed) {
                        append_json(args, v);
                    }
                    p = pc + 12u;
                }
                args += "}";
                tc.arguments_json = std::move(args);
                res.tool_calls.push_back(std::move(tc));
            }
        } else {
            // Fallback JSON tool call: {"name": "...", "arguments": {...}}
            try {
                const Json j = parse_json(inner);
                const Json *jn = j.find("name");
                const Json *ja = j.find("arguments");
                if (jn && jn->type == Json::Type::string) {
                    ParsedToolCall tc;
                    tc.name = jn->text;
                    if (ja) {
                        if (ja->type == Json::Type::string) tc.arguments_json = ja->text;
                        else append_python_json(tc.arguments_json, *ja);
                    } else {
                        tc.arguments_json = "{}";
                    }
                    res.tool_calls.push_back(std::move(tc));
                }
            } catch (...) {
            }
        }
        pos = ce + 12u;
    }
    res.content = std::move(clean);
    return res;
}

} // namespace q38tok
