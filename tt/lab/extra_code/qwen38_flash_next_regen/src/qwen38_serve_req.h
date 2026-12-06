// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// OpenAI HTTP/1.1 + SSE request validation, UTF-8 checking, stop-string holdback,
// multimodal `image_url` prompt encoding, and response JSON/SSE formatters for unified `tt-lab serve`.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "json.h"
#include "qwen38_grammar_tools.h"
#include "qwen38_hf_tok.h"
#include "qwen38_prefix_cache.h"
#include "qwen38_sampler.h"
#include "qwen38_unified_vis.h"

namespace q38srv {

inline bool is_valid_utf8(std::string_view s) {
    size_t i = 0u;
    while (i < s.size()) {
        const uint8_t b0 = uint8_t(s[i]);
        if (b0 < 0x80u) { ++i; continue; }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= s.size() || (uint8_t(s[i + 1u]) & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= s.size()) return false;
            const uint8_t b1 = uint8_t(s[i + 1u]), b2 = uint8_t(s[i + 2u]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) return false;
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= s.size()) return false;
            const uint8_t b1 = uint8_t(s[i + 1u]), b2 = uint8_t(s[i + 2u]), b3 = uint8_t(s[i + 3u]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            if ((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u)) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

inline size_t valid_utf8_prefix_len(std::string_view s) {
    size_t i = 0u;
    while (i < s.size()) {
        const uint8_t c = uint8_t(s[i]);
        size_t need = 1u;
        if (c < 0x80u) need = 1u;
        else if (c >= 0xC2u && c <= 0xDFu) need = 2u;
        else if (c >= 0xE0u && c <= 0xEFu) need = 3u;
        else if (c >= 0xF0u && c <= 0xF4u) need = 4u;
        else { ++i; continue; } // invalid stray byte: advance 1 so ASCII/stop seqs are never stalled
        if (i + need > s.size()) break;
        bool ok = true;
        for (size_t k = 1u; k < need; ++k) {
            if ((uint8_t(s[i + k]) & 0xC0u) != 0x80u) { ok = false; break; }
        }
        i += ok ? need : 1u;
    }
    return i;
}

struct ImageEmbedSpan {
    size_t start_pos = 0u;
    std::vector<uint16_t> emb_bf16; // [n_merged * 2560]
};

struct ParsedRequest {
    uint64_t req_id = 0u;
    int fd = -1;
    bool is_chat = true;
    bool stream = false;
    bool include_usage = true;
    bool ignore_eos = false;
    bool enable_thinking = true;
    size_t max_tokens = 512u;
    std::string cache_key;
    std::vector<std::string> stop_seqs;
    q38::SamplerParams sampler{};
    q38gram::GrammarSpec grammar_spec{};
    std::shared_ptr<q38gram::GrammarProgram> grammar_prog;
    std::vector<int32_t> prompt_tokens;
    PagedPrefixCache::MediaKeys media_keys;
    std::vector<ImageEmbedSpan> images;
    std::chrono::steady_clock::time_point arrive_time;
};

inline q38::SamplerParams parse_and_validate_sampler(const Json &req) {
    q38::SamplerParams sp{};
    auto req_num = [&](const char *k) -> const Json * {
        const Json *v = req.find(k);
        if (!v || v->type == Json::Type::null) return nullptr;
        if (v->type != Json::Type::number || !std::isfinite(v->number))
            throw RequestError(std::string(k) + " must be a finite number");
        return v;
    };
    if (const Json *v = req_num("temperature")) {
        if (v->number < 0.0) throw RequestError("temperature must be >= 0");
        sp.temperature = float(v->number);
    }
    if (const Json *v = req_num("top_k")) {
        if (std::floor(v->number) != v->number || v->number < -1.0 || v->number > 1e9)
            throw RequestError("top_k must be an integer >= -1");
        sp.top_k = int(v->number);
    }
    if (const Json *v = req_num("top_p")) {
        if (v->number <= 0.0 || v->number > 1.0) throw RequestError("top_p must be in (0, 1]");
        sp.top_p = float(v->number);
    }
    if (const Json *v = req_num("min_p")) {
        if (v->number < 0.0 || v->number > 1.0) throw RequestError("min_p must be in [0, 1]");
        sp.min_p = float(v->number);
    }
    if (const Json *v = req_num("presence_penalty")) sp.presence_penalty = float(v->number);
    if (const Json *v = req_num("frequency_penalty")) sp.frequency_penalty = float(v->number);
    if (const Json *v = req_num("repetition_penalty")) {
        if (v->number <= 0.0) throw RequestError("repetition_penalty must be > 0");
        sp.repetition_penalty = float(v->number);
    }
    if (const Json *v = req_num("seed")) {
        if (std::floor(v->number) != v->number || v->number < -9.0e18 || v->number > 9.0e18)
            throw RequestError("seed must be an int64 integer");
        sp.seed = uint64_t(static_cast<int64_t>(v->number));
    }
    return sp;
}

inline void parse_common_fields(const Json &req, uint32_t max_seq_len, bool is_chat, ParsedRequest &out) {
    out.is_chat = is_chat;
    if (const Json *nv = req.find("n"); nv && nv->type != Json::Type::null) {
        if (nv->type != Json::Type::number || !std::isfinite(nv->number) || nv->number != 1.0)
            throw RequestError("only integer n=1 is supported");
    }
    if (const Json *st = req.find("stream"); st && st->type != Json::Type::null) {
        if (st->type != Json::Type::boolean) throw RequestError("stream must be a boolean");
        out.stream = st->boolean;
    }
    if (const Json *so = req.find("stream_options"); so && so->type != Json::Type::null) {
        if (so->type != Json::Type::object) throw RequestError("stream_options must be an object");
        if (const Json *iu = so->find("include_usage"); iu && iu->type != Json::Type::null) {
            if (iu->type != Json::Type::boolean) throw RequestError("stream_options.include_usage must be a boolean");
            out.include_usage = iu->boolean;
        }
    }
    if (const Json *ie = req.find("ignore_eos"); ie && ie->type != Json::Type::null) {
        if (ie->type != Json::Type::boolean) throw RequestError("ignore_eos must be a boolean");
        out.ignore_eos = ie->boolean;
    }
    if (const Json *pk = req.find("prompt_cache_key"); pk && pk->type != Json::Type::null) {
        if (pk->type != Json::Type::string) throw RequestError("prompt_cache_key must be a string");
        out.cache_key = pk->text;
    }
    if (const Json *ck = req.find("chat_template_kwargs"); ck && ck->type != Json::Type::null) {
        if (ck->type != Json::Type::object) throw RequestError("chat_template_kwargs must be an object");
        if (const Json *et = ck->find("enable_thinking"); et && et->type != Json::Type::null) {
            if (et->type != Json::Type::boolean) throw RequestError("enable_thinking must be a boolean");
            out.enable_thinking = et->boolean;
        }
    }
    size_t mt = is_chat ? size_t(max_seq_len) : 128u;
    const Json *mct = req.find("max_completion_tokens");
    const Json *mtj = (mct && mct->type != Json::Type::null) ? mct : req.find("max_tokens");
    if (mtj && mtj->type != Json::Type::null) {
        if (mtj->type != Json::Type::number || !std::isfinite(mtj->number) || std::floor(mtj->number) != mtj->number ||
            mtj->number < 1.0)
            throw RequestError("max_tokens must be an integer >= 1");
        mt = size_t(std::min(mtj->number, double(max_seq_len)));
    }
    out.max_tokens = mt;
    if (const Json *sp = req.find("stop"); sp && sp->type != Json::Type::null) {
        if (sp->type == Json::Type::string) {
            if (!sp->text.empty()) out.stop_seqs.push_back(sp->text);
        } else if (sp->type == Json::Type::array) {
            if (sp->items.size() > 8u) throw RequestError("stop array supports at most 8 sequences");
            for (const auto &it : sp->items) {
                if (it.type != Json::Type::string) throw RequestError("stop array entries must be strings");
                if (!it.text.empty()) out.stop_seqs.push_back(it.text);
            }
        } else {
            throw RequestError("stop must be a string or array of strings");
        }
    }
    out.sampler = parse_and_validate_sampler(req);
    out.grammar_spec = q38gram::parse_grammar_spec(req, is_chat);
    if (out.grammar_spec.needs_grammar()) {
        const bool strict_body = (out.grammar_spec.response_mode != q38gram::GrammarSpec::ResponseMode::Text) ||
                                 (out.grammar_spec.tool_choice == q38gram::ToolChoiceMode::Required) ||
                                 (out.grammar_spec.tool_choice == q38gram::ToolChoiceMode::Named);
        // Audit H18: Disable thinking under tiny max_tokens (< 32) on strict structured output so budget never starves!
        const bool allow_think = is_chat && out.enable_thinking && !(strict_body && out.max_tokens < 32u);
        const uint32_t tbudget = (allow_think && strict_body) ? uint32_t((out.max_tokens * 2u) / 3u) : 0u;
        out.grammar_prog = q38gram::compile_grammar_spec(out.grammar_spec, q38gram::GrammarTokenIds{}, allow_think,
                                                         tbudget);
    }
}

inline std::vector<int32_t> encode_chat_with_optional_vision(const q38tok::HfBpeTokenizer &tok,
                                                             q38uni::Qwen38UnifiedRuntime &rt,
                                                             q38uni::UnifiedVisionTower &vis, const Json &messages,
                                                             const Json *tools, bool enable_thinking,
                                                             PagedPrefixCache::MediaKeys &media_keys,
                                                             std::vector<ImageEmbedSpan> &images) {
    // Fast path: if no `image_url` part exists anywhere, delegate directly to `tok.encode_qwen38_chat`.
    bool has_img = false;
    for (const auto &m : messages.items) {
        if (const Json *c = m.find("content"); c && c->type == Json::Type::array) {
            for (const auto &p : c->items) {
                if (p.find("image_url") != nullptr) { has_img = true; break; }
            }
        }
    }
    if (!has_img) return tok.encode_qwen38_chat(messages, tools, true, enable_thinking);
    if (!vis.loaded) throw std::runtime_error("image_url requested but Vision Tower is not loaded");

    // Multimodal path: build ChatML with `<|vision_start|> + N_merged * <|image_pad|> + <|vision_end|>`.
    const auto vs_tok = tok.encode("<|vision_start|>");
    const auto vp_tok = tok.encode("<|image_pad|>");
    const auto ve_tok = tok.encode("<|vision_end|>");
    if (vs_tok.empty() || vp_tok.empty() || ve_tok.empty())
        throw std::runtime_error("tokenizer missing <|vision_start|>/<|image_pad|>/<|vision_end|>");

    std::vector<int32_t> out;
    auto push_ctrl = [&](std::string_view s) {
        const auto t = tok.encode(s);
        out.insert(out.end(), t.begin(), t.end());
    };
    std::string sys_text;
    for (const auto &m : messages.items) {
        const Json *role = m.find("role");
        const Json *content = m.find("content");
        if (!role || role->type != Json::Type::string || role->text != "system") continue;
        if (content && content->type == Json::Type::string) {
            if (!sys_text.empty()) sys_text += "\n";
            sys_text += content->text;
        } else if (content && content->type == Json::Type::array) {
            for (const auto &p : content->items) {
                if (p.find("image_url") != nullptr) throw RequestError("image_url is not supported in system messages");
                if (const Json *txt = p.find("text"); txt && txt->type == Json::Type::string) {
                    if (!sys_text.empty()) sys_text += "\n";
                    sys_text += txt->text;
                }
            }
        }
    }
    const bool has_tools = tools && tools->type == Json::Type::array && !tools->items.empty();
    if (!sys_text.empty() || has_tools) {
        push_ctrl("<|im_start|>system\n");
        if (!sys_text.empty()) tok.encode_plain_text(sys_text, out);
        if (has_tools) {
            std::string tb = sys_text.empty() ? "" : "\n\n";
            tb += "# Tools\n\nYou may call one or more functions to assist with the user query.\n"
                  "For each function call, return a tool call inside <tool_call></tool_call> XML tags:\n"
                  "<tool_call>\n<function=example_name>\n<parameter=arg1>value1</parameter>\n</function>\n</tool_call>\n"
                  "<tools>\n";
            push_ctrl(tb);
            // Audit H17: Encode user-controlled tools JSON as plain text (never push_ctrl!) to block token injection!
            std::string tjson;
            for (const auto &t : tools->items) { append_python_json(tjson, t); tjson += "\n"; }
            tok.encode_plain_text(tjson, out);
            push_ctrl("</tools>");
        }
        push_ctrl("<|im_end|>\n");
    }
    for (const auto &m : messages.items) {
        const Json *role = m.find("role");
        const Json *content = m.find("content");
        if (!role || role->type != Json::Type::string || role->text == "system") continue;
        if (role->text == "tool") {
            push_ctrl("<|im_start|>user\n<tool_response>\n");
            if (content && content->type == Json::Type::string) {
                tok.encode_plain_text(content->text, out);
            } else if (content && content->type == Json::Type::array) {
                for (const auto &p : content->items) {
                    if (p.find("image_url") != nullptr) throw RequestError("image_url is not supported in tool messages");
                    if (const Json *txt = p.find("text"); txt && txt->type == Json::Type::string)
                        tok.encode_plain_text(txt->text, out);
                }
            }
            push_ctrl("\n</tool_response><|im_end|>\n");
            continue;
        }
        push_ctrl("<|im_start|>");
        tok.encode_plain_text(role->text + "\n", out);
        if (content && content->type == Json::Type::string) {
            tok.encode_plain_text(content->text, out);
        } else if (content && content->type == Json::Type::array) {
            for (const auto &part : content->items) {
                if (const Json *txt = part.find("text"); txt && txt->type == Json::Type::string) {
                    tok.encode_plain_text(txt->text, out);
                } else if (const Json *iu = part.find("image_url")) {
                    std::string url;
                    if (iu->type == Json::Type::string) url = iu->text;
                    else if (iu->type == Json::Type::object) {
                        if (const Json *u = iu->find("url"); u && u->type == Json::Type::string) url = u->text;
                    }
                    if (url.empty()) throw std::runtime_error("image_url missing url string");
                    std::vector<float> patches;
                    uint32_t gT = 1u, gH = 0u, gW = 0u;
                    q38uni::UnifiedVisionTower::decode_image_to_patches(url, 224u, 224u, patches, gT, gH, gW);
                    ImageEmbedSpan span{};
                    const std::string key = vis.encode_patches(rt, patches.data(), gT, gH, gW, span.emb_bf16, nullptr);
                    out.insert(out.end(), vs_tok.begin(), vs_tok.end());
                    span.start_pos = out.size();
                    media_keys.emplace_back(span.start_pos, key);
                    const size_t n_merged = span.emb_bf16.size() / TT_Q38_DIM;
                    for (size_t k = 0u; k < n_merged; ++k) out.push_back(vp_tok[0]);
                    out.insert(out.end(), ve_tok.begin(), ve_tok.end());
                    images.push_back(std::move(span));
                }
            }
        }
        if (const Json *tcs = m.find("tool_calls"); tcs && tcs->type == Json::Type::array) {
            for (const auto &tc : tcs->items) {
                const Json *fn = tc.find("function");
                const Json *fn_name = fn ? fn->find("name") : nullptr;
                if (fn_name && fn_name->type == Json::Type::string) {
                    push_ctrl("\n<tool_call>\n<function=");
                    tok.encode_plain_text(fn_name->text + ">\n", out);
                    if (const Json *fa = fn->find("arguments"); fa && fa->type == Json::Type::string) {
                        try {
                            const Json aj = parse_json(fa->text);
                            if (aj.type == Json::Type::object) {
                                for (const auto &kv : aj.fields) {
                                    std::string val;
                                    if (kv.second.type == Json::Type::string) val = kv.second.text;
                                    else append_python_json(val, kv.second);
                                    tok.encode_plain_text("<parameter=" + kv.first + ">" + val + "</parameter>\n", out);
                                }
                            }
                        } catch (...) {}
                    }
                    push_ctrl("</function>\n</tool_call>");
                }
            }
        }
        push_ctrl("<|im_end|>\n");
    }
    push_ctrl("<|im_start|>assistant\n");
    if (!enable_thinking) push_ctrl("<think>\n\n</think>\n\n");
    return out;
}

inline std::string make_sse_delta(const std::string &cid, const std::string &model, bool is_chat, bool think_mode,
                                  std::string_view text) {
    if (is_chat) {
        std::string ev = "data: {\"id\":";
        append_json(ev, cid);
        ev += ",\"object\":\"chat.completion.chunk\",\"model\":";
        append_json(ev, model);
        ev += ",\"choices\":[{\"index\":0,\"delta\":{\"";
        ev += think_mode ? "reasoning_content" : "content";
        ev += "\":";
        append_json(ev, text);
        ev += "},\"finish_reason\":null}]}\n\n";
        return ev;
    }
    std::string ev = "data: {\"id\":";
    append_json(ev, cid);
    ev += ",\"object\":\"text_completion\",\"model\":";
    append_json(ev, model);
    ev += ",\"choices\":[{\"index\":0,\"text\":";
    append_json(ev, text);
    ev += ",\"finish_reason\":null}]}\n\n";
    return ev;
}

inline std::string make_usage_json(size_t prompt_toks, size_t gen_toks, size_t cached_toks, size_t reasoning_toks) {
    return "{\"prompt_tokens\":" + std::to_string(prompt_toks) + ",\"completion_tokens\":" + std::to_string(gen_toks) +
           ",\"total_tokens\":" + std::to_string(prompt_toks + gen_toks) +
           ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_toks) +
           "},\"completion_tokens_details\":{\"reasoning_tokens\":" + std::to_string(reasoning_toks) + "}}";
}

} // namespace q38srv
