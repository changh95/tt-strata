// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Implementation of `UnifiedEngine` admission, Track 3 / Track 2 suffix prefill,
// Track 1 / Track 2/4 continuous-batching decode steps, prefix cache save/restore, and SSE token emission.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace q38srv {

inline void UnifiedEngine::prepare_multimodal_prompt(const Json &messages, const Json *tools, ParsedRequest &req) {
    bool has_img = false;
    for (const auto &m : messages.items) {
        if (const Json *c = m.find("content"); c && c->type == Json::Type::array) {
            for (const auto &p : c->items)
                if (p.find("image_url") != nullptr) { has_img = true; break; }
        }
    }
    if (has_img) flush_all_l1_to_dram(true);
    req.prompt_tokens = encode_chat_with_optional_vision(tokenizer, rt_, vis_, messages, tools, req.enable_thinking,
                                                         req.media_keys, req.images);
}

inline void UnifiedEngine::emit_token(ActiveSlot &s, int32_t tok) {
    if (s.finished) return;
    if (!s.req.ignore_eos && (tok == q38tok::kTokImEnd || tok == q38tok::kTokEot)) {
        s.finished = true;
        s.finish_reason = "stop";
        return;
    }
    if (!s.has_first_tok) {
        s.first_tok_time = std::chrono::steady_clock::now();
        s.has_first_tok = true;
    }
    s.gen_tokens.push_back(tok);
    s.full_tokens.push_back(tok);

    const bool is_think_tok = s.req.is_chat && (tok == q38tok::kTokThinkStart || tok == q38tok::kTokThinkEnd);
    if (s.in_think && tok != q38tok::kTokThinkEnd) ++s.reasoning_tokens;
    const bool prev_think = s.in_think;
    if (is_think_tok) s.in_think = (tok == q38tok::kTokThinkStart);

    auto emit_stream_tool_calls = [&](const std::string &xml_chunk) {
        const q38tok::ParsedReply pr = q38gram::parse_qwen38_reply_with_tools(xml_chunk, s.req.grammar_spec.tools);
        for (const auto &tc : pr.tool_calls) {
            std::string ev = "data: {\"id\":\"" + s.cid + "\",\"object\":\"chat.completion.chunk\",\"model\":";
            append_json(ev, opts_.served_model_name);
            ev += ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" +
                  std::to_string(s.tool_call_idx) + ",\"id\":\"call_" + std::to_string(s.req.req_id) + "_" +
                  std::to_string(s.tool_call_idx) + "\",\"type\":\"function\",\"function\":{\"name\":";
            append_json(ev, tc.name);
            ev += ",\"arguments\":";
            append_json(ev, tc.arguments_json);
            ev += "}}]},\"finish_reason\":null}]}\n\n";
            s.out_bytes += ev;
            ++s.tool_call_idx;
        }
    };

    if (s.req.stream) {
        if (!s.sse_hdr_sent) {
            s.out_bytes += "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                           "Connection: close\r\n\r\n";
            s.sse_hdr_sent = true;
        }
        auto flush_text = [&](std::string_view txt, bool think_m) {
            if (!txt.empty()) s.out_bytes += make_sse_delta(s.cid, opts_.served_model_name, s.req.is_chat, think_m, txt);
        };
        if (s.req.is_chat && (tok == q38tok::kTokToolStart || s.in_tool_call)) {
            if (tok == q38tok::kTokToolStart) {
                if (!s.stop_buf.empty()) { flush_text(s.stop_buf, prev_think); s.stop_buf.clear(); }
                if (!s.pending_utf8.empty()) { flush_text(s.pending_utf8, prev_think); s.pending_utf8.clear(); }
                s.in_tool_call = true;
                s.tool_buf = "<tool_call>";
            } else if (tok == q38tok::kTokToolEnd) {
                s.tool_buf += "</tool_call>";
                emit_stream_tool_calls(s.tool_buf);
                s.tool_buf.clear();
                s.in_tool_call = false;
            } else {
                s.tool_buf += tokenizer.decode_token(tok);
            }
        } else if (is_think_tok) {
            const std::string tag = (tok == q38tok::kTokThinkStart) ? "<think>" : "</think>";
            for (const auto &st : s.req.stop_seqs) {
                if (st == tag || (s.stop_buf + tag).find(st) != std::string::npos) {
                    const std::string comb = s.stop_buf + tag;
                    const size_t p = comb.find(st);
                    flush_text(std::string_view(comb).substr(0u, std::min(p, s.stop_buf.size())), prev_think);
                    s.stop_buf.clear();
                    s.pending_utf8.clear();
                    s.finished = true;
                    s.finish_reason = "stop";
                    return;
                }
            }
            if (!s.stop_buf.empty()) { flush_text(s.stop_buf, prev_think); s.stop_buf.clear(); }
            if (!s.pending_utf8.empty()) { flush_text(s.pending_utf8, prev_think); s.pending_utf8.clear(); }
        } else {
            s.pending_utf8 += tokenizer.decode_token(tok);
            const size_t ok_len = valid_utf8_prefix_len(s.pending_utf8);
            if (ok_len > 0u) {
                s.stop_buf.append(s.pending_utf8, 0u, ok_len);
                s.pending_utf8.erase(0u, ok_len);
                if (!s.req.stop_seqs.empty()) {
                    size_t earliest = std::string::npos;
                    for (const auto &st : s.req.stop_seqs) {
                        const size_t p = s.stop_buf.find(st);
                        if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) earliest = p;
                    }
                    if (earliest != std::string::npos) {
                        flush_text(std::string_view(s.stop_buf).substr(0u, earliest), s.in_think);
                        s.stop_buf.clear();
                        s.pending_utf8.clear();
                        s.finished = true;
                        s.finish_reason = "stop";
                        return;
                    }
                    size_t max_sl = 0u;
                    for (const auto &st : s.req.stop_seqs) max_sl = std::max(max_sl, st.size());
                    const size_t hold = (max_sl > 1u) ? (max_sl - 1u) : 0u;
                    if (s.stop_buf.size() > hold) {
                        const size_t emit_n = s.stop_buf.size() - hold;
                        flush_text(std::string_view(s.stop_buf).substr(0u, emit_n), s.in_think);
                        s.stop_buf.erase(0u, emit_n);
                    }
                } else {
                    flush_text(s.stop_buf, s.in_think);
                    s.stop_buf.clear();
                }
            }
        }
    } else if (!s.req.stop_seqs.empty()) {
        const std::string piece = tokenizer.decode_token(tok);
        s.stop_buf += piece;
        size_t max_sl = 0u;
        for (const auto &st : s.req.stop_seqs) {
            max_sl = std::max(max_sl, st.size());
            if (s.stop_buf.find(st) != std::string::npos) {
                s.finished = true;
                s.finish_reason = "stop";
                return;
            }
        }
        const size_t keep = (max_sl > 1u) ? (max_sl - 1u) : 0u;
        if (s.stop_buf.size() > keep + 64u) s.stop_buf.erase(0u, s.stop_buf.size() - keep);
    }
    if (s.gen_tokens.size() >= s.req.max_tokens || s.pos + 1u >= opts_.max_seq_len) {
        s.finished = true;
        s.finish_reason = "length";
    }
}

inline void UnifiedEngine::finalize_slot_output(ActiveSlot &s) {
    if (s.client_disconnected) return;
    const std::string usage = make_usage_json(s.req.prompt_tokens.size(), s.gen_tokens.size(), s.cached_prefix_tokens,
                                              s.reasoning_tokens);
    if (s.req.stream) {
        if (!s.sse_hdr_sent) {
            s.out_bytes += "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                           "Connection: close\r\n\r\n";
            s.sse_hdr_sent = true;
        }
        if (!s.stop_buf.empty()) {
            s.out_bytes += make_sse_delta(s.cid, opts_.served_model_name, s.req.is_chat, s.in_think, s.stop_buf);
            s.stop_buf.clear();
        }
        if (!s.pending_utf8.empty()) {
            s.out_bytes += make_sse_delta(s.cid, opts_.served_model_name, s.req.is_chat, s.in_think, s.pending_utf8);
            s.pending_utf8.clear();
        }
        if (!s.tool_buf.empty()) {
            s.out_bytes += make_sse_delta(s.cid, opts_.served_model_name, s.req.is_chat, false, s.tool_buf);
            s.tool_buf.clear();
        }
        const std::string fin_r = (s.tool_call_idx > 0u) ? "tool_calls" : s.finish_reason;
        std::string fin = "data: {\"id\":\"" + s.cid + "\",\"object\":\"" +
                          (s.req.is_chat ? "chat.completion.chunk" : "text_completion") + "\",\"model\":";
        append_json(fin, opts_.served_model_name);
        fin += ",\"choices\":[{\"index\":0,";
        fin += s.req.is_chat ? "\"delta\":{}" : "\"text\":\"\"";
        fin += ",\"finish_reason\":\"" + fin_r + "\"}]";
        if (s.req.include_usage) fin += ",\"usage\":" + usage;
        fin += "}\n\ndata: [DONE]\n\n";
        s.out_bytes += fin;
    } else {
        std::string raw = tokenizer.decode(s.gen_tokens);
        for (const auto &st : s.req.stop_seqs) {
            if (const size_t p = raw.find(st); p != std::string::npos) raw.resize(p);
        }
        std::string body;
        if (s.req.is_chat) {
            const q38tok::ParsedReply parsed = q38gram::parse_qwen38_reply_with_tools(raw, s.req.grammar_spec.tools);
            const std::string fin_r = !parsed.tool_calls.empty() ? "tool_calls" : s.finish_reason;
            body = "{\"id\":\"" + s.cid + "\",\"object\":\"chat.completion\",\"model\":";
            append_json(body, opts_.served_model_name);
            body += ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
            append_json(body, parsed.content);
            if (!parsed.reasoning.empty()) { body += ",\"reasoning_content\":"; append_json(body, parsed.reasoning); }
            if (!parsed.tool_calls.empty()) {
                body += ",\"tool_calls\":[";
                for (size_t i = 0u; i < parsed.tool_calls.size(); ++i) {
                    if (i) body += ",";
                    body += "{\"id\":\"call_" + std::to_string(s.req.req_id) + "_" + std::to_string(i) +
                            "\",\"type\":\"function\",\"function\":{\"name\":";
                    append_json(body, parsed.tool_calls[i].name);
                    body += ",\"arguments\":";
                    append_json(body, parsed.tool_calls[i].arguments_json);
                    body += "}}";
                }
                body += "]";
            }
            body += "},\"finish_reason\":\"" + fin_r + "\"}],\"usage\":" + usage + "}";
        } else {
            body = "{\"id\":\"" + s.cid + "\",\"object\":\"text_completion\",\"model\":";
            append_json(body, opts_.served_model_name);
            body += ",\"choices\":[{\"index\":0,\"text\":";
            append_json(body, raw);
            body += ",\"finish_reason\":\"" + s.finish_reason + "\"}],\"usage\":" + usage + "}";
        }
        s.out_bytes += "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    }
    const auto now = std::chrono::steady_clock::now();
    const double ttft_ms = s.has_first_tok
                               ? std::chrono::duration<double, std::milli>(s.first_tok_time - s.req.arrive_time).count()
                               : 0.0;
    const double dec_ms = (s.has_first_tok && s.gen_tokens.size() > 1u)
                              ? std::chrono::duration<double, std::milli>(now - s.first_tok_time).count()
                              : 0.0;
    const double tps = (dec_ms > 0.0) ? (1000.0 * double(s.gen_tokens.size() - 1u) / dec_ms) : 0.0;
    const double ms_rnd = (s.decode_rounds > 0u && dec_ms > 0.0) ? (dec_ms / double(s.decode_rounds)) : 0.0;
    std::printf("[serve] #%llu u=%u %s stream=%d gram=%d prompt=%zu (cached=%zu) gen=%zu rnds=%u ms_rnd=%.2f "
                "ttft=%.1fms dec=%.1ft/s fin=%s\n",
                (unsigned long long)s.req.req_id, s.uslot, s.req.is_chat ? "chat" : "cmpl", int(s.req.stream),
                int(s.req.grammar_prog != nullptr), s.req.prompt_tokens.size(), s.cached_prefix_tokens,
                s.gen_tokens.size(), s.decode_rounds, ms_rnd, ttft_ms, tps, s.finish_reason.c_str());
    if (md_.lane_opts.enabled) {
        // Q-L B3: the lane over this request (host side) and, from the device's timing words, the last step's layers that
        // had CPU experts: the root's wait for p3 and MoE start -> p3 arrival (1,350 MHz cycles -> us).
        const q38lane::CpuLaneStats &ls = rt_.cpu_lane_stats();
        const uint64_t n_rec = ls.layers - lane_prev_.layers;
        uint32_t tm[TT_Q38_RLOG_LAYERS][4]{};
        rt_.read_cpu_lane_timing(tm);
        uint32_t n_l = 0u;
        double wait_us = 0.0, arr_us = 0.0;
        for (uint32_t l = 0u; l < TT_Q38_RLOG_LAYERS; ++l) {
            if (tm[l][0] == 0u) continue;
            ++n_l;
            wait_us += double(tm[l][2]) / 1350.0;
            arr_us += double(tm[l][3]) / 1350.0;
        }
        std::printf("[serve] #%llu CPU lane: %llu records, %llu CPU experts, %llu routes, host %.1f us/record (compute %.1f), "
                    "%llu failures | device (last step, %u layers): p3 wait %.1f us, MoE start -> p3 %.1f us per layer\n",
                    (unsigned long long)s.req.req_id, (unsigned long long)n_rec,
                    (unsigned long long)(ls.cpu_experts - lane_prev_.cpu_experts),
                    (unsigned long long)(ls.routes - lane_prev_.routes),
                    n_rec ? (ls.host_us - lane_prev_.host_us) / double(n_rec) : 0.0,
                    n_rec ? (ls.compute_us - lane_prev_.compute_us) / double(n_rec) : 0.0,
                    (unsigned long long)(ls.failures - lane_prev_.failures), n_l, n_l ? wait_us / n_l : 0.0,
                    n_l ? arr_us / n_l : 0.0);
        lane_prev_ = ls;
    }
    std::fflush(stdout);
}

inline void UnifiedEngine::save_slot_snapshot(uint32_t u, bool copy_hres) {
    ActiveSlot &s = slots_[u];
    if (!pcache_.enabled() || s.pos < 16u || s.full_tokens.size() < s.pos) return;
    const std::vector<int32_t> snap_toks(s.full_tokens.begin(), s.full_tokens.begin() + ptrdiff_t(s.pos));
    size_t exact_m = 0u;
    const int ex = pcache_.find_longest_prefix(snap_toks, s.req.media_keys, s.req.cache_key, exact_m, true);
    if (ex >= 0 && exact_m == snap_toks.size()) return; // Already cached at exact length!

    const auto sp = pcache_.prepare_save(snap_toks, snap_toks.size(), s.req.media_keys, s.req.cache_key, s.ple_prev,
                                         copy_hres);
    drain_prefix_spills(); // tt-strata Q-L C2-1: the evicted entries' bytes, before this save overwrites them
    if (sp.slot < 0) return;
    Q38CacheCopyDesc cc = make_cc_base(u, uint32_t(sp.slot));
    cc.mode = TT_Q38_CC_MODE_SAVE;
    cc.flags = (copy_hres ? TT_Q38_CC_FLAG_COPY_HRES : 0u);
    bool bm_l1 = false;
    if (rt_.active_image() == q38uni::ActiveImage::decode && l1_gdn_slot_ == int(u)) {
        cc.flags |= TT_Q38_CC_FLAG_FLUSH_L1;
    } else if (rt_.active_image() == q38uni::ActiveImage::batch_mtp) {
        if (l1_gdn_slot_ == int(u)) {
            cc.flags |= TT_Q38_CC_FLAG_FLUSH_L1;
            bm_l1 = true;
        } else if (b8_conv_live_ & (1u << u)) {
            cc.flags |= TT_Q38_CC_FLAG_FLUSH_L1 | TT_Q38_CC_FLAG_SYNC_B8_CONV;
        }
    }
    cc.kv_start_page = sp.kv_start_page;
    cc.num_copy_pages = sp.num_copy_pages;
    cc.prefix_len = s.pos;
    try {
        rt_.run_cache_copy(cc, sp.page_ids.data(), sp.page_ids.size(), bm_l1);
    } catch (...) {
        pcache_.abort_save(sp.slot);
        throw;
    }
}

inline void UnifiedEngine::release_slot(uint32_t u, bool save_turn_cache) {
    ActiveSlot &s = slots_[u];
    if (!s.active) return;
    const bool state_ok = (s.full_tokens.size() == s.pos) || (s.full_tokens.size() == s.pos + 1u);
    if (save_turn_cache && !s.client_disconnected && s.pos >= 16u && state_ok && s.pos < opts_.max_seq_len) {
        if (rt_.active_image() == q38uni::ActiveImage::prefill) {
            ensure_image((opts_.max_users == 1u && opts_.mtp_k == 0u) ? q38uni::ActiveImage::decode
                                                                      : q38uni::ActiveImage::batch_mtp);
        }
        save_slot_snapshot(u, s.has_handoff_hres);
    }
    if (l1_gdn_slot_ == int(u)) l1_gdn_slot_ = -1;
    b8_conv_live_ &= uint8_t(~(1u << u));
    s.active = false;
    s.mtp_hres_valid = false;
    s.full_tokens.clear();
    s.gen_tokens.clear();
    s.grammar = {};
    s.req = {};
}

} // namespace q38srv

#include "qwen38_engine_ops.h"
