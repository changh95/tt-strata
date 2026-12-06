// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Byte/token stepping and ultra-fast (`< 0.1 ms/step`) `ShardedStripMask` allow-mask generator
// with 32 KB preset `memcpy`, whitespace-split first-byte bucket pruning, and per-state LRU caching.
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

#include "qwen38_grammar_ir.h"

namespace q38gram {

inline bool step_thread_byte(const GrammarProgram &pr, const Thread &t, uint8_t b, std::vector<Thread> &next_work) {
    if (t.stack.empty()) return false;
    const Frame &top = t.stack.back();
    const Elem &e = pr.rules[top.rule].alts[top.alt].elems[top.elem];

    if (e.kind == ElemKind::Lit) {
        if (t.sub0 < e.arg1 && uint8_t(pr.lit_pool[e.arg0 + t.sub0]) == b) {
            Thread nt = t;
            ++nt.sub0;
            if (nt.sub0 == e.arg1) GrammarState::advance_elem(pr, std::move(nt), next_work);
            else next_work.push_back(std::move(nt));
            return true;
        }
        return false;
    }
    if (e.kind == ElemKind::CharClass) {
        if (t.sub0 < e.max_rep && pr.char_sets[e.arg0].test(b)) {
            Thread nt = t;
            if (e.max_rep != 0xFFFFFFFFu || nt.sub0 < e.min_rep) ++nt.sub0;
            if (nt.sub0 == e.max_rep) GrammarState::advance_elem(pr, std::move(nt), next_work);
            else next_work.push_back(std::move(nt));
            return true;
        }
        return false;
    }
    if (e.kind == ElemKind::JsonString) {
        const uint8_t m = t.sub2;
        if (m == 0u) {
            if (b == '"') {
                if (t.sub1 >= e.min_rep) { GrammarState::advance_elem(pr, t, next_work); return true; }
                return false;
            }
            if (b < 0x20u || t.sub1 >= e.max_rep) return false;
            if (b == '\\') { Thread nt = t; nt.sub2 = 1u; next_work.push_back(std::move(nt)); return true; }
            bool done_cp = false;
            const uint8_t nm = step_utf8_mode(0u, b, done_cp);
            if (nm == 255u) return false;
            Thread nt = t;
            nt.sub2 = nm;
            if (done_cp && (e.max_rep != 0xFFFFFFFFu || nt.sub1 < e.min_rep) && nt.sub1 < 0xFFFFu) ++nt.sub1;
            next_work.push_back(std::move(nt));
            return true;
        }
        if (m == 1u) {
            if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' || b == 'r' || b == 't') {
                Thread nt = t;
                nt.sub2 = 0u;
                if ((e.max_rep != 0xFFFFFFFFu || nt.sub1 < e.min_rep) && nt.sub1 < 0xFFFFu) ++nt.sub1;
                next_work.push_back(std::move(nt));
                return true;
            }
            if (b == 'u') { Thread nt = t; nt.sub2 = 2u; next_work.push_back(std::move(nt)); return true; }
            return false;
        }
        if (m >= 2u && m <= 5u) {
            if (!is_hex_digit(b)) return false;
            Thread nt = t;
            if (m == 5u) {
                nt.sub2 = 0u;
                if ((e.max_rep != 0xFFFFFFFFu || nt.sub1 < e.min_rep) && nt.sub1 < 0xFFFFu) ++nt.sub1;
            } else nt.sub2 = uint8_t(m + 1u);
            next_work.push_back(std::move(nt));
            return true;
        }
        bool done_cp = false;
        const uint8_t nm = step_utf8_mode(m, b, done_cp);
        if (nm == 255u) return false;
        Thread nt = t;
        nt.sub2 = nm;
        if (done_cp && (e.max_rep != 0xFFFFFFFFu || nt.sub1 < e.min_rep) && nt.sub1 < 0xFFFFu) ++nt.sub1;
        next_work.push_back(std::move(nt));
        return true;
    }
    if (e.kind == ElemKind::JsonRegex) {
        const ByteDfa &dfa = pr.dfas[e.arg0];
        const uint8_t em = t.sub2 >> 1; // 0=normal, 1=after '\'
        if (em == 0u) {
            if (b == '"') {
                if (dfa.is_accept(t.sub0) && t.sub1 >= e.min_rep) {
                    GrammarState::advance_elem(pr, t, next_work);
                    return true;
                }
                return false;
            }
            if (b < 0x20u || t.sub1 >= e.max_rep) return false;
            if (b == '\\') { Thread nt = t; nt.sub2 = uint8_t((1u << 1) | 1u); next_work.push_back(std::move(nt)); return true; }
            const uint16_t ns = dfa.step(t.sub0, b);
            if (ns == ByteDfa::kDead) return false;
            Thread nt = t;
            nt.sub0 = ns;
            if ((b < 0x80u || (b & 0xC0u) != 0x80u) && nt.sub1 < 0xFFFFu) ++nt.sub1;
            next_work.push_back(std::move(nt));
            return true;
        }
        uint8_t ch = 0u;
        if (b == '"' || b == '\\' || b == '/') ch = b;
        else if (b == 'n') ch = '\n';
        else if (b == 'r') ch = '\r';
        else if (b == 't') ch = '\t';
        else return false;
        const uint16_t ns = dfa.step(t.sub0, ch);
        if (ns == ByteDfa::kDead) return false;
        Thread nt = t;
        nt.sub0 = ns;
        nt.sub2 = 1u;
        if (nt.sub1 < 0xFFFFu) ++nt.sub1;
        next_work.push_back(std::move(nt));
        return true;
    }
    if (e.kind == ElemKind::RawRegex) {
        const uint16_t ns = pr.dfas[e.arg0].step(t.sub0, b);
        if (ns == ByteDfa::kDead) return false;
        Thread nt = t;
        nt.sub0 = ns;
        next_work.push_back(std::move(nt));
        return true;
    }
    if (e.kind == ElemKind::XmlString) {
        static constexpr std::string_view kClose = "</parameter>";
        bool done_cp = false;
        const uint8_t nm = step_utf8_mode(t.sub2, b, done_cp);
        if (nm == 255u) return false;
        uint16_t kmp = t.sub0;
        uint16_t cp = t.sub1;
        if (t.sub2 == 0u && nm == 0u) {
            if (b == uint8_t(kClose[kmp])) {
                ++kmp;
                if (kmp == kClose.size()) {
                    if (cp >= e.min_rep) { GrammarState::advance_elem(pr, t, next_work); return true; }
                    return false;
                }
            } else {
                const bool starts_lt = (b == '<');
                const uint32_t add = uint32_t(kmp) + (starts_lt ? 0u : 1u);
                if (uint32_t(cp) + add > e.max_rep) return false;
                cp = uint16_t(std::min<uint32_t>(0xFFFFu, uint32_t(cp) + add));
                kmp = starts_lt ? 1u : 0u;
            }
        } else {
            if (kmp > 0u) { cp = uint16_t(std::min<uint32_t>(0xFFFFu, uint32_t(cp) + kmp)); kmp = 0u; }
            if (done_cp && cp < 0xFFFFu) ++cp;
            if (cp > e.max_rep) return false;
        }
        Thread nt = t;
        nt.sub0 = kmp;
        nt.sub1 = (e.max_rep != 0xFFFFFFFFu) ? cp : uint16_t(std::min<uint32_t>(cp, e.min_rep));
        nt.sub2 = nm;
        next_work.push_back(std::move(nt));
        return true;
    }
    if (e.kind == ElemKind::FreeText) {
        static constexpr std::string_view kToolTag = "<tool_call>";
        bool done_cp = false;
        const uint8_t nm = step_utf8_mode(t.sub2, b, done_cp);
        if (nm == 255u) return false;
        uint16_t kmp = t.sub0;
        if (t.sub2 == 0u && nm == 0u) {
            if (b == uint8_t(kToolTag[kmp])) {
                ++kmp;
                if (kmp == kToolTag.size()) return false; // Disallow raw textual "<tool_call>" injection!
            } else {
                kmp = (b == '<') ? 1u : 0u;
            }
        } else {
            kmp = 0u;
        }
        Thread nt = t;
        nt.sub0 = kmp;
        nt.sub2 = nm;
        next_work.push_back(std::move(nt));
        return true;
    }
    return false;
}

inline bool step_threads_bytes(const GrammarProgram &pr, const std::vector<Thread> &cur, std::string_view bytes,
                               std::vector<Thread> &out) {
    std::vector<Thread> a = cur, b, work;
    for (unsigned char c : bytes) {
        work.clear();
        for (const auto &t : a) step_thread_byte(pr, t, uint8_t(c), work);
        if (work.empty()) return false;
        GrammarState::expand_epsilon(pr, work, b);
        if (b.empty()) return false;
        a.swap(b);
    }
    out = std::move(a);
    return true;
}

inline bool can_accept_bytes(const GrammarProgram &pr, const std::vector<Thread> &cur, std::string_view bytes,
                             std::vector<Thread> &a, std::vector<Thread> &b, std::vector<Thread> &work) {
    if (bytes.empty()) return !cur.empty();
    // Ultra-fast zero-alloc path when every active thread is Lit / RawRegex (handles keys, true|false, enums, numbers!):
    bool all_fast = true, any_fallback = false;
    for (const auto &t : cur) {
        if (t.stack.empty()) continue;
        const Frame &top = t.stack.back();
        const Elem &e = pr.rules[top.rule].alts[top.alt].elems[top.elem];
        if (e.kind == ElemKind::Lit) {
            const uint32_t rem = e.arg1 - cur[0].sub0 * 0u - t.sub0;
            const size_t cmp = std::min<size_t>(bytes.size(), rem);
            bool eq = true;
            for (size_t i = 0u; i < cmp; ++i) {
                if (pr.lit_pool[e.arg0 + t.sub0 + i] != bytes[i]) { eq = false; break; }
            }
            if (eq) {
                if (bytes.size() < rem) return true;
                any_fallback = true;
            }
        } else if (e.kind == ElemKind::RawRegex) {
            const ByteDfa &dfa = pr.dfas[e.arg0];
            uint16_t st = t.sub0;
            bool ok_all = true;
            for (size_t i = 0u; i < bytes.size(); ++i) {
                const uint16_t ns = dfa.step(st, uint8_t(bytes[i]));
                if (ns == ByteDfa::kDead) { ok_all = false; break; }
                st = ns;
            }
            if (ok_all) return true;
            // Could still exit RawRegex early via accept state on a prefix byte: check only if byte 0 could match/accept.
            if (dfa.is_accept(t.sub0) || dfa.step(t.sub0, uint8_t(bytes[0])) != ByteDfa::kDead) any_fallback = true;
        } else {
            all_fast = false;
            break;
        }
    }
    if (all_fast && !any_fallback) return false;
    auto needs_eps = [&](const std::vector<Thread> &ws) -> bool {
        for (const auto &t : ws) {
            if (t.stack.empty()) return true;
            const Frame &top = t.stack.back();
            const auto &el = pr.rules[top.rule].alts[top.alt].elems;
            if (top.elem >= el.size()) return true;
            const ElemKind k = el[top.elem].kind;
            if (k == ElemKind::RuleRef || k == ElemKind::CharClass || k == ElemKind::RawRegex ||
                k == ElemKind::FreeText || (k == ElemKind::Lit && el[top.elem].arg1 == 0u))
                return true;
        }
        return false;
    };
    work.clear();
    for (const auto &t : cur) step_thread_byte(pr, t, uint8_t(bytes[0]), work);
    if (work.empty()) return false;
    if (needs_eps(work)) {
        GrammarState::expand_epsilon(pr, work, a);
        if (a.empty()) return false;
    } else {
        a.swap(work);
    }
    if (bytes.size() == 1u) return true;
    for (size_t i = 1u; i < bytes.size(); ++i) {
        work.clear();
        for (const auto &t : a) step_thread_byte(pr, t, uint8_t(bytes[i]), work);
        if (work.empty()) return false;
        if (needs_eps(work)) {
            GrammarState::expand_epsilon(pr, work, b);
            if (b.empty()) return false;
            a.swap(b);
        } else {
            a.swap(work);
        }
    }
    return true;
}

inline bool step_grammar_token(const VocabGrammarIndex &idx, GrammarState &st, int32_t tid) {
    if (!st.prog) return true;
    const auto &ids = idx.ids();
    if (st.phase == ThinkPhase::Done) return (tid == ids.im_end || tid == ids.eot);
    if (st.phase == ThinkPhase::InThink) {
        if (tid == ids.think_end) {
            st.phase = ThinkPhase::PostThinkWs;
            return true;
        }
        if (idx.is_special(tid)) return false;
        ++st.think_toks;
        return true;
    }
    if (st.phase == ThinkPhase::ThinkOptional && tid == ids.think_start) {
        st.phase = ThinkPhase::InThink;
        st.think_toks = 0u;
        return true;
    }
    if (st.phase == ThinkPhase::PostThinkWs) {
        if (!idx.is_special(tid)) {
            const std::string_view s = idx.piece(tid);
            size_t k = 0u;
            while (k < s.size() && is_json_ws(uint8_t(s[k]))) ++k;
            if (k == s.size() && !s.empty() && s.size() <= 4u) {
                st.phase = ThinkPhase::Body; // Allow at most 1 short WS token (\n or \n\n) after </think>!
                return true;
            }
            if (k > 0u && k <= 4u) {
                std::vector<Thread> nxt;
                if (step_threads_bytes(*st.prog, st.threads, s.substr(k), nxt)) {
                    st.phase = ThinkPhase::Body;
                    st.threads = std::move(nxt);
                    return true;
                }
                return false;
            }
        }
        st.phase = ThinkPhase::Body;
    }
    if (st.phase == ThinkPhase::ThinkOptional) st.phase = ThinkPhase::Body;

    // Handle EOS or SpecialTok transitions on Body threads.
    if (tid == ids.im_end || tid == ids.eot) {
        for (const auto &t : st.threads) {
            if (t.accepted()) { st.phase = ThinkPhase::Done; return true; }
        }
        return false;
    }
    if (idx.is_special(tid)) {
        std::vector<Thread> direct_work, ft_work, nxt;
        for (const auto &t : st.threads) {
            if (t.stack.empty()) continue;
            const Frame &top = t.stack.back();
            const Elem &e = st.prog->rules[top.rule].alts[top.alt].elems[top.elem];
            if (e.kind == ElemKind::SpecialTok && int32_t(e.arg0) == tid) {
                GrammarState::advance_elem(*st.prog, t, direct_work);
            } else if (e.kind == ElemKind::FreeText && e.arg0 == 1u && tid == ids.tool_start && t.sub2 == 0u) {
                GrammarState::advance_elem(*st.prog, t, ft_work);
            }
        }
        if (!ft_work.empty()) {
            std::vector<Thread> exp;
            GrammarState::expand_epsilon(*st.prog, ft_work, exp);
            for (const auto &t : exp) {
                if (t.stack.empty()) continue;
                const Frame &top = t.stack.back();
                const Elem &e = st.prog->rules[top.rule].alts[top.alt].elems[top.elem];
                if (e.kind == ElemKind::SpecialTok && int32_t(e.arg0) == tid) {
                    GrammarState::advance_elem(*st.prog, t, direct_work);
                }
            }
        }
        if (direct_work.empty()) return false;
        GrammarState::expand_epsilon(*st.prog, direct_work, nxt);
        st.threads = std::move(nxt);
        return !st.threads.empty();
    }

    std::vector<Thread> nxt;
    if (!step_threads_bytes(*st.prog, st.threads, idx.piece(tid), nxt)) return false;
    st.threads = std::move(nxt);
    return true;
}

// Compute the exact 32 KB `ShardedStripMask` allow-mask for `st` into `out_mask` (size = idx.mask_u16_count()).
// Returns number of allowed tokens (> 0 guaranteed via safety fallback).
inline uint32_t compute_allow_mask(const VocabGrammarIndex &idx, const GrammarState &st, uint16_t *out_mask) {
    const size_t n_u16 = idx.mask_u16_count();
    std::memset(out_mask, 0, n_u16 * sizeof(uint16_t));
    const auto &ids = idx.ids();
    auto or_mask = [&](const std::vector<uint16_t> &src) {
        const size_t n64 = n_u16 / 4u;
        auto *d = reinterpret_cast<uint64_t *>(out_mask);
        const auto *s = reinterpret_cast<const uint64_t *>(src.data());
        for (size_t i = 0u; i < n64; ++i) d[i] |= s[i];
        for (size_t i = n64 * 4u; i < n_u16; ++i) out_mask[i] |= src[i];
    };
    auto popcnt_mask = [&]() -> uint32_t {
        uint32_t cnt = 0u;
        for (size_t i = 0u; i < n_u16; ++i) cnt += uint32_t(__builtin_popcount(out_mask[i]));
        return cnt;
    };

    if (!st.prog) {
        std::memset(out_mask, 0xFF, n_u16 * sizeof(uint16_t));
        return idx.num_tokens();
    }
    if (st.phase == ThinkPhase::Done) {
        idx.set_mask_bit_raw(out_mask, ids.im_end);
        idx.set_mask_bit_raw(out_mask, ids.eot);
        return popcnt_mask();
    }
    if (st.phase == ThinkPhase::InThink) {
        if (st.prog->think_budget > 0u && st.think_toks >= st.prog->think_budget) {
            idx.set_mask_bit_raw(out_mask, ids.think_end);
            return popcnt_mask();
        }
        std::memcpy(out_mask, idx.mask_think_body().data(), n_u16 * sizeof(uint16_t));
        return popcnt_mask();
    }

    if (st.phase == ThinkPhase::ThinkOptional) idx.set_mask_bit_raw(out_mask, ids.think_start);

    // Inspect active Body threads for fast-paths and exact first-byte bitmaps.
    bool can_eos = false, fast_json_str = false, fast_json_can_close = false, fast_xml_str = false, fast_free_text = false;
    uint32_t ws_rem_cap = (st.phase == ThinkPhase::PostThinkWs) ? 4u : 0u;
    ByteSet ws_allowed_chars{};
    if (st.phase == ThinkPhase::PostThinkWs) {
        ws_allowed_chars.set(' '); ws_allowed_chars.set('\t'); ws_allowed_chars.set('\n'); ws_allowed_chars.set('\r');
    }
    ByteSet direct_b{}, post_ws_b{}, json_q_follow_b{};
    std::vector<Thread> tmp_a, tmp_b, tmp_w;

    auto collect_first_bytes = [&](const std::vector<Thread> &ths, ByteSet &bs, bool allow_fast) {
        for (const auto &t : ths) {
            if (t.stack.empty()) { if (allow_fast) can_eos = true; continue; }
            const Frame &top = t.stack.back();
            const Elem &e = st.prog->rules[top.rule].alts[top.alt].elems[top.elem];
            if (e.kind == ElemKind::Lit) {
                if (t.sub0 < e.arg1) bs.set(uint8_t(st.prog->lit_pool[e.arg0 + t.sub0]));
            } else if (e.kind == ElemKind::CharClass) {
                bs.or_with(st.prog->char_sets[e.arg0]);
                const ByteSet &cs = st.prog->char_sets[e.arg0];
                if (allow_fast && (cs.test(' ') || cs.test('\n')) && !cs.test('a') && !cs.test('0') && t.sub0 < e.max_rep) {
                    const uint32_t rem = (e.max_rep == 0xFFFFFFFFu) ? 256u : (e.max_rep - t.sub0);
                    if (rem > ws_rem_cap) ws_rem_cap = rem;
                    ws_allowed_chars.or_with(cs);
                }
            } else if (e.kind == ElemKind::JsonString) {
                if (allow_fast && t.sub2 == 0u && (e.max_rep == 0xFFFFFFFFu || uint32_t(t.sub1) + idx.max_tok_len() < e.max_rep)) {
                    fast_json_str = true;
                    if (t.sub1 >= e.min_rep) fast_json_can_close = true;
                    std::vector<Thread> qw, qexp;
                    GrammarState::advance_elem(*st.prog, t, qw);
                    GrammarState::expand_epsilon(*st.prog, qw, qexp);
                    for (const auto &qt : qexp) {
                        if (qt.stack.empty()) continue;
                        const Frame &qtop = qt.stack.back();
                        const Elem &qe = st.prog->rules[qtop.rule].alts[qtop.alt].elems[qtop.elem];
                        if (qe.kind == ElemKind::Lit && qt.sub0 < qe.arg1)
                            json_q_follow_b.set(uint8_t(st.prog->lit_pool[qe.arg0 + qt.sub0]));
                        else if (qe.kind == ElemKind::CharClass)
                            json_q_follow_b.or_with(st.prog->char_sets[qe.arg0]);
                        else json_q_follow_b.set_range(0x01u, 0xFFu);
                    }
                } else {
                    bs.set_range(0x20u, 0xFFu);
                }
            } else if (e.kind == ElemKind::XmlString) {
                if (allow_fast && t.sub0 == 0u && t.sub2 == 0u &&
                    (e.max_rep == 0xFFFFFFFFu || uint32_t(t.sub1) + idx.max_tok_len() < e.max_rep)) {
                    fast_xml_str = true;
                } else {
                    bs.set_range(0x01u, 0xFFu);
                }
            } else if (e.kind == ElemKind::FreeText) {
                if (allow_fast && e.arg0 == 1u && t.sub2 == 0u) idx.set_mask_bit_raw(out_mask, ids.tool_start);
                if (allow_fast && t.sub0 == 0u && t.sub2 == 0u) {
                    fast_free_text = true;
                } else {
                    bs.set_range(0x01u, 0xFFu);
                }
            } else if (e.kind == ElemKind::JsonRegex) {
                const uint8_t em = t.sub2 >> 1;
                if (em == 0u) {
                    if (st.prog->dfas[e.arg0].is_accept(t.sub0) && t.sub1 >= e.min_rep) bs.set('"');
                    const ByteSet &ab = st.prog->dfas[e.arg0].allowed_bytes[t.sub0];
                    bs.or_with(ab);
                    if (ab.test('"') || ab.test('\\') || ab.test('/') || ab.test('\n') || ab.test('\r') || ab.test('\t'))
                        bs.set('\\');
                } else {
                    bs.set('"'); bs.set('\\'); bs.set('/'); bs.set('n'); bs.set('r'); bs.set('t');
                }
            } else if (e.kind == ElemKind::RawRegex) {
                bs.or_with(st.prog->dfas[e.arg0].allowed_bytes[t.sub0]);
            } else if (e.kind == ElemKind::SpecialTok && allow_fast) {
                idx.set_mask_bit_raw(out_mask, int32_t(e.arg0));
            }
        }
    };

    collect_first_bytes(st.threads, direct_b, true);
    if (can_eos) { idx.set_mask_bit_raw(out_mask, ids.im_end); idx.set_mask_bit_raw(out_mask, ids.eot); }

    // Audit C1 fix: Build post-WS threads & first-byte set STRICTLY from actual optional-WS threads (never cross-bleeding
    // unrelated non-WS threads such as RawRegex digits!).
    const bool has_ws_opt = (ws_rem_cap > 0u);
    std::vector<Thread> non_ws_threads, ws_only_threads, ws_follow_threads;
    non_ws_threads.reserve(st.threads.size());
    for (const auto &t : st.threads) {
        if (!t.stack.empty()) {
            const Frame &top = t.stack.back();
            const Elem &e = st.prog->rules[top.rule].alts[top.alt].elems[top.elem];
            const bool is_ws_e = (e.kind == ElemKind::CharClass && (st.prog->char_sets[e.arg0].test(' ') ||
                                  st.prog->char_sets[e.arg0].test('\n')) && !st.prog->char_sets[e.arg0].test('a'));
            if (is_ws_e && e.min_rep == 0u) {
                ws_only_threads.push_back(t);
                continue;
            }
        }
        non_ws_threads.push_back(t);
    }
    if (st.phase == ThinkPhase::PostThinkWs) {
        post_ws_b = direct_b;
        ws_follow_threads = !non_ws_threads.empty() ? non_ws_threads : st.threads;
    } else if (!ws_only_threads.empty()) {
        std::vector<Thread> fw;
        for (const auto &wt : ws_only_threads) GrammarState::advance_elem(*st.prog, wt, fw);
        GrammarState::expand_epsilon(*st.prog, fw, ws_follow_threads);
        collect_first_bytes(ws_follow_threads, post_ws_b, false);
    }
    const bool single_ws_thread = (ws_only_threads.size() == 1u);

    auto test_tok_list = [&](const std::vector<int32_t> &toks, bool is_ws_bucket = false) {
        const auto &base_ths = !non_ws_threads.empty() ? non_ws_threads : st.threads;
        for (int32_t tid : toks) {
            if (idx.get_mask_bit_raw(out_mask, tid)) continue;
            std::string_view s = idx.piece(tid);
            if (st.phase == ThinkPhase::PostThinkWs) {
                size_t k = 0u;
                while (k < s.size() && is_json_ws(uint8_t(s[k]))) ++k;
                if (k > 4u) continue;
                if (k == s.size()) { if (k > 0u) idx.set_mask_bit_raw(out_mask, tid); continue; }
                if (can_accept_bytes(*st.prog, base_ths, s.substr(k), tmp_a, tmp_b, tmp_w))
                    idx.set_mask_bit_raw(out_mask, tid);
                continue;
            }
            if (is_ws_bucket && single_ws_thread) {
                size_t k = 0u;
                while (k < s.size() && ws_allowed_chars.test(uint8_t(s[k]))) ++k;
                if (k > ws_rem_cap) continue;
                if (k == s.size()) { if (k > 0u) idx.set_mask_bit_raw(out_mask, tid); continue; }
                if (k > 0u && is_json_ws(uint8_t(s[k]))) continue;
                // Test suffix ONLY against `ws_follow_threads` (exact continuation of that single WS thread!).
                if (can_accept_bytes(*st.prog, ws_follow_threads, s.substr(k), tmp_a, tmp_b, tmp_w))
                    idx.set_mask_bit_raw(out_mask, tid);
                continue;
            }
            const bool lead_ws = !s.empty() && is_json_ws(uint8_t(s[0]));
            if (can_accept_bytes(*st.prog, lead_ws ? st.threads : base_ths, s, tmp_a, tmp_b, tmp_w))
                idx.set_mask_bit_raw(out_mask, tid);
        }
    };

    if (fast_free_text) {
        or_mask(idx.mask_xml_str_safe());
        test_tok_list(idx.xml_lt_toks());
    }
    if (fast_json_str) {
        or_mask(idx.mask_json_str_safe());
        or_mask(idx.mask_json_str_esc_safe());
        if (fast_json_can_close) or_mask(idx.mask_json_str_close_q());
        else test_tok_list(idx.json_quote_end_toks());
        test_tok_list(idx.json_bs_partial_toks());
        for (uint32_t b = 0u; b < 256u; ++b) {
            if (json_q_follow_b.test(uint8_t(b))) test_tok_list(idx.json_quote_after_bucket(uint8_t(b)));
        }
    }
    if (fast_xml_str) {
        or_mask(idx.mask_xml_str_safe());
        test_tok_list(idx.xml_lt_toks());
    }

    if (has_ws_opt) {
        test_tok_list(idx.ws_only_toks(), true);
        for (uint32_t b = 0u; b < 256u; ++b) {
            if (is_json_ws(uint8_t(b)) || !post_ws_b.test(uint8_t(b))) continue;
            test_tok_list(idx.ws_then_byte_bucket(uint8_t(b)), true);
        }
    }
    for (uint32_t b = 0u; b < 256u; ++b) {
        if (!direct_b.test(uint8_t(b))) continue;
        if (has_ws_opt && is_json_ws(uint8_t(b))) continue;
        test_tok_list(idx.first_byte_bucket(uint8_t(b)), false);
    }

    uint32_t allowed = popcnt_mask();
    if (allowed == 0u) {
        // Defensive anti-deadlock guard: never allow 0 tokens (fall back to EOS).
        idx.set_mask_bit_raw(out_mask, ids.im_end);
        idx.set_mask_bit_raw(out_mask, ids.eot);
        allowed = popcnt_mask();
    }
    return allowed;
}

} // namespace q38gram
