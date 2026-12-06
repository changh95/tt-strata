// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Pre-indexed BPE vocabulary classifier & 32 KB `ShardedStripMask` preset bitsets for
// zero-overhead (`< 0.1 ms/step`) Track 6 grammar-constrained decoding on QuietBox 2.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "qwen38_hf_tok.h"

namespace q38gram {

struct GrammarTokenIds {
    int32_t eot = q38tok::kTokEot;
    int32_t im_end = q38tok::kTokImEnd;
    int32_t think_start = q38tok::kTokThinkStart;
    int32_t think_end = q38tok::kTokThinkEnd;
    int32_t tool_start = q38tok::kTokToolStart;
    int32_t tool_end = q38tok::kTokToolEnd;
};

// Classify a raw BPE piece's UTF-8 properties so split multi-byte BPE tokens stay exact.
struct Utf8PieceInfo {
    bool illegal = false;     // Cannot appear in any valid UTF-8 sequence
    bool starts_cont = false; // Begins with 0x80..0xBF continuation byte
    bool ends_partial = false;// Ends mid-codepoint
};

inline Utf8PieceInfo inspect_utf8_piece(std::string_view s) {
    Utf8PieceInfo info{};
    size_t i = 0u;
    const size_t n = s.size();
    // Skip up to 3 leading continuation bytes (valid only when continuing a prior split codepoint).
    size_t lead_cont = 0u;
    while (i < n && (uint8_t(s[i]) & 0xC0u) == 0x80u) {
        ++lead_cont;
        ++i;
    }
    if (lead_cont > 3u) {
        info.illegal = true;
        return info;
    }
    info.starts_cont = (lead_cont > 0u);
    while (i < n) {
        const uint8_t b0 = uint8_t(s[i]);
        if (b0 < 0x80u) {
            ++i;
            continue;
        }
        size_t need = 0u;
        if (b0 >= 0xC2u && b0 <= 0xDFu) need = 2u;
        else if (b0 >= 0xE0u && b0 <= 0xEFu) need = 3u;
        else if (b0 >= 0xF0u && b0 <= 0xF4u) need = 4u;
        else {
            info.illegal = true;
            return info;
        }
        const size_t avail = std::min(need, n - i);
        for (size_t k = 1u; k < avail; ++k) {
            if ((uint8_t(s[i + k]) & 0xC0u) != 0x80u) {
                info.illegal = true;
                return info;
            }
        }
        if (avail >= 2u) {
            const uint8_t b1 = uint8_t(s[i + 1u]);
            if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u) ||
                (b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u)) {
                info.illegal = true;
                return info;
            }
        }
        if (avail < need) {
            info.ends_partial = true;
            return info;
        }
        i += need;
    }
    return info;
}

inline bool is_json_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

inline bool is_hex_digit(uint8_t c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

// Returns true iff `s` contains valid complete JSON escape sequences and NO unescaped '"' or control < 0x20.
inline bool is_json_esc_only_safe(std::string_view s) {
    bool has_esc = false;
    for (size_t i = 0u; i < s.size();) {
        const uint8_t c = uint8_t(s[i]);
        if (c < 0x20u || c == '"') return false;
        if (c == '\\') {
            has_esc = true;
            if (i + 1u >= s.size()) return false;
            const uint8_t e = uint8_t(s[i + 1u]);
            if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') {
                i += 2u;
            } else if (e == 'u') {
                if (i + 5u >= s.size()) return false;
                for (size_t k = 0u; k < 4u; ++k) {
                    if (!is_hex_digit(uint8_t(s[i + 2u + k]))) return false;
                }
                i += 6u;
            } else {
                return false;
            }
        } else {
            ++i;
        }
    }
    return has_esc;
}

class VocabGrammarIndex {
  public:
    void build(const std::vector<std::string> &pieces, const std::vector<int32_t> &special_ids,
               const GrammarTokenIds &ids, size_t num_chips, uint32_t strips_per_chip) {
        ids_ = ids;
        num_chips_ = num_chips;
        strips_per_chip_ = strips_per_chip;
        const uint32_t raw_ch_strips = (strips_per_chip + 7u) / 8u;
        per_ch_u16_ = (raw_ch_strips + 31u) & ~31u;
        mask_u16_count_ = num_chips_ * 8u * size_t(per_ch_u16_);
        vocab_cap_ = uint32_t(num_chips_) * strips_per_chip_ * 16u;

        const size_t n_tok = std::min(pieces.size(), size_t(vocab_cap_));
        is_special_.assign(n_tok, 0u);
        for (int32_t sid : special_ids) {
            if (sid >= 0 && size_t(sid) < n_tok) is_special_[size_t(sid)] = 1u;
        }
        auto mark_sp = [&](int32_t tid) {
            if (tid >= 0 && size_t(tid) < n_tok) is_special_[size_t(tid)] = 1u;
        };
        mark_sp(ids_.eot);
        mark_sp(ids_.im_end);
        mark_sp(ids_.think_start);
        mark_sp(ids_.think_end);
        mark_sp(ids_.tool_start);
        mark_sp(ids_.tool_end);

        bytes_.clear();
        tok_off_.assign(n_tok + 1u, 0u);
        tok_word_.assign(n_tok, 0u);
        tok_bit_.assign(n_tok, 0u);
        tok_max_len_ = 0u;

        mask_all_text_.assign(mask_u16_count_, 0u);
        mask_think_body_.assign(mask_u16_count_, 0u);
        mask_json_str_safe_.assign(mask_u16_count_, 0u);
        mask_json_str_esc_safe_.assign(mask_u16_count_, 0u);
        mask_json_str_close_q_.assign(mask_u16_count_, 0u);
        mask_xml_str_safe_.assign(mask_u16_count_, 0u);
        mask_ws_only_.assign(mask_u16_count_, 0u);

        for (auto &v : first_byte_buckets_) v.clear();
        for (auto &v : ws_then_byte_buckets_) v.clear();
        for (auto &v : json_quote_after_buckets_) v.clear();
        ws_only_toks_.clear();
        json_quote_end_toks_.clear();
        json_bs_partial_toks_.clear();
        xml_lt_toks_.clear();
        utf8_cont_toks_.clear();

        const uint32_t vocab_chip = strips_per_chip_ * 16u;
        for (size_t id = 0u; id < n_tok; ++id) {
            const uint32_t chip = uint32_t(id) / vocab_chip;
            const uint32_t loc = uint32_t(id) - chip * vocab_chip;
            const uint32_t s = loc >> 4;
            const uint32_t lane = loc & 15u;
            const uint32_t widx = (chip * 8u + (s & 7u)) * per_ch_u16_ + (s >> 3);
            tok_word_[id] = widx;
            tok_bit_[id] = uint16_t(1u << lane);

            const std::string &p = pieces[id];
            tok_off_[id] = uint32_t(bytes_.size());
            bytes_.insert(bytes_.end(), p.begin(), p.end());
            if (!is_special_[id] && !p.empty()) {
                tok_max_len_ = std::max<uint32_t>(tok_max_len_, uint32_t(p.size()));
                mask_all_text_[widx] |= tok_bit_[id];
                mask_think_body_[widx] |= tok_bit_[id];

                const uint8_t b0 = uint8_t(p[0]);
                first_byte_buckets_[b0].push_back(int32_t(id));

                if (is_json_ws(b0)) {
                    size_t k = 1u;
                    while (k < p.size() && is_json_ws(uint8_t(p[k]))) ++k;
                    if (k == p.size()) {
                        ws_only_toks_.push_back(int32_t(id));
                        mask_ws_only_[widx] |= tok_bit_[id];
                    } else {
                        ws_then_byte_buckets_[uint8_t(p[k])].push_back(int32_t(id));
                    }
                }

                const Utf8PieceInfo uinfo = inspect_utf8_piece(p);
                if (!uinfo.illegal) {
                    if (uinfo.starts_cont) {
                        utf8_cont_toks_.push_back(int32_t(id));
                    } else {
                        // Compute '<' independently BEFORE JSON-escape scan (Audit H3: early break must never miss '<'!).
                        const bool has_lt = (p.find('<') != std::string::npos);
                        bool has_ctrl = false, has_bs = false;
                        size_t close_q_pos = std::string::npos;
                        bool bs_partial = false, invalid_in_str = false;
                        for (size_t k = 0u; k < p.size();) {
                            const uint8_t c = uint8_t(p[k]);
                            if (close_q_pos == std::string::npos) {
                                if (c < 0x20u) { has_ctrl = true; invalid_in_str = true; ++k; }
                                else if (c == '"') { close_q_pos = k; ++k; }
                                else if (c == '\\') {
                                    has_bs = true;
                                    if (k + 1u >= p.size()) { bs_partial = true; break; }
                                    const uint8_t e = uint8_t(p[k + 1u]);
                                    if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') {
                                        k += 2u;
                                    } else if (e == 'u') {
                                        size_t rem = p.size() - (k + 2u);
                                        size_t chk = std::min<size_t>(4u, rem);
                                        bool hex_ok = true;
                                        for (size_t h = 0u; h < chk; ++h) if (!is_hex_digit(uint8_t(p[k + 2u + h]))) hex_ok = false;
                                        if (!hex_ok) { invalid_in_str = true; break; }
                                        if (rem < 4u) { bs_partial = true; break; }
                                        k += 6u;
                                    } else { invalid_in_str = true; break; }
                                } else { ++k; }
                            } else { ++k; }
                        }
                        if (!invalid_in_str) {
                            if (close_q_pos != std::string::npos) {
                                if (close_q_pos + 1u == p.size()) {
                                    mask_json_str_close_q_[widx] |= tok_bit_[id];
                                    json_quote_end_toks_.push_back(int32_t(id));
                                } else {
                                    json_quote_after_buckets_[uint8_t(p[close_q_pos + 1u])].push_back(int32_t(id));
                                }
                            } else if (bs_partial) {
                                json_bs_partial_toks_.push_back(int32_t(id));
                            } else if (!has_bs && !has_ctrl) {
                                mask_json_str_safe_[widx] |= tok_bit_[id];
                            } else if (!has_ctrl) {
                                mask_json_str_esc_safe_[widx] |= tok_bit_[id];
                            }
                        }
                        if (!has_lt) {
                            mask_xml_str_safe_[widx] |= tok_bit_[id];
                        } else {
                            xml_lt_toks_.push_back(int32_t(id));
                        }
                    }
                }
            }
        }
        tok_off_[n_tok] = uint32_t(bytes_.size());
        set_mask_bit(mask_think_body_, ids_.think_end);
        ready_ = true;
    }

    void build_from_hf(const q38tok::HfBpeTokenizer &tok, size_t num_chips, uint32_t strips_per_chip) {
        const size_t n = tok.vocab_size();
        std::vector<std::string> pieces(n);
        for (size_t i = 0u; i < n; ++i) pieces[i] = tok.token_piece(int32_t(i));
        std::vector<int32_t> sp_ids;
        for (const auto &kv : tok.special_tokens()) sp_ids.push_back(kv.second);
        build(pieces, sp_ids, GrammarTokenIds{}, num_chips, strips_per_chip);
    }

    bool ready() const { return ready_; }
    size_t mask_u16_count() const { return mask_u16_count_; }
    size_t num_chips() const { return num_chips_; }
    uint32_t strips_per_chip() const { return strips_per_chip_; }
    uint32_t per_ch_u16() const { return per_ch_u16_; }
    uint32_t num_tokens() const { return uint32_t(tok_word_.size()); }
    uint32_t max_tok_len() const { return tok_max_len_; }
    const GrammarTokenIds &ids() const { return ids_; }

    std::string_view piece(int32_t tid) const {
        if (tid < 0 || size_t(tid) >= tok_word_.size()) return {};
        const uint32_t a = tok_off_[size_t(tid)], b = tok_off_[size_t(tid) + 1u];
        return std::string_view(reinterpret_cast<const char *>(bytes_.data() + a), b - a);
    }
    bool is_special(int32_t tid) const {
        return tid < 0 || size_t(tid) >= is_special_.size() || is_special_[size_t(tid)] != 0u;
    }
    void set_mask_bit(std::vector<uint16_t> &m, int32_t tid) const {
        if (tid >= 0 && size_t(tid) < tok_word_.size()) m[tok_word_[size_t(tid)]] |= tok_bit_[size_t(tid)];
    }
    void set_mask_bit_raw(uint16_t *m, int32_t tid) const {
        if (tid >= 0 && size_t(tid) < tok_word_.size()) m[tok_word_[size_t(tid)]] |= tok_bit_[size_t(tid)];
    }
    void clear_mask_bit_raw(uint16_t *m, int32_t tid) const {
        if (tid >= 0 && size_t(tid) < tok_word_.size()) m[tok_word_[size_t(tid)]] &= uint16_t(~tok_bit_[size_t(tid)]);
    }
    bool get_mask_bit_raw(const uint16_t *m, int32_t tid) const {
        if (tid < 0 || size_t(tid) >= tok_word_.size()) return false;
        return (m[tok_word_[size_t(tid)]] & tok_bit_[size_t(tid)]) != 0u;
    }

    const std::vector<uint16_t> &mask_all_text() const { return mask_all_text_; }
    const std::vector<uint16_t> &mask_think_body() const { return mask_think_body_; }
    const std::vector<uint16_t> &mask_json_str_safe() const { return mask_json_str_safe_; }
    const std::vector<uint16_t> &mask_json_str_esc_safe() const { return mask_json_str_esc_safe_; }
    const std::vector<uint16_t> &mask_json_str_close_q() const { return mask_json_str_close_q_; }
    const std::vector<uint16_t> &mask_xml_str_safe() const { return mask_xml_str_safe_; }
    const std::vector<uint16_t> &mask_ws_only() const { return mask_ws_only_; }
    const std::vector<int32_t> &first_byte_bucket(uint8_t b) const { return first_byte_buckets_[b]; }
    const std::vector<int32_t> &ws_then_byte_bucket(uint8_t b) const { return ws_then_byte_buckets_[b]; }
    const std::vector<int32_t> &json_quote_after_bucket(uint8_t b) const { return json_quote_after_buckets_[b]; }
    const std::vector<int32_t> &ws_only_toks() const { return ws_only_toks_; }
    const std::vector<int32_t> &json_quote_end_toks() const { return json_quote_end_toks_; }
    const std::vector<int32_t> &json_bs_partial_toks() const { return json_bs_partial_toks_; }
    const std::vector<int32_t> &xml_lt_toks() const { return xml_lt_toks_; }
    const std::vector<int32_t> &utf8_cont_toks() const { return utf8_cont_toks_; }

  private:
    bool ready_ = false;
    GrammarTokenIds ids_{};
    size_t num_chips_ = 0u;
    uint32_t strips_per_chip_ = 0u;
    uint32_t per_ch_u16_ = 0u;
    size_t mask_u16_count_ = 0u;
    uint32_t vocab_cap_ = 0u;
    uint32_t tok_max_len_ = 0u;

    std::vector<uint8_t> bytes_;
    std::vector<uint32_t> tok_off_;
    std::vector<uint32_t> tok_word_;
    std::vector<uint16_t> tok_bit_;
    std::vector<uint8_t> is_special_;

    std::vector<uint16_t> mask_all_text_;
    std::vector<uint16_t> mask_think_body_;
    std::vector<uint16_t> mask_json_str_safe_;
    std::vector<uint16_t> mask_json_str_esc_safe_;
    std::vector<uint16_t> mask_json_str_close_q_;
    std::vector<uint16_t> mask_xml_str_safe_;
    std::vector<uint16_t> mask_ws_only_;

    std::array<std::vector<int32_t>, 256> first_byte_buckets_;
    std::array<std::vector<int32_t>, 256> ws_then_byte_buckets_;
    std::array<std::vector<int32_t>, 256> json_quote_after_buckets_;
    std::vector<int32_t> ws_only_toks_;
    std::vector<int32_t> json_quote_end_toks_;
    std::vector<int32_t> json_bs_partial_toks_;
    std::vector<int32_t> xml_lt_toks_;
    std::vector<int32_t> utf8_cont_toks_;
};

} // namespace q38gram
