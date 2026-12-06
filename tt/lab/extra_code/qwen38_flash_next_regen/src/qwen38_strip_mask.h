// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Pre-sharded 248,320-bit token bitmask matching the exact 4 x 8 x 485 x 16 LM-head strip layout
// (1,024 B/ch = 8 KB/chip per user). Used for exact device-side presence_penalty / repetition_penalty
// BEFORE top-32 selection (Track 4) and reusable directly for Track 6 constrained decoding!
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

namespace q38 {

class ShardedStripMask {
  public:
    void init(size_t num_chips, uint32_t strips_per_chip, uint32_t max_batch) {
        num_chips_ = num_chips;
        strips_per_chip_ = strips_per_chip;
        max_batch_ = max_batch;
        // Pad per-channel u16 count to multiple of 32 (64 B aligned; 485 -> 512 u16 = 1,024 B/ch = 8 KB/chip!).
        const uint32_t raw_ch_strips = (strips_per_chip + 7u) / 8u;
        per_ch_u16_ = (raw_ch_strips + 31u) & ~31u;
        slot_bytes_ch_ = per_ch_u16_ * 2u;
        words_.assign(size_t(max_batch_) * num_chips_ * 8u * size_t(per_ch_u16_), 0u);
    }

    uint32_t slot_bytes_per_ch() const {
        return slot_bytes_ch_;
    }
    uint32_t total_bytes_per_ch() const {
        return max_batch_ * slot_bytes_ch_;
    }
    uint32_t per_ch_u16() const {
        return per_ch_u16_;
    }
    uint32_t strips_per_chip() const {
        return strips_per_chip_;
    }
    size_t num_chips() const {
        return num_chips_;
    }

    void clear_host_all() {
        std::fill(words_.begin(), words_.end(), 0u);
    }

    void clear_host_slot(uint32_t uslot) {
        if (uslot >= max_batch_) {
            return;
        }
        const size_t stride = num_chips_ * 8u * size_t(per_ch_u16_);
        std::fill(words_.begin() + ptrdiff_t(size_t(uslot) * stride),
                  words_.begin() + ptrdiff_t(size_t(uslot + 1u) * stride), 0u);
    }

    bool get_bit(uint32_t uslot, int32_t tok) const {
        if (uslot >= max_batch_ || tok < 0) {
            return false;
        }
        const uint32_t vocab_chip = strips_per_chip_ * 16u;
        if (vocab_chip == 0u || uint32_t(tok) >= uint32_t(num_chips_) * vocab_chip) {
            return false;
        }
        const uint32_t chip = uint32_t(tok) / vocab_chip;
        const uint32_t loc = uint32_t(tok) - chip * vocab_chip;
        const uint32_t s = loc >> 4;
        const uint32_t lane = loc & 15u;
        return (word(uslot, chip, s & 7u, s >> 3) & uint16_t(1u << lane)) != 0u;
    }

    // Set token bit in host mirror. Returns true iff bit transitioned 0 -> 1, populating the exact
    // 4-byte-aligned DRAM write coordinates (chip, ch, byte_off, u32_val).
    bool set_bit(uint32_t uslot, int32_t tok, uint32_t &out_chip, uint32_t &out_ch, uint32_t &out_byte_off,
                 uint32_t &out_u32) {
        if (uslot >= max_batch_ || tok < 0) {
            return false;
        }
        const uint32_t vocab_chip = strips_per_chip_ * 16u;
        if (vocab_chip == 0u || uint32_t(tok) >= uint32_t(num_chips_) * vocab_chip) {
            return false;
        }
        const uint32_t chip = uint32_t(tok) / vocab_chip;
        const uint32_t loc = uint32_t(tok) - chip * vocab_chip;
        const uint32_t s = loc >> 4;
        const uint32_t lane = loc & 15u;
        const uint32_t ch = s & 7u;
        const uint32_t q = s >> 3;
        uint16_t &w = word(uslot, chip, ch, q);
        const uint16_t bit = uint16_t(1u << lane);
        if ((w & bit) != 0u) {
            return false;
        }
        w |= bit;
        const uint32_t q_even = q & ~1u;
        const uint16_t lo = word(uslot, chip, ch, q_even);
        const uint16_t hi = word(uslot, chip, ch, q_even + 1u);
        out_chip = chip;
        out_ch = ch;
        out_byte_off = uslot * slot_bytes_ch_ + q_even * 2u;
        out_u32 = uint32_t(lo) | (uint32_t(hi) << 16);
        return true;
    }

    template<typename Session>
    void set_and_write(Session &sess, uint32_t dram_base, uint32_t uslot, int32_t tok, uint32_t dirty_ch[4]) {
        if (dram_base == 0u) {
            return;
        }
        uint32_t chip = 0u, ch = 0u, byte_off = 0u, u32 = 0u;
        if (set_bit(uslot, tok, chip, ch, byte_off, u32)) {
            sess.write_dram(chip, ch, dram_base + byte_off, &u32, 4u);
            dirty_ch[chip] |= (1u << ch);
        }
    }

    template<typename Session> void flush_dirty(Session &sess, uint32_t dram_base, uint32_t dirty_ch[4]) const {
        if (dram_base == 0u) {
            return;
        }
        uint32_t dummy = 0u;
        for (size_t c = 0; c < num_chips_; ++c) {
            uint32_t m = dirty_ch[c];
            dirty_ch[c] = 0u;
            while (m != 0u) {
                const uint32_t ch = uint32_t(__builtin_ctz(m));
                m &= m - 1u;
                sess.read_dram(c, ch, dram_base, &dummy, 4u);
            }
        }
    }

    template<typename Session>
    void write_raw_slot_noflush(Session &sess, uint32_t dram_base, uint32_t uslot, const uint16_t *raw_u16) const {
        if (dram_base == 0u || uslot >= max_batch_) {
            return;
        }
        for (size_t c = 0; c < num_chips_; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                const uint16_t *ptr = raw_u16 + (c * 8u + size_t(ch)) * size_t(per_ch_u16_);
                sess.write_dram(c, ch, dram_base + uslot * slot_bytes_ch_, ptr, slot_bytes_ch_);
            }
        }
    }

    template<typename Session> void flush_all_channels(Session &sess, uint32_t dram_base) const {
        if (dram_base == 0u) {
            return;
        }
        uint32_t dummy = 0u;
        for (size_t c = 0; c < num_chips_; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess.read_dram(c, ch, dram_base, &dummy, 4u);
            }
        }
    }

    template<typename Session> void upload_slot(Session &sess, uint32_t dram_base, uint32_t uslot) const {
        if (dram_base == 0u || uslot >= max_batch_) {
            return;
        }
        uint32_t dummy = 0u;
        for (size_t c = 0; c < num_chips_; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                const uint16_t *ptr = &word(uslot, uint32_t(c), ch, 0u);
                sess.write_dram(c, ch, dram_base + uslot * slot_bytes_ch_, ptr, slot_bytes_ch_);
                sess.read_dram(c, ch, dram_base + uslot * slot_bytes_ch_, &dummy, 4u);
            }
        }
    }

    template<typename Session> void clear_and_upload_all(Session &sess, uint32_t dram_base) {
        clear_host_all();
        if (dram_base == 0u) {
            return;
        }
        std::vector<uint8_t> zeros(total_bytes_per_ch(), 0u);
        uint32_t dummy = 0u;
        for (size_t c = 0; c < num_chips_; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess.write_dram(c, ch, dram_base, zeros.data(), zeros.size());
                sess.read_dram(c, ch, dram_base, &dummy, 4u);
            }
        }
    }

  private:
    uint16_t &word(uint32_t uslot, uint32_t chip, uint32_t ch, uint32_t q) {
        return words_[((size_t(uslot) * num_chips_ + size_t(chip)) * 8u + size_t(ch)) * size_t(per_ch_u16_) +
                      size_t(q)];
    }
    const uint16_t &word(uint32_t uslot, uint32_t chip, uint32_t ch, uint32_t q) const {
        return words_[((size_t(uslot) * num_chips_ + size_t(chip)) * 8u + size_t(ch)) * size_t(per_ch_u16_) +
                      size_t(q)];
    }

    size_t num_chips_ = 0u;
    uint32_t strips_per_chip_ = 0u;
    uint32_t max_batch_ = 0u;
    uint32_t per_ch_u16_ = 0u;
    uint32_t slot_bytes_ch_ = 0u;
    std::vector<uint16_t> words_;
};

} // namespace q38
