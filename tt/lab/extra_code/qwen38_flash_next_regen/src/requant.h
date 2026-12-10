// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

constexpr uint32_t ttq_format_bf16_linear = 1;
constexpr uint32_t ttq_format_bf16_tensix = 2;
constexpr uint32_t ttq_format_bfp4_strip = 3;
constexpr uint32_t ttq_format_bfp8_strip = 5;
constexpr uint32_t ttq_format_bfp4_row = 6;
constexpr uint32_t ttq_format_f32_linear = 7;
// BFP8 strips of 16 rows and K % 16 == 0 columns, chunked in <= 2048-col chunks at 17 B/col.
constexpr uint32_t ttq_format_bfp8_qstrip = 8;
constexpr uint32_t ttq_format_i64_linear = 9;

constexpr uint32_t ttq_model_qwen38_flash_next = 43;
constexpr uint32_t ttq_model_qwen38_flash_next_vision = 44;

constexpr size_t ttq_name_bytes = 128;
constexpr size_t ttq_payload_alignment = 64;
constexpr uint64_t ttq_streaming_data_offset = 1024ull * 1024ull; // 1 MiB reserved for header + directory

constexpr size_t requant_bfp4_strip_columns = 2880;
constexpr size_t requant_bfp4_strip_rows = 16;
constexpr size_t requant_bfp4_strip_exponent_bytes = requant_bfp4_strip_columns;
constexpr size_t requant_bfp4_strip_data_bytes = requant_bfp4_strip_columns * requant_bfp4_strip_rows / 2;
constexpr size_t requant_bfp4_strip_bytes = requant_bfp4_strip_exponent_bytes + requant_bfp4_strip_data_bytes;
// BFP8 strips transpose each 16x16 tile: exponents[k_tile * 16 + row], data[k_tile * 256 + row * 16 + column].
constexpr size_t requant_bfp8_strip_columns = 2880;
constexpr size_t requant_bfp8_strip_rows = 16;
constexpr size_t requant_bfp8_strip_exponent_bytes = requant_bfp8_strip_columns;
constexpr size_t requant_bfp8_strip_data_bytes = requant_bfp8_strip_columns * requant_bfp8_strip_rows;
constexpr size_t requant_bfp8_strip_bytes = requant_bfp8_strip_exponent_bytes + requant_bfp8_strip_data_bytes;

struct TtqHeader {
    char magic[8];
    uint32_t version;
    uint32_t model;
    uint32_t tensor_count;
    uint32_t reserved; // tt-strata (Q-L B1b): bits [7:0] = the routed top-k of every MoE layer (0 = 10); the rest stays 0
    uint64_t directory_offset;
    uint64_t data_offset;
    uint32_t layer_count;
    uint32_t expert_count;
    uint32_t dim;
    uint32_t vocab;
};

// tt-strata (Q-L B1b): the routed top-k a model .ttq names (TtqHeader::reserved bits [7:0]; 0, as every older file has, means 10).
inline uint32_t ttq_header_top_k(const TtqHeader &h) {
    const uint32_t k = h.reserved & 0xFFu;
    return (k != 0u) ? k : 10u;
}

struct TtqRecord {
    char name[ttq_name_bytes];
    uint32_t format;
    uint32_t rank;
    uint64_t shape[4];
    uint64_t offset;
    uint64_t size;
};

class TtqFile {
  public:
    explicit TtqFile(const char *path);
    ~TtqFile();

    TtqFile(const TtqFile &) = delete;
    TtqFile &operator=(const TtqFile &) = delete;

    const TtqHeader &header() const {
        return header_;
    }
    const std::vector<TtqRecord> &records() const {
        return records_;
    }
    const TtqRecord *find(std::string_view name) const;
    const TtqRecord &require(std::string_view name) const;
    const std::byte *data(const TtqRecord &record) const {
        return bytes_ + record.offset;
    }
    // Q-L B2: bounded page-cache control so 63.28 GiB MADV_HUGEPAGE host arena loads with ~0 compaction / PSI.
    void drop_cache() const;
    void drop_record_cache(const TtqRecord &record) const;
    void willneed_record(const TtqRecord &record) const;

  private:
    int fd_ = -1;
    size_t size_ = 0;
    const std::byte *bytes_ = nullptr;
    TtqHeader header_{};
    std::vector<TtqRecord> records_;
    std::unordered_map<std::string_view, size_t> index_;
};

uint16_t fp32_to_bf16(float value);
uint8_t pack_bfp4_value(float value, uint8_t exponent);
uint8_t pack_bfp8_value(float value, uint8_t exponent);
void pack_bfp4_section(const float *values, uint8_t *exponent, uint8_t *bfp4_data);
void pack_bfp8_section(const float *values, uint8_t *exponent, uint8_t *bfp8_data);
// 16 BF16 rows of `columns` values, row-major, into k-tiles of the Tensix BF16 matvec layout.
void pack_bf16_tensix_rows(const uint16_t *rows, size_t columns, uint8_t *tiles);
// 16 rows of requant_bfp8_strip_columns values, row-major, into one BFP8 strip.
void pack_bfp8_strip_rows(const float *rows, uint8_t *strip);
// Pack 16 rows in chunks of at most 2048 columns, each with exponents before data; output is columns * 9 bytes.
void pack_bfp4_strip(const float *rows, size_t columns, uint8_t *strip);
// Pack 16 rows as a format 8 strip; columns % 16 == 0, output is columns * 17 bytes.
void pack_bfp8_qstrip(const float *rows, size_t columns, uint8_t *strip);
// Pack one 160-element PLE row as 10 BFP4 sections: 10 exponent bytes + 80 nibble bytes = 90 bytes.
void pack_ple_bfp4_row160(const uint16_t *bf16_row, uint8_t *out90);
void unpack_ple_bfp4_row160(const uint8_t *in90, uint16_t *bf16_row);
// tt-strata (Q-L A1): the PLE table's row format. A row is 90 bytes either way: tt-lab's 10 BFP4 sections, or a Strata pack's IQ4_NL row
// (its `per_layer_token_embd` bytes: 5 ggml blocks of {fp16 d, 16 nibble bytes}, element j = d * kvalues_iq4nl[low nibble of qs[j]],
// element j + 16 = d * kvalues_iq4nl[high nibble]), each value rounded to nearest-even BF16 as tt-lab's fp32_to_bf16 does. The file
// `ple-table.format` beside the table names the format ("iq4_nl" or "bfp4"); without it the table is BFP4, as tt-lab writes it.
enum class PleRowFormat : uint8_t { bfp4, iq4_nl };
PleRowFormat ple_row_format_for(const std::string &table_path);
void unpack_ple_iq4nl_row160(const uint8_t *in90, uint16_t *bf16_row);
inline void unpack_ple_row160(PleRowFormat format, const uint8_t *in90, uint16_t *bf16_row) {
    if (format == PleRowFormat::iq4_nl) {
        unpack_ple_iq4nl_row160(in90, bf16_row);
    } else {
        unpack_ple_bfp4_row160(in90, bf16_row);
    }
}

// tt-strata (Q-L A1): the PLE table in anonymous memory. `load` reads the whole file with pread in 64 MiB blocks into one anonymous
// private mapping (MADV_HUGEPAGE asked), makes it read-only, drops the file's pages from the page cache and closes the file, so lookups
// never touch the file or the page cache: a cold row of a file mapping cost about 1.8 ms a token (queue240's A/B). No file mapping, no
// mlock, no pin. The row format comes from `ple-table.format` beside the table (ple_row_format_for). `load` first refuses (throws) when
// /proc/meminfo's MemAvailable is below the file's size plus `margin_bytes`, so a short host fails before anything is allocated.
class PleTableMemory {
  public:
    PleTableMemory() = default;
    ~PleTableMemory() {
        release();
    }
    PleTableMemory(const PleTableMemory &) = delete;
    PleTableMemory &operator=(const PleTableMemory &) = delete;

    static constexpr size_t default_margin_bytes = size_t(4) << 30;
    void load(const std::string &path, size_t min_bytes, size_t margin_bytes = default_margin_bytes);
    void release();
    // The pread loop's time, from the open of the file to its close (seconds).
    double load_seconds() const {
        return load_seconds_;
    }
    const uint8_t *data() const {
        return data_;
    }
    size_t size() const {
        return size_;
    }
    PleRowFormat format() const {
        return format_;
    }

  private:
    uint8_t *data_ = nullptr;
    size_t size_ = 0;
    size_t mapped_ = 0;
    double load_seconds_ = 0.0;
    PleRowFormat format_ = PleRowFormat::bfp4;
};

// Streaming shard-by-shard HF safetensors -> TTQ + PLE table conversion for Qwen3.8-Flash-Next.
void convert_qwen38_safetensors_shard(const char *shard_path, const char *out_dir);
// tt-strata (Q-L B1b): the header's expert_count is the backbone layers' routed-expert count read from their records (one count for
// all 48 layers, a multiple of 64 in 64..512; 512 when the file holds no expert records), and `top_k` (0 = unset = 10, else 1..10)
// goes to the header's reserved low byte.
void finalize_qwen38_ttq(const char *out_dir, uint32_t top_k = 0u);
