// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "requant.h"

#include "json.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr size_t tile_dim = 16;
constexpr size_t bf16_tile_bytes = 512;
constexpr size_t bfp_section = 16;
constexpr char ttq_magic[8] = {'T', 'T', 'L', 'B', 'Q', 'N', 'T', '1'};

inline float bf16_bits_to_fp32(uint16_t b) {
    return std::bit_cast<float>(uint32_t(b) << 16);
}

uint8_t pack_bfp_value(float value, uint8_t exponent, uint32_t magnitude_bits) {
    const uint32_t sign = std::signbit(value) ? 1u : 0u;
    const uint32_t max_magnitude = (1u << magnitude_bits) - 1u;
    const float scale = std::ldexp(1.0f, int(exponent) - 127 - int(magnitude_bits - 1));
    uint32_t magnitude = uint32_t(std::floor(std::fabs(value) / scale + 0.5f));

    if (!magnitude) {
        return 0;
    }
    magnitude = std::min(magnitude, max_magnitude);
    return uint8_t(magnitude | (sign << magnitude_bits));
}

double bfp_section_error(const float *values, uint8_t exponent, uint32_t magnitude_bits) {
    double error = 0.0;
    const uint32_t max_magnitude = (1u << magnitude_bits) - 1u;
    const float scale = std::ldexp(1.0f, int(exponent) - 127 - int(magnitude_bits - 1));

    for (size_t i = 0; i < bfp_section; ++i) {
        uint32_t magnitude = uint32_t(std::floor(std::fabs(values[i]) / scale + 0.5f));
        magnitude = std::min(magnitude, max_magnitude);
        const float unpacked = std::signbit(values[i]) ? -scale * float(magnitude) : scale * float(magnitude);
        const double delta = double(unpacked) - double(values[i]);
        // Fused on purpose: GCC contracted this to vfmadd231sd under -march=x86-64-v3 before the host was built with
        // -ffp-contract=off (tt-strata Q-L U1-2), and the exponent choice must stay what made the existing .ttq files.
        error = std::fma(delta, delta, error);
    }
    return error;
}

uint8_t choose_bfp_exponent(const float *values, uint32_t magnitude_bits) {
    uint8_t max_exp = 0;
    for (size_t i = 0; i < bfp_section; ++i) {
        const float value = values[i];
        if (value == 0.0f) {
            continue;
        }
        const uint32_t raw = std::bit_cast<uint32_t>(std::fabs(value));
        max_exp = std::max(max_exp, uint8_t((raw >> 23) & 255));
    }
    if (max_exp <= 1) {
        return max_exp;
    }

    const double max_error = bfp_section_error(values, max_exp, magnitude_bits);
    const double smaller_error = bfp_section_error(values, uint8_t(max_exp - 1), magnitude_bits);
    if (smaller_error < max_error) {
        return uint8_t(max_exp - 1);
    }
    return max_exp;
}

void write_all_at(int fd, uint64_t offset, const void *buf, size_t bytes) {
    const auto *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = pwrite(fd, p + done, bytes - done, off_t(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error("pwrite failed: " + std::string(std::strerror(errno)));
        }
        if (n == 0) {
            throw std::runtime_error("pwrite returned 0");
        }
        done += size_t(n);
    }
}

uint64_t open_streaming_ttq_fd(const std::string &path, int &fd_out) {
    fd_out = open(path.c_str(), O_RDWR | O_CREAT, 0644);
    if (fd_out < 0) {
        throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
    }
    struct stat st{};
    if (fstat(fd_out, &st) != 0) {
        close(fd_out);
        fd_out = -1;
        throw std::runtime_error("fstat failed on " + path);
    }
    uint64_t pos = uint64_t(st.st_size);
    if (pos < ttq_streaming_data_offset) {
        if (ftruncate(fd_out, off_t(ttq_streaming_data_offset)) != 0) {
            close(fd_out);
            fd_out = -1;
            throw std::runtime_error("ftruncate failed on " + path);
        }
        pos = ttq_streaming_data_offset;
    }
    pos = (pos + ttq_payload_alignment - 1u) & ~uint64_t(ttq_payload_alignment - 1u);
    return pos;
}

void append_ttq_dir_record(const std::string &dir_path, const TtqRecord &rec) {
    int fd = open(dir_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) {
        throw std::runtime_error("cannot open " + dir_path + ": " + std::strerror(errno));
    }
    const auto *p = (const uint8_t *)&rec;
    size_t done = 0;
    while (done < sizeof(rec)) {
        const ssize_t n = write(fd, p + done, sizeof(rec) - done);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fd);
            throw std::runtime_error("write failed on " + dir_path);
        }
        done += size_t(n);
    }
    close(fd);
}

bool is_qwen38_bfp4_expert(std::string_view name) {
    return name.ends_with(".mlp.experts.gate_up_proj") || name.ends_with(".mlp.experts.down_proj");
}

bool is_qwen38_bfp8_dense_2d(std::string_view name, const std::vector<uint64_t> &shape) {
    if (name == "model.visual.patch_embed.proj.weight") {
        return true; // [1152, 3, 2, 16, 16] -> flattened [1152, 1536]
    }
    if (shape.size() != 2) {
        return false;
    }
    if (name == "model.language_model.embed_tokens.weight" || name == "model.visual.pos_embed.weight") {
        return false; // keep embeddings BF16
    }
    if (name.ends_with(".mlp.gate.weight") || name.ends_with(".mlp.shared_expert_gate.weight") ||
        name.ends_with(".block_inject_weight.weight")) {
        return false; // keep router, shared_expert_gate, block_inject_weight BF16
    }
    return (shape[0] % 16 == 0) && (shape[1] % 16 == 0);
}

// tt-strata (Q-L B1b): the routed-expert count of a Qwen3.8 model .ttq from its records: every backbone layer's router rows and
// expert tensors' outer dimension must agree on one E (a multiple of 64 in 64..512); the MTP layer's must be such an E too (it may
// differ: a Coder pack's backbone with the checkpoint's 512-expert MTP layer). 512 when there are no expert records.
uint32_t qwen38_expert_count(const std::vector<TtqRecord> &records) {
    static const std::string kLm = "model.language_model.layers.";
    static const char *const kSuffixes[] = {".mlp.experts.gate_up_proj", ".mlp.experts.down_proj", ".mlp.gate.weight"};
    const auto valid = [](uint64_t e) { return e >= 64u && e <= 512u && (e % 64u) == 0u; };
    uint64_t backbone = 0u;
    for (const TtqRecord &r : records) {
        const std::string name(r.name, strnlen(r.name, ttq_name_bytes));
        bool moe = false;
        for (const char *suf : kSuffixes) moe = moe || name.ends_with(suf);
        if (!moe) continue;
        const uint64_t e = (r.rank >= 1u) ? r.shape[0] : 0u;
        if (!valid(e)) {
            throw std::runtime_error("finalize: " + name + " has " + std::to_string(e) +
                                     " routed experts (need a multiple of 64 in 64..512)");
        }
        if (name.starts_with(kLm)) {
            if (backbone != 0u && e != backbone) {
                throw std::runtime_error("finalize: " + name + " has " + std::to_string(e) + " routed experts, another layer " +
                                         std::to_string(backbone) + " (one count for every backbone layer)");
            }
            backbone = e;
        }
    }
    return backbone != 0u ? uint32_t(backbone) : 512u;
}

void finalize_one_ttq(const std::string &ttq_path, const std::string &dir_path, uint32_t model_id, uint32_t layers,
                      uint32_t experts, uint32_t dim, uint32_t vocab, uint32_t top_k = 0u) {
    if (top_k > 10u) {
        throw std::runtime_error("finalize: top-k " + std::to_string(top_k) + " is not in 1..10 (0 = default 10)");
    }
    int dfd = open(dir_path.c_str(), O_RDONLY);
    if (dfd < 0) {
        throw std::runtime_error("cannot open record directory " + dir_path + ": " + std::strerror(errno));
    }
    struct stat dst{};
    if (fstat(dfd, &dst) != 0) {
        close(dfd);
        throw std::runtime_error("fstat failed on " + dir_path);
    }
    if (size_t(dst.st_size) % sizeof(TtqRecord) != 0) {
        close(dfd);
        throw std::runtime_error("corrupt record directory size in " + dir_path);
    }
    const size_t raw_count = size_t(dst.st_size) / sizeof(TtqRecord);
    std::vector<TtqRecord> raw_records(raw_count);
    size_t rdone = 0;
    while (rdone < size_t(dst.st_size)) {
        const ssize_t n = read(dfd, (uint8_t *)raw_records.data() + rdone, size_t(dst.st_size) - rdone);
        if (n <= 0) {
            close(dfd);
            throw std::runtime_error("short read on " + dir_path);
        }
        rdone += size_t(n);
    }
    close(dfd);

    // Deduplicate by tensor name (keep last in case a shard was retried) and sort lexicographically.
    std::unordered_map<std::string, TtqRecord> unique_map;
    for (const TtqRecord &r : raw_records) {
        const size_t nlen = strnlen(r.name, ttq_name_bytes);
        unique_map[std::string(r.name, nlen)] = r;
    }
    std::vector<TtqRecord> records;
    records.reserve(unique_map.size());
    for (const auto &kv : unique_map) {
        records.push_back(kv.second);
    }
    std::sort(records.begin(), records.end(),
              [](const TtqRecord &a, const TtqRecord &b) { return std::strncmp(a.name, b.name, ttq_name_bytes) < 0; });

    const uint64_t dir_offset = sizeof(TtqHeader);
    const uint64_t dir_bytes = uint64_t(records.size()) * sizeof(TtqRecord);
    if (dir_offset + dir_bytes > ttq_streaming_data_offset) {
        throw std::runtime_error("TTQ directory exceeds reserved 1 MiB header space");
    }

    if (model_id == ttq_model_qwen38_flash_next && experts == 0u) {
        experts = qwen38_expert_count(records);
    }

    TtqHeader hdr{};
    std::memcpy(hdr.magic, ttq_magic, sizeof(ttq_magic));
    hdr.version = 1u;
    hdr.model = model_id;
    hdr.tensor_count = uint32_t(records.size());
    hdr.reserved = top_k & 0xFFu;
    hdr.directory_offset = dir_offset;
    hdr.data_offset = ttq_streaming_data_offset;
    hdr.layer_count = layers;
    hdr.expert_count = experts;
    hdr.dim = dim;
    hdr.vocab = vocab;

    int tfd = open(ttq_path.c_str(), O_RDWR);
    if (tfd < 0) {
        throw std::runtime_error("cannot open TTQ for finalize: " + ttq_path);
    }
    try {
        write_all_at(tfd, 0, &hdr, sizeof(hdr));
        if (!records.empty()) {
            write_all_at(tfd, dir_offset, records.data(), size_t(dir_bytes));
        }
        if (fsync(tfd) != 0) {
            throw std::runtime_error("fsync failed on " + ttq_path);
        }
    } catch (...) {
        close(tfd);
        throw;
    }
    close(tfd);
    std::printf("Finalized %s: %zu tensors\n", ttq_path.c_str(), records.size());
}

} // namespace

TtqFile::TtqFile(const char *path) {
    fd_ = open(path, O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("cannot open TTQ file " + std::string(path) + ": " + std::strerror(errno));
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0) {
        close(fd_);
        fd_ = -1;
        throw std::runtime_error("cannot stat TTQ file " + std::string(path));
    }
    size_ = size_t(st.st_size);
    if (size_ < sizeof(TtqHeader)) {
        close(fd_);
        fd_ = -1;
        throw std::runtime_error("TTQ file too small: " + std::string(path));
    }
    void *mapped = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (mapped == MAP_FAILED) {
        close(fd_);
        fd_ = -1;
        throw std::runtime_error("cannot mmap TTQ file " + std::string(path) + ": " + std::strerror(errno));
    }
    bytes_ = (const std::byte *)mapped;
    std::memcpy(&header_, bytes_, sizeof(TtqHeader));
    if (std::memcmp(header_.magic, ttq_magic, sizeof(ttq_magic)) != 0 || header_.version != 1u) {
        munmap((void *)bytes_, size_);
        close(fd_);
        fd_ = -1;
        bytes_ = nullptr;
        throw std::runtime_error("invalid TTQ header in " + std::string(path));
    }
    const uint64_t dir_bytes = uint64_t(header_.tensor_count) * sizeof(TtqRecord);
    if (header_.directory_offset > size_ || dir_bytes > size_ - header_.directory_offset) {
        munmap((void *)bytes_, size_);
        close(fd_);
        fd_ = -1;
        bytes_ = nullptr;
        throw std::runtime_error("TTQ directory out of bounds in " + std::string(path));
    }
    records_.resize(header_.tensor_count);
    if (header_.tensor_count > 0) {
        std::memcpy(records_.data(), bytes_ + header_.directory_offset, size_t(dir_bytes));
    }
    index_.reserve(records_.size());
    for (size_t i = 0; i < records_.size(); ++i) {
        const size_t len = strnlen(records_[i].name, ttq_name_bytes);
        index_[std::string_view(records_[i].name, len)] = i;
    }
}

TtqFile::~TtqFile() {
    if (bytes_) {
        munmap((void *)bytes_, size_);
        bytes_ = nullptr;
    }
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
}

const TtqRecord *TtqFile::find(std::string_view name) const {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &records_[it->second];
}

const TtqRecord &TtqFile::require(std::string_view name) const {
    const TtqRecord *rec = find(name);
    if (!rec) {
        throw std::runtime_error("missing TTQ tensor: " + std::string(name));
    }
    return *rec;
}

void TtqFile::drop_cache() const {
    if (bytes_ && size_ > 0u) {
        (void)madvise(const_cast<std::byte *>(bytes_), size_, MADV_DONTNEED);
    }
    if (fd_ >= 0) {
        (void)posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
    }
}

void TtqFile::drop_record_cache(const TtqRecord &record) const {
    if (!bytes_ || fd_ < 0 || record.size == 0u || record.offset >= size_) {
        return;
    }
    constexpr uint64_t kPage = 4096u;
    const uint64_t lo = record.offset & ~(kPage - 1u);
    const uint64_t end = std::min<uint64_t>(uint64_t(size_), record.offset + record.size);
    const uint64_t hi = end & ~(kPage - 1u); // floor to page boundary so adjacent tensors stay intact
    if (hi <= lo) {
        return;
    }
    const size_t len = size_t(hi - lo);
    (void)madvise(const_cast<std::byte *>(bytes_ + lo), len, MADV_DONTNEED);
    (void)posix_fadvise(fd_, off_t(lo), off_t(len), POSIX_FADV_DONTNEED);
}

void TtqFile::willneed_record(const TtqRecord &record) const {
    if (fd_ < 0 || record.size == 0u || record.offset >= size_) {
        return;
    }
    const size_t len = size_t(std::min<uint64_t>(record.size, uint64_t(size_) - record.offset));
    (void)posix_fadvise(fd_, off_t(record.offset), off_t(len), POSIX_FADV_WILLNEED);
}

uint16_t fp32_to_bf16(float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t lsb = (bits >> 16) & 1;
    bits += 0x7FFF + lsb;
    return uint16_t(bits >> 16);
}

uint8_t pack_bfp4_value(float value, uint8_t exponent) {
    return pack_bfp_value(value, exponent, 3);
}

uint8_t pack_bfp8_value(float value, uint8_t exponent) {
    return pack_bfp_value(value, exponent, 7);
}

void pack_bfp4_section(const float *values, uint8_t *exponent, uint8_t *bfp4_data) {
    *exponent = choose_bfp_exponent(values, 3);
    for (size_t i = 0; i < bfp_section; ++i) {
        const uint8_t packed4 = pack_bfp4_value(values[i], *exponent);
        if ((i & 1) == 0) {
            bfp4_data[i / 2] = packed4;
        } else {
            bfp4_data[i / 2] |= uint8_t(packed4 << 4);
        }
    }
}

void pack_bfp8_section(const float *values, uint8_t *exponent, uint8_t *bfp8_data) {
    *exponent = choose_bfp_exponent(values, 7);
    for (size_t i = 0; i < bfp_section; ++i) {
        bfp8_data[i] = pack_bfp8_value(values[i], *exponent);
    }
}

void pack_bf16_tensix_rows(const uint16_t *rows, size_t columns, uint8_t *tiles) {
    for (size_t k = 0; k < columns / tile_dim; ++k) {
        uint16_t *tile = (uint16_t *)(tiles + k * bf16_tile_bytes);
        for (size_t i = 0; i < tile_dim; ++i) {
            uint16_t *dst = tile + (i / 2) * 32 + (i & 1) * tile_dim;
            for (size_t row = 0; row < tile_dim; ++row) {
                dst[row] = rows[row * columns + k * tile_dim + i];
            }
        }
    }
}

void pack_bfp8_strip_rows(const float *rows, uint8_t *strip) {
    uint8_t *exponents = strip;
    uint8_t *data = strip + requant_bfp8_strip_exponent_bytes;
    for (size_t column = 0; column < requant_bfp8_strip_columns; column += tile_dim) {
        for (size_t row = 0; row < tile_dim; ++row) {
            pack_bfp8_section(rows + row * requant_bfp8_strip_columns + column, exponents + column + row,
                              data + column * tile_dim + row * tile_dim);
        }
    }
}

#if defined(__x86_64__)
[[gnu::target("arch=x86-64-v4")]]
static void pack_bfp4_section_avx512(const float *values, uint8_t *exponent, uint8_t *bfp4_data) {
    const __m512 v = _mm512_loadu_ps(values);
    const __m512 sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(int(0x80000000u)));
    const __m512 abs_v = _mm512_andnot_ps(sign_mask, v);
    const float max_abs = _mm512_reduce_max_ps(abs_v);
    if (max_abs == 0.0f) {
        *exponent = 0;
        std::memset(bfp4_data, 0, 8);
        return;
    }
    const uint32_t max_exp = (std::bit_cast<uint32_t>(max_abs) >> 23) & 255u;
    if (max_exp < 4u || max_exp > 252u) {
        pack_bfp4_section(values, exponent, bfp4_data);
        return;
    }
    const __m512 half = _mm512_set1_ps(0.5f);
    const __m512 seven = _mm512_set1_ps(7.0f);

    const __m512 inv0 = _mm512_set1_ps(std::bit_cast<float>((256u - max_exp) << 23));
    const __m512 sc0 = _mm512_set1_ps(std::bit_cast<float>((max_exp - 2u) << 23));
    const __m512 m0 = _mm512_min_ps(_mm512_roundscale_ps(_mm512_add_ps(_mm512_mul_ps(abs_v, inv0), half),
                                                         _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC),
                                    seven);
    const __m512 u0 = _mm512_mul_ps(m0, sc0);

    const __m512 inv1 = _mm512_set1_ps(std::bit_cast<float>((257u - max_exp) << 23));
    const __m512 sc1 = _mm512_set1_ps(std::bit_cast<float>((max_exp - 3u) << 23));
    const __m512 m1 = _mm512_min_ps(_mm512_roundscale_ps(_mm512_add_ps(_mm512_mul_ps(abs_v, inv1), half),
                                                         _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC),
                                    seven);
    const __m512 u1 = _mm512_mul_ps(m1, sc1);

    const __m512d a_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(abs_v));
    const __m512d a_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(abs_v, 1));

    const __m512d d0_lo = _mm512_sub_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(u0)), a_lo);
    const __m512d d0_hi = _mm512_sub_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(u0, 1)), a_hi);
    const double err0 = _mm512_reduce_add_pd(_mm512_fmadd_pd(d0_lo, d0_lo, _mm512_mul_pd(d0_hi, d0_hi)));

    const __m512d d1_lo = _mm512_sub_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(u1)), a_lo);
    const __m512d d1_hi = _mm512_sub_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(u1, 1)), a_hi);
    const double err1 = _mm512_reduce_add_pd(_mm512_fmadd_pd(d1_lo, d1_lo, _mm512_mul_pd(d1_hi, d1_hi)));

    if (std::fabs(err1 - err0) <= 1e-11 * (err0 + err1)) {
        pack_bfp4_section(values, exponent, bfp4_data);
        return;
    }

    const bool use1 = err1 < err0;
    *exponent = uint8_t(use1 ? (max_exp - 1u) : max_exp);
    const __m512i mag_i = _mm512_cvttps_epi32(use1 ? m1 : m0);
    const __mmask16 nz = _mm512_cmpneq_epi32_mask(mag_i, _mm512_setzero_si512());
    const __m512i sign_i =
        _mm512_srli_epi32(_mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32(int(0x80000000u))), 28);
    const __m512i nib_i = _mm512_maskz_or_epi32(nz, mag_i, sign_i);
    const __m128i bytes16 = _mm512_cvtepi32_epi8(nib_i);
    const __m128i lo = _mm_and_si128(bytes16, _mm_set1_epi16(0x000F));
    const __m128i hi = _mm_srli_epi16(_mm_and_si128(bytes16, _mm_set1_epi16(0x0F00)), 4);
    const __m128i packed8 = _mm_packus_epi16(_mm_or_si128(lo, hi), _mm_setzero_si128());
    _mm_storel_epi64(reinterpret_cast<__m128i *>(bfp4_data), packed8);
}

[[gnu::target("arch=x86-64-v4")]]
static void pack_bfp4_strip_avx512(const float *rows, size_t columns, uint8_t *strip) {
    for (size_t first = 0; first < columns; first += 2048) {
        const size_t count = std::min(size_t(2048), columns - first);
        uint8_t *chunk = strip + first * 9;
        for (size_t i = 0; i < count; ++i) {
            const size_t column = (i / 16) * 16;
            const size_t row = i % 16;
            pack_bfp4_section_avx512(rows + row * columns + first + column, chunk + i,
                                     chunk + count + column * 8 + row * 8);
        }
    }
}
#endif

void pack_bfp4_strip(const float *rows, size_t columns, uint8_t *strip) {
#if defined(__x86_64__)
    static const bool has_avx512 = __builtin_cpu_supports("x86-64-v4");
    if (has_avx512) {
        pack_bfp4_strip_avx512(rows, columns, strip);
        return;
    }
#endif
    for (size_t first = 0; first < columns; first += 2048) {
        const size_t count = std::min(size_t(2048), columns - first);
        uint8_t *chunk = strip + first * 9;
        for (size_t i = 0; i < count; ++i) {
            const size_t column = (i / 16) * 16;
            const size_t row = i % 16;
            pack_bfp4_section(rows + row * columns + first + column, chunk + i, chunk + count + column * 8 + row * 8);
        }
    }
}

void pack_bfp8_qstrip(const float *rows, size_t columns, uint8_t *strip) {
    for (size_t first = 0; first < columns; first += 2048) {
        const size_t count = std::min(size_t(2048), columns - first);
        uint8_t *chunk = strip + first * 17;
        for (size_t tile = 0; tile < count / 16; ++tile) {
            for (size_t row = 0; row < 16; ++row) {
                pack_bfp8_section(rows + row * columns + first + tile * 16, chunk + tile * 16 + row,
                                  chunk + count + tile * 256 + row * 16);
            }
        }
    }
}

void pack_ple_bfp4_row160(const uint16_t *bf16_row, uint8_t *out90) {
    float vals[16];
    for (size_t s = 0; s < 10; ++s) {
        for (size_t i = 0; i < 16; ++i) {
            vals[i] = bf16_bits_to_fp32(bf16_row[s * 16 + i]);
        }
        pack_bfp4_section(vals, out90 + s, out90 + 10 + s * 8);
    }
}

void unpack_ple_bfp4_row160(const uint8_t *in90, uint16_t *bf16_row) {
    for (size_t s = 0; s < 10; ++s) {
        const uint8_t exp = in90[s];
        const uint8_t *dat = in90 + 10 + s * 8;
        if (exp == 0u) {
            std::memset(bf16_row + s * 16, 0, 16 * sizeof(uint16_t));
            continue;
        }
        const float scale = std::ldexp(1.0f, int(exp) - 127 - 2);
        for (size_t i = 0; i < 16; ++i) {
            const uint8_t nib = (i & 1u) ? (dat[i >> 1] >> 4) : (dat[i >> 1] & 0xFu);
            const uint32_t mag = nib & 7u;
            if (!mag) {
                bf16_row[s * 16 + i] = 0u;
            } else {
                const float v = (nib & 8u) ? -scale * float(mag) : scale * float(mag);
                bf16_row[s * 16 + i] = fp32_to_bf16(v);
            }
        }
    }
}

namespace {

// ggml's IQ4_NL values (ggml-common.h kvalues_iq4nl).
constexpr int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// IEEE binary16 -> binary32, exact (subnormals and specials included), as ggml's GGML_FP16_TO_FP32.
float fp16_bits_to_fp32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exponent = (h >> 10) & 0x1Fu;
    uint32_t mantissa = h & 0x3FFu;
    uint32_t bits = 0;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            bits = sign;
        } else {
            uint32_t e = 113u;                                   // 127 - 15 + 1
            while ((mantissa & 0x400u) == 0u) {
                mantissa <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((mantissa & 0x3FFu) << 13);
        }
    } else if (exponent == 31u) {
        bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    return std::bit_cast<float>(bits);
}

} // namespace

PleRowFormat ple_row_format_for(const std::string &table_path) {
    const size_t slash = table_path.find_last_of('/');
    const std::string dir = slash == std::string::npos ? std::string(".") : table_path.substr(0, slash);
    std::ifstream in(dir + "/ple-table.format");
    if (!in) {
        return PleRowFormat::bfp4;
    }
    std::string word;
    in >> word;
    if (word == "iq4_nl") {
        return PleRowFormat::iq4_nl;
    }
    if (word == "bfp4") {
        return PleRowFormat::bfp4;
    }
    throw std::runtime_error("unknown PLE row format '" + word + "' in " + dir + "/ple-table.format");
}

namespace {

// /proc/meminfo's MemAvailable in bytes, or SIZE_MAX when it cannot be read (then the allocator decides).
size_t mem_available_bytes() {
    std::ifstream in("/proc/meminfo");
    for (std::string line; std::getline(in, line);) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            return size_t(std::stoull(line.substr(13))) * 1024u;      // "MemAvailable:   123456 kB"
        }
    }
    return SIZE_MAX;
}

} // namespace

void PleTableMemory::load(const std::string &path, size_t min_bytes, size_t margin_bytes) {
    release();
    const PleRowFormat format = ple_row_format_for(path);
    const auto t0 = std::chrono::steady_clock::now();
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("cannot open PLE table " + path + ": " + std::strerror(errno));
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        close(fd);
        throw std::runtime_error("fstat failed on PLE table " + path);
    }
    const size_t bytes = size_t(st.st_size);
    if (bytes < min_bytes) {
        close(fd);
        throw std::runtime_error("PLE table truncated: " + path);
    }
    const size_t available = mem_available_bytes();
    if (available != SIZE_MAX && available < bytes + margin_bytes) {
        close(fd);
        throw std::runtime_error("PLE table: needs " + std::to_string(bytes) + " bytes of RAM plus a margin of " +
                                 std::to_string(margin_bytes) + ", MemAvailable is " + std::to_string(available));
    }
    constexpr size_t huge = size_t(2) << 20;
    const size_t mapped = std::max(huge, (bytes + huge - 1) & ~(huge - 1));
    void *p = mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("cannot allocate " + std::to_string(mapped) + " bytes for the PLE table");
    }
    (void)madvise(p, mapped, MADV_HUGEPAGE);                      // a hint: refused on hosts without transparent huge pages
    auto *dst = (uint8_t *)p;
    size_t done = 0;
    while (done < bytes) {
        const size_t want = std::min(size_t(64) << 20, bytes - done);
        const ssize_t n = pread(fd, dst + done, want, off_t(done));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            const std::string why = n < 0 ? std::strerror(errno) : "end of file";
            munmap(p, mapped);
            close(fd);
            throw std::runtime_error("reading the PLE table " + path + " failed at byte " + std::to_string(done) + ": " + why);
        }
        done += size_t(n);
    }
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);          // the table is in our memory now: no second copy in the page cache
    close(fd);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (mprotect(p, mapped, PROT_READ) != 0) {
        munmap(p, mapped);
        throw std::runtime_error("mprotect failed on the PLE table memory");
    }
    data_ = dst;
    size_ = bytes;
    mapped_ = mapped;
    load_seconds_ = seconds;
    format_ = format;
}

void PleTableMemory::release() {
    if (data_ != nullptr) {
        munmap(data_, mapped_);
        data_ = nullptr;
        size_ = 0;
        mapped_ = 0;
        load_seconds_ = 0.0;
    }
}

void unpack_ple_iq4nl_row160(const uint8_t *in90, uint16_t *bf16_row) {
    for (size_t b = 0; b < 5; ++b) {
        const uint8_t *block = in90 + b * 18u;
        const float d = fp16_bits_to_fp32(uint16_t(block[0] | (uint16_t(block[1]) << 8)));
        const uint8_t *qs = block + 2;
        uint16_t *out = bf16_row + b * 32u;
        for (size_t j = 0; j < 16; ++j) {
            out[j] = fp32_to_bf16(d * float(kvalues_iq4nl[qs[j] & 0x0Fu]));
            out[j + 16] = fp32_to_bf16(d * float(kvalues_iq4nl[qs[j] >> 4]));
        }
    }
}

void convert_qwen38_safetensors_shard(const char *shard_path, const char *out_dir) {
    int sfd = open(shard_path, O_RDONLY);
    if (sfd < 0) {
        throw std::runtime_error("cannot open shard " + std::string(shard_path) + ": " + std::strerror(errno));
    }
    struct stat st{};
    if (fstat(sfd, &st) != 0 || st.st_size < 8) {
        close(sfd);
        throw std::runtime_error("invalid safetensors shard " + std::string(shard_path));
    }
    const size_t file_size = size_t(st.st_size);
    void *mapped = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, sfd, 0);
    if (mapped == MAP_FAILED) {
        close(sfd);
        throw std::runtime_error("mmap failed on " + std::string(shard_path));
    }
    const auto *base = (const uint8_t *)mapped;

    try {
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        if (hdr_len == 0 || 8 + hdr_len > file_size) {
            throw std::runtime_error("corrupt safetensors header in " + std::string(shard_path));
        }
        const Json hdr = parse_json(std::string_view((const char *)(base + 8), size_t(hdr_len)));
        if (hdr.type != Json::Type::object) {
            throw std::runtime_error("safetensors header is not a JSON object");
        }
        const uint8_t *data_base = base + 8 + hdr_len;
        const size_t data_avail = file_size - (8 + size_t(hdr_len));

        const std::string dir(out_dir);
        const std::string model_ttq = dir + "/model-bfp4e-bfp8d-mtp.ttq";
        const std::string model_dir = dir + "/model-bfp4e-bfp8d-mtp.ttq.dir";
        const std::string vis_ttq = dir + "/vision-bfp8.ttq";
        const std::string vis_dir = dir + "/vision-bfp8.ttq.dir";
        const std::string ple_bin = dir + "/ple-table.bin";

        int model_fd = -1;
        uint64_t model_pos = 0;
        int vis_fd = -1;
        uint64_t vis_pos = 0;
        int ple_fd = -1;

        auto ensure_model = [&]() {
            if (model_fd < 0) {
                model_pos = open_streaming_ttq_fd(model_ttq, model_fd);
            }
        };
        auto ensure_vis = [&]() {
            if (vis_fd < 0) {
                vis_pos = open_streaming_ttq_fd(vis_ttq, vis_fd);
            }
        };
        auto ensure_ple = [&]() {
            if (ple_fd < 0) {
                ple_fd = open(ple_bin.c_str(), O_RDWR | O_CREAT, 0644);
                if (ple_fd < 0) {
                    throw std::runtime_error("cannot open " + ple_bin + ": " + std::strerror(errno));
                }
            }
        };

        std::vector<float> strip_f32;
        std::vector<uint8_t> out_buf;
        size_t converted_count = 0;

        try {
            // Process tensors in deterministic sorted name order.
            std::vector<std::string> names;
            names.reserve(hdr.fields.size());
            for (const auto &kv : hdr.fields) {
                if (kv.first != "__metadata__") {
                    names.push_back(kv.first);
                }
            }
            std::sort(names.begin(), names.end());

            constexpr std::string_view ple_prefix =
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_";

            for (const std::string &name : names) {
                const Json *meta = hdr.find(name);
                if (!meta || meta->type != Json::Type::object) {
                    throw std::runtime_error("missing tensor metadata: " + name);
                }
                const Json *dtype_j = field(*meta, "dtype", Json::Type::string, "string");
                const Json *shape_j = field(*meta, "shape", Json::Type::array, "array");
                const Json *off_j = field(*meta, "data_offsets", Json::Type::array, "array");
                if (!dtype_j || !shape_j || !off_j || off_j->items.size() != 2) {
                    throw std::runtime_error("incomplete safetensors metadata for: " + name);
                }
                const std::string &dtype = dtype_j->text;
                std::vector<uint64_t> shape;
                for (const Json &d : shape_j->items) {
                    shape.push_back(std::stoull(d.text));
                }
                const uint64_t off0 = std::stoull(off_j->items[0].text);
                const uint64_t off1 = std::stoull(off_j->items[1].text);
                if (off1 < off0 || off1 > data_avail) {
                    throw std::runtime_error("tensor data_offsets out of range: " + name);
                }
                const uint8_t *tptr = data_base + off0;
                const size_t tbytes = size_t(off1 - off0);

                // 1) Host-RAM 51B PLE n-gram table shards -> ple-table.bin (90 B/row BFP4).
                if (name.starts_with(ple_prefix) && name.ends_with(".weight")) {
                    if (dtype != "BF16" || shape.size() != 2 || shape[1] != 160) {
                        throw std::runtime_error("unexpected PLE shard tensor shape/dtype: " + name);
                    }
                    const std::string idx_str = name.substr(ple_prefix.size(), name.size() - ple_prefix.size() - 7);
                    const uint64_t shard_idx = std::stoull(idx_str);
                    const uint64_t rows = shape[0];
                    ensure_ple();
                    const uint64_t ple_chunk_rows = 16384;
                    out_buf.resize(size_t(ple_chunk_rows) * 90u);
                    const auto *bf16_in = (const uint16_t *)tptr;
                    const uint64_t base_row_offset = shard_idx * 2500012ull;
                    for (uint64_t r0 = 0; r0 < rows; r0 += ple_chunk_rows) {
                        const uint64_t cnt = std::min(ple_chunk_rows, rows - r0);
                        for (uint64_t r = 0; r < cnt; ++r) {
                            pack_ple_bfp4_row160(bf16_in + (r0 + r) * 160u, out_buf.data() + r * 90u);
                        }
                        write_all_at(ple_fd, (base_row_offset + r0) * 90ull, out_buf.data(), size_t(cnt) * 90u);
                    }
                    ++converted_count;
                    continue;
                }

                // 2) Route model.visual.* to vision-bfp8.ttq, everything else to model-bfp4e-bfp8d-mtp.ttq.
                const bool is_vis = name.starts_with("model.visual.");
                int &tfd = is_vis ? vis_fd : model_fd;
                uint64_t &tpos = is_vis ? vis_pos : model_pos;
                const std::string &tdir = is_vis ? vis_dir : model_dir;
                if (is_vis) {
                    ensure_vis();
                } else {
                    ensure_model();
                }

                if (name.size() >= ttq_name_bytes) {
                    throw std::runtime_error("tensor name exceeds ttq_name_bytes: " + name);
                }
                TtqRecord rec{};
                std::memcpy(rec.name, name.data(), name.size());
                rec.rank = uint32_t(std::min<size_t>(shape.size(), 4u));
                for (size_t d = 0; d < rec.rank; ++d) {
                    rec.shape[d] = shape[d];
                }
                tpos = (tpos + ttq_payload_alignment - 1u) & ~uint64_t(ttq_payload_alignment - 1u);
                rec.offset = tpos;

                if (is_qwen38_bfp4_expert(name)) {
                    if (dtype != "BF16" || shape.size() != 3 || (shape[1] % 16 != 0) || (shape[2] % 64 != 0)) {
                        throw std::runtime_error("unexpected MoE expert tensor: " + name);
                    }
                    rec.format = ttq_format_bfp4_strip;
                    const uint64_t E = shape[0], R = shape[1], K = shape[2];
                    const size_t strip_bytes = size_t(K) * 9u;
                    const size_t strips_per_e = size_t(R) / 16u;
                    const size_t expert_bytes = strips_per_e * strip_bytes;
                    strip_f32.resize(16u * size_t(K));
                    out_buf.resize(expert_bytes);
                    const auto *bf16_in = (const uint16_t *)tptr;
                    for (uint64_t e = 0; e < E; ++e) {
                        const uint16_t *e_in = bf16_in + e * R * K;
                        for (size_t s = 0; s < strips_per_e; ++s) {
                            const uint16_t *s_in = e_in + s * 16u * size_t(K);
                            for (size_t i = 0; i < 16u * size_t(K); ++i) {
                                strip_f32[i] = bf16_bits_to_fp32(s_in[i]);
                            }
                            pack_bfp4_strip(strip_f32.data(), size_t(K), out_buf.data() + s * strip_bytes);
                        }
                        write_all_at(tfd, tpos, out_buf.data(), expert_bytes);
                        tpos += expert_bytes;
                    }
                    rec.size = uint64_t(E) * expert_bytes;
                } else if (is_qwen38_bfp8_dense_2d(name, shape)) {
                    if (dtype != "BF16") {
                        throw std::runtime_error("expected BF16 for dense 2D tensor: " + name);
                    }
                    rec.format = ttq_format_bfp8_qstrip;
                    uint64_t R = shape[0], K = 1;
                    for (size_t d = 1; d < shape.size(); ++d) {
                        K *= shape[d];
                    }
                    if (R % 16 != 0 || K % 16 != 0) {
                        throw std::runtime_error("dense 2D tensor not multiple of 16: " + name);
                    }
                    rec.rank = 2u;
                    rec.shape[0] = R;
                    rec.shape[1] = K;
                    const size_t strip_bytes = size_t(K) * 17u;
                    const size_t total_strips = size_t(R) / 16u;
                    const size_t batch_strips = std::min<size_t>(total_strips, 256u);
                    strip_f32.resize(16u * size_t(K));
                    out_buf.resize(batch_strips * strip_bytes);
                    const auto *bf16_in = (const uint16_t *)tptr;
                    for (size_t s0 = 0; s0 < total_strips; s0 += batch_strips) {
                        const size_t cnt = std::min(batch_strips, total_strips - s0);
                        for (size_t s = 0; s < cnt; ++s) {
                            const uint16_t *s_in = bf16_in + (s0 + s) * 16u * size_t(K);
                            for (size_t i = 0; i < 16u * size_t(K); ++i) {
                                strip_f32[i] = bf16_bits_to_fp32(s_in[i]);
                            }
                            pack_bfp8_qstrip(strip_f32.data(), size_t(K), out_buf.data() + s * strip_bytes);
                        }
                        write_all_at(tfd, tpos, out_buf.data(), cnt * strip_bytes);
                        tpos += cnt * strip_bytes;
                    }
                    rec.size = uint64_t(total_strips) * strip_bytes;
                } else {
                    if (dtype == "BF16") {
                        rec.format = ttq_format_bf16_linear;
                    } else if (dtype == "F32") {
                        rec.format = ttq_format_f32_linear;
                    } else if (dtype == "I64") {
                        rec.format = ttq_format_i64_linear;
                    } else {
                        throw std::runtime_error("unsupported safetensors dtype " + dtype + " for " + name);
                    }
                    write_all_at(tfd, tpos, tptr, tbytes);
                    tpos += tbytes;
                    rec.size = tbytes;
                }

                append_ttq_dir_record(tdir, rec);
                ++converted_count;
            }
        } catch (...) {
            if (model_fd >= 0) {
                close(model_fd);
            }
            if (vis_fd >= 0) {
                close(vis_fd);
            }
            if (ple_fd >= 0) {
                close(ple_fd);
            }
            throw;
        }
        if (model_fd >= 0) {
            close(model_fd);
        }
        if (vis_fd >= 0) {
            close(vis_fd);
        }
        if (ple_fd >= 0) {
            close(ple_fd);
        }
        std::printf("Converted %s: %zu tensors\n", shard_path, converted_count);
    } catch (...) {
        munmap(mapped, file_size);
        close(sfd);
        throw;
    }
    munmap(mapped, file_size);
    close(sfd);
}

void finalize_qwen38_ttq(const char *out_dir, uint32_t top_k) {
    const std::string dir(out_dir);
    const std::string model_ttq = dir + "/model-bfp4e-bfp8d-mtp.ttq";
    const std::string model_dir = dir + "/model-bfp4e-bfp8d-mtp.ttq.dir";
    const std::string vis_ttq = dir + "/vision-bfp8.ttq";
    const std::string vis_dir = dir + "/vision-bfp8.ttq.dir";

    finalize_one_ttq(model_ttq, model_dir, ttq_model_qwen38_flash_next, 48u, 0u, 2560u, 248320u, top_k); // 0: E from the records
    finalize_one_ttq(vis_ttq, vis_dir, ttq_model_qwen38_flash_next_vision, 27u, 0u, 1152u, 0u);
}
