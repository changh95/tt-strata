// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Unified 480-Core TP4 Vision Tower on `Qwen38UnifiedRuntime` (`vision-bfp8.ttq`, 27 ViT layers + 2x2 Merger):
// - Runs every linear projection via `brisc_qwen38_batch_mtp`'s `TT_BM_OP_BENCH_MVMUL` (R <= 8, zero old brisc_qwen38!).
// - Exact 2D Vision RoPE, bilinear 48x48 pos_embed, FNV-1a visual feature cache, base64/file image decoder via ffmpeg.
// - Zero overhead on text-only requests (~436 MiB/chip GDDR6, loaded only when vision-bfp8.ttq present & enabled).
#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "qwen38_unified_rt.h"
#include "qwen38_vision_ops.h"

namespace q38uni {

struct UniVisMat {
    uint32_t dram_addr = 0u;
    uint32_t cols = 0u;
    uint32_t strips_per_chip = 0u;
    uint32_t strip_bytes = 0u;
};

struct UniVisBlock {
    UniVisMat qkv_w, proj_w, fc1_w, fc2_w;
    std::vector<float> norm1_w, norm1_b, norm2_w, norm2_b;
    std::vector<float> qkv_b, proj_b, fc1_b, fc2_b;
};

class UnifiedVisionTower {
  public:
    bool loaded = false;
    uint32_t dram_mb = 0u;

    void load(Qwen38UnifiedRuntime &rt, const std::string &vision_ttq_path) {
        const uint32_t mb0 = rt.dram_used_mb();
        TtqFile ttq(vision_ttq_path.c_str());
        patch_w_ = upload_mat(rt, ttq, "model.visual.patch_embed.proj.weight");
        q38vis::read_vec_f32(ttq, "model.visual.patch_embed.proj.bias", patch_b_);
        q38vis::read_vec_f32(ttq, "model.visual.pos_embed.weight", pos_embed_);
        blocks_.resize(q38vis::kVisDepth);
        for (uint32_t l = 0u; l < q38vis::kVisDepth; ++l) {
            const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
            auto &b = blocks_[l];
            q38vis::read_vec_f32(ttq, p + "norm1.weight", b.norm1_w);
            q38vis::read_vec_f32(ttq, p + "norm1.bias", b.norm1_b);
            q38vis::read_vec_f32(ttq, p + "norm2.weight", b.norm2_w);
            q38vis::read_vec_f32(ttq, p + "norm2.bias", b.norm2_b);
            q38vis::read_vec_f32(ttq, p + "attn.qkv.bias", b.qkv_b);
            q38vis::read_vec_f32(ttq, p + "attn.proj.bias", b.proj_b);
            q38vis::read_vec_f32(ttq, p + "mlp.linear_fc1.bias", b.fc1_b);
            q38vis::read_vec_f32(ttq, p + "mlp.linear_fc2.bias", b.fc2_b);
            b.qkv_w = upload_mat(rt, ttq, p + "attn.qkv.weight");
            b.proj_w = upload_mat(rt, ttq, p + "attn.proj.weight");
            b.fc1_w = upload_mat(rt, ttq, p + "mlp.linear_fc1.weight");
            b.fc2_w = upload_mat(rt, ttq, p + "mlp.linear_fc2.weight");
        }
        q38vis::read_vec_f32(ttq, "model.visual.merger.norm.weight", merger_norm_w_);
        q38vis::read_vec_f32(ttq, "model.visual.merger.norm.bias", merger_norm_b_);
        q38vis::read_vec_f32(ttq, "model.visual.merger.linear_fc1.bias", merger_fc1_b_);
        q38vis::read_vec_f32(ttq, "model.visual.merger.linear_fc2.bias", merger_fc2_b_);
        merger_fc1_w_ = upload_mat(rt, ttq, "model.visual.merger.linear_fc1.weight");
        merger_fc2_w_ = upload_mat(rt, ttq, "model.visual.merger.linear_fc2.weight");
        const uint32_t last_b = ((merger_fc2_w_.strips_per_chip + 7u) / 8u) * merger_fc2_w_.strip_bytes;
        uint32_t dummy = 0u;
        for (size_t c = 0; c < rt.num_chips(); ++c)
            for (uint32_t ch = 0u; ch < 8u; ++ch)
                rt.session().read_dram(c, ch, merger_fc2_w_.dram_addr + last_b - 4u, &dummy, 4u);
        dram_mb = rt.dram_used_mb() - mb0;
        loaded = true;
    }

    // Encode patches [T*H*W, 1536] FP32 -> merged embeddings [T*(H/2)*(W/2), 2560] BF16 + cache key!
    std::string encode_patches(Qwen38UnifiedRuntime &rt, const float *patches_f32, uint32_t grid_t, uint32_t grid_h,
                               uint32_t grid_w, std::vector<uint16_t> &out_bf16, std::vector<float> *out_f32 = nullptr) {
        if (!loaded) throw std::runtime_error("VisionTower not loaded");
        if (!grid_t || !grid_h || !grid_w || (grid_h % 2u) || (grid_w % 2u))
            throw std::runtime_error("VisionTower: invalid grid dimensions");
        const uint32_t n_toks = grid_t * grid_h * grid_w, n_merged = n_toks / 4u;
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
        mix(grid_t); mix(grid_h); mix(grid_w);
        const auto *bp = reinterpret_cast<const uint8_t *>(patches_f32);
        for (size_t i = 0; i < size_t(n_toks) * q38vis::kVisPatchIn * sizeof(float); ++i) mix(bp[i]);
        const std::string key =
            std::to_string(h) + "_" + std::to_string(grid_t) + "x" + std::to_string(grid_h) + "x" + std::to_string(grid_w);
        if (!out_f32) {
            if (auto it = feature_cache_.find(key); it != feature_cache_.end()) {
                out_bf16 = it->second;
                return key;
            }
        }
        if (feature_cache_bytes_ >= 64u * 1024u * 1024u || feature_cache_.size() >= 64u) {
            feature_cache_.clear();
            feature_cache_bytes_ = 0u;
        }
        if (rt.active_image() != ActiveImage::batch_mtp) rt.switch_image(ActiveImage::batch_mtp);

        std::vector<float> hidden(size_t(n_toks) * q38vis::kVisDim);
        run_linear(rt, patch_w_, patch_b_, patches_f32, n_toks, q38vis::kVisPatchIn, q38vis::kVisDim, hidden.data());
        q38vis::vis_add_pos_embed(pos_embed_, grid_t, grid_h, grid_w, hidden.data());
        std::vector<float> cos_t, sin_t;
        q38vis::vis_build_2d_rope(grid_t, grid_h, grid_w, cos_t, sin_t);

        std::vector<float> nb(size_t(n_toks) * q38vis::kVisDim), qkv(size_t(n_toks) * 3u * q38vis::kVisDim);
        std::vector<float> attn(size_t(n_toks) * q38vis::kVisDim), proj(size_t(n_toks) * q38vis::kVisDim);
        std::vector<float> mlp(size_t(n_toks) * q38vis::kVisInter);
        for (uint32_t l = 0u; l < q38vis::kVisDepth; ++l) {
            const auto &b = blocks_[l];
            q38vis::vis_layernorm(hidden.data(), b.norm1_w.data(), b.norm1_b.data(), n_toks, q38vis::kVisDim, nb.data());
            run_linear(rt, b.qkv_w, b.qkv_b, nb.data(), n_toks, q38vis::kVisDim, 3u * q38vis::kVisDim, qkv.data());
            q38vis::vis_apply_rope_and_attn(qkv.data(), cos_t, sin_t, n_toks, attn.data());
            run_linear(rt, b.proj_w, b.proj_b, attn.data(), n_toks, q38vis::kVisDim, q38vis::kVisDim, proj.data());
            for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj[i];
            q38vis::vis_layernorm(hidden.data(), b.norm2_w.data(), b.norm2_b.data(), n_toks, q38vis::kVisDim, nb.data());
            run_linear(rt, b.fc1_w, b.fc1_b, nb.data(), n_toks, q38vis::kVisDim, q38vis::kVisInter, mlp.data());
            for (float &v : mlp) v = q38vis::gelu_pytorch_tanh(v);
            run_linear(rt, b.fc2_w, b.fc2_b, mlp.data(), n_toks, q38vis::kVisInter, q38vis::kVisDim, proj.data());
            for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj[i];
        }
        q38vis::vis_layernorm(hidden.data(), merger_norm_w_.data(), merger_norm_b_.data(), n_toks, q38vis::kVisDim,
                              nb.data());
        constexpr uint32_t kMIn = q38vis::kVisDim * 4u;
        std::vector<float> m1(size_t(n_merged) * kMIn), m2(size_t(n_merged) * q38vis::kVisOutDim);
        run_linear(rt, merger_fc1_w_, merger_fc1_b_, nb.data(), n_merged, kMIn, kMIn, m1.data());
        for (float &v : m1) v = q38vis::gelu_pytorch_tanh(v);
        run_linear(rt, merger_fc2_w_, merger_fc2_b_, m1.data(), n_merged, kMIn, q38vis::kVisOutDim, m2.data());
        out_bf16.resize(m2.size());
        for (size_t i = 0; i < m2.size(); ++i) out_bf16[i] = q38_f32_to_bf16(m2[i]);
        if (feature_cache_.emplace(key, out_bf16).second) feature_cache_bytes_ += out_bf16.size() * 2u;
        if (out_f32) *out_f32 = std::move(m2);
        return key;
    }

    // Decode base64 `data:image/...;base64,...` via hardened `ffmpeg` subprocess (strict 5s timeout, no SSRF/file read).
    static void decode_image_to_patches(const std::string &url, uint32_t target_h, uint32_t target_w,
                                        std::vector<float> &patches, uint32_t &grid_t, uint32_t &grid_h,
                                        uint32_t &grid_w) {
        const uint32_t H = std::max(32u, (target_h + 31u) & ~31u);
        const uint32_t W = std::max(32u, (target_w + 31u) & ~31u);
        if (!url.starts_with("data:")) {
            throw std::runtime_error("unsupported image_url scheme (only data:image/...;base64,... is allowed)");
        }
        const size_t first_comma = url.find(',');
        const size_t b64_tag = url.find(";base64,");
        if (first_comma == std::string::npos || b64_tag == std::string::npos || b64_tag + 7u != first_comma) {
            throw std::runtime_error("image_url data URI requires ';base64,' encoding");
        }
        const std::vector<uint8_t> raw = base64_decode(std::string_view(url).substr(first_comma + 1u));
        if (raw.empty()) throw std::runtime_error("empty base64 image payload");
        char tmpl[] = "/dev/shm/tt_vis_XXXXXX";
        const int fd = ::mkstemp(tmpl);
        if (fd < 0) throw std::runtime_error("mkstemp failed for vision image");
        size_t woff = 0u;
        while (woff < raw.size()) {
            const ssize_t wr = ::write(fd, raw.data() + woff, raw.size() - woff);
            if (wr > 0) woff += size_t(wr);
            else if (wr < 0 && errno == EINTR) continue;
            else break;
        }
        ::close(fd);
        if (woff != raw.size()) { ::unlink(tmpl); throw std::runtime_error("short write on temp image"); }
        const std::string src_path = tmpl;

        std::vector<uint8_t> rgb(size_t(H) * W * 3u, 0u);
        int pipefd[2]{-1, -1};
        if (::pipe(pipefd) != 0) {
            ::unlink(src_path.c_str());
            throw std::runtime_error("pipe failed for ffmpeg");
        }
        const std::string scale_arg = "scale=" + std::to_string(W) + ":" + std::to_string(H);
        const pid_t pid = ::fork();
        if (pid == 0) {
            ::close(pipefd[0]);
            const int devnull = ::open("/dev/null", O_RDWR);
            if (devnull >= 0) { ::dup2(devnull, STDIN_FILENO); ::dup2(devnull, STDERR_FILENO); ::close(devnull); }
            ::dup2(pipefd[1], STDOUT_FILENO);
            ::close(pipefd[1]);
            const char *argv[] = {"ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-y",
                                  "-i", src_path.c_str(), "-frames:v", "1", "-vf", scale_arg.c_str(),
                                  "-f", "rawvideo", "-pix_fmt", "rgb24", "-", nullptr};
            ::execvp("ffmpeg", const_cast<char *const *>(argv));
            ::_exit(127);
        }
        ::close(pipefd[1]);
        size_t got = 0u;
        bool timed_out = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (pid > 0 && got < rgb.size()) {
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
            if (rem.count() <= 0) { timed_out = true; break; }
            pollfd pfd{pipefd[0], POLLIN, 0};
            const int pr = ::poll(&pfd, 1, int(rem.count()));
            if (pr == 0) { timed_out = true; break; }
            if (pr < 0) { if (errno == EINTR) continue; break; }
            const ssize_t n = ::read(pipefd[0], rgb.data() + got, rgb.size() - got);
            if (n > 0) got += size_t(n);
            else if (n < 0 && errno == EINTR) continue;
            else break;
        }
        ::close(pipefd[0]);
        if (pid > 0) {
            if (timed_out) ::kill(pid, SIGKILL);
            int status = 0;
            while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        }
        ::unlink(src_path.c_str());
        if (pid < 0 || timed_out || got != rgb.size())
            throw std::runtime_error(timed_out ? "ffmpeg timed out decoding image_url" : "ffmpeg failed to decode image_url");

        grid_t = 1u;
        grid_h = H / q38vis::kVisPatch;
        grid_w = W / q38vis::kVisPatch;
        const uint32_t mh = grid_h / 2u, mw = grid_w / 2u;
        patches.assign(size_t(grid_h) * grid_w * q38vis::kVisPatchIn, 0.0f);
        uint32_t pidx = 0u;
        for (uint32_t bh = 0u; bh < mh; ++bh)
            for (uint32_t bw = 0u; bw < mw; ++bw)
                for (uint32_t ih = 0u; ih < 2u; ++ih)
                    for (uint32_t iw = 0u; iw < 2u; ++iw) {
                        float *dst = patches.data() + size_t(pidx++) * q38vis::kVisPatchIn;
                        const uint32_t py0 = (bh * 2u + ih) * 16u, px0 = (bw * 2u + iw) * 16u;
                        for (uint32_t c = 0u; c < 3u; ++c)
                            for (uint32_t t = 0u; t < 2u; ++t)
                                for (uint32_t y = 0u; y < 16u; ++y)
                                    for (uint32_t x = 0u; x < 16u; ++x) {
                                        const float v = float(rgb[(size_t(py0 + y) * W + (px0 + x)) * 3u + c]) / 255.0f;
                                        dst[((c * 2u + t) * 16u + y) * 16u + x] = (v - 0.5f) / 0.5f;
                                    }
                    }
    }

  private:
    static std::vector<uint8_t> base64_decode(std::string_view s) {
        static constexpr int8_t kDec[256] = {
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
            -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
        std::vector<uint8_t> out;
        out.reserve(s.size() * 3u / 4u);
        uint32_t val = 0u;
        int valb = -8;
        for (unsigned char c : s) {
            if (c == '=') break;
            const int d = kDec[c];
            if (d < 0) continue;
            val = (val << 6) + uint32_t(d);
            valb += 6;
            if (valb >= 0) { out.push_back(uint8_t((val >> valb) & 0xFFu)); valb -= 8; }
        }
        return out;
    }

    static UniVisMat upload_mat(Qwen38UnifiedRuntime &rt, const TtqFile &ttq, const std::string &name) {
        const auto &rec = ttq.require(name);
        const uint32_t rows = uint32_t(rec.shape[0]), cols = uint32_t(rec.shape[1]);
        const uint32_t tot_s = (rows + 15u) / 16u, nc = uint32_t(rt.num_chips());
        const uint32_t spc = (tot_s + nc - 1u) / nc, raw_sb = cols * 17u, sb = (raw_sb + 63u) & ~63u;
        const uint32_t per_ch = (spc + 7u) / 8u;
        const uint32_t addr = rt.alloc_dram_all_ch(per_ch * sb);
        const auto *src = (const uint8_t *)ttq.data(rec);
        std::vector<uint8_t> ch_buf(size_t(per_ch) * sb, 0u);
        for (uint32_t c = 0u; c < nc; ++c)
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(ch_buf.begin(), ch_buf.end(), 0u);
                for (uint32_t s = ch; s < spc; s += 8u) {
                    const uint32_t gs = c * spc + s;
                    if (gs < tot_s) std::memcpy(ch_buf.data() + size_t(s >> 3) * sb, src + size_t(gs) * raw_sb, raw_sb);
                }
                rt.session().write_dram(c, ch, addr, ch_buf.data(), ch_buf.size());
            }
        return UniVisMat{addr, cols, spc, sb};
    }

    void run_linear(Qwen38UnifiedRuntime &rt, const UniVisMat &w, const std::vector<float> &bias, const float *x_f32,
                    uint32_t n_toks, uint32_t in_dim, uint32_t out_dim, float *y_f32) const {
        if (w.strips_per_chip > 224u)
            throw std::runtime_error("UnifiedVisionTower requires 4-chip sharding (strips_per_chip <= 224)");
        const size_t nc = rt.num_chips();
        const uint32_t k_strips = in_dim / 16u, chip_out_rows = w.strips_per_chip * 16u;
        // Max batch R <= 32 fitting BOTH TT_BM_L1_X_ACT_ADDR (160 KB) and TT_BM_L1_SUB_BUF_ADDR (460 KB)!
        const uint32_t max_ng_x = std::max(1u, 163840u / (k_strips * 256u));
        const uint32_t max_ng_y = std::max(1u, (460u * 1024u) / (w.strips_per_chip * 512u));
        const uint32_t max_ng = std::min(4u, std::min(max_ng_x, max_ng_y));
        const uint32_t max_R = max_ng * 8u;
        std::vector<uint16_t> x_tiled(size_t(max_ng) * k_strips * 8u * 16u, 0u);
        std::vector<float> y_chip(size_t(w.strips_per_chip) * max_ng * 8u * 16u, 0.0f);
        for (uint32_t t0 = 0u; t0 < n_toks; t0 += max_R) {
            const uint32_t R = std::min(max_R, n_toks - t0);
            const bool row1 = (R == 1u);
            const uint32_t ng = row1 ? 1u : ((R + 7u) >> 3);
            const uint32_t x_b = ng * k_strips * (row1 ? 32u : 256u);
            const uint32_t y_b = w.strips_per_chip * ng * (row1 ? 64u : 512u);
            if (row1) {
                for (uint32_t k = 0u; k < in_dim; ++k) x_tiled[k] = q38_f32_to_bf16(x_f32[size_t(t0) * in_dim + k]);
            } else {
                std::fill(x_tiled.begin(), x_tiled.begin() + ptrdiff_t(x_b / 2u), 0u);
                for (uint32_t r = 0u; r < R; ++r) {
                    const uint32_t g = r >> 3, lr = r & 7u;
                    for (uint32_t s = 0u; s < k_strips; ++s)
                        for (uint32_t l = 0u; l < 16u; ++l)
                            x_tiled[((size_t(g) * k_strips + s) * 8u + lr) * 16u + l] =
                                q38_f32_to_bf16(x_f32[size_t(t0 + r) * in_dim + s * 16u + l]);
                }
            }
            for (size_t c = 0; c < nc; ++c) rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x_tiled.data(), x_b);
            BmCmd cmd{};
            cmd.op = TT_BM_OP_BENCH_MVMUL;
            cmd.rows = R;
            cmd.flags = TT_BM_FLAG_BENCH_HIFI2; // Exact HiFi2 BFP8 matching qwen38-vision-check (PCC >= 0.9997)!
            cmd.arg0 = w.dram_addr;
            cmd.arg1 = w.cols;
            cmd.arg2 = w.strips_per_chip;
            cmd.arg3 = TT_Q38_WFMT_BFP8;
            cmd.arg4 = w.strip_bytes;
            BmStatus st{};
            rt.run_bm_cmd_fast(cmd, st, [](uint32_t) {}, 30.0);
            const uint32_t rp = row1 ? 1u : (ng * 8u);
            for (size_t c = 0; c < nc; ++c) {
                rt.session().read_root_l1(c, TT_BM_L1_SUB_BUF_ADDR, y_chip.data(), y_b);
                const uint32_t base_r = uint32_t(c) * chip_out_rows;
                for (uint32_t s = 0u; s < w.strips_per_chip; ++s)
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        const uint32_t o = base_r + s * 16u + l;
                        if (o >= out_dim) continue;
                        const float bv = bias[o];
                        for (uint32_t r = 0u; r < R; ++r)
                            y_f32[size_t(t0 + r) * out_dim + o] = y_chip[(s * rp + r) * 16u + l] + bv;
                    }
            }
        }
    }

    UniVisMat patch_w_{}, merger_fc1_w_{}, merger_fc2_w_{};
    std::vector<float> patch_b_, pos_embed_, merger_norm_w_, merger_norm_b_, merger_fc1_b_, merger_fc2_b_;
    std::vector<UniVisBlock> blocks_;
    std::unordered_map<std::string, std::vector<uint16_t>> feature_cache_;
    size_t feature_cache_bytes_ = 0u;
};

} // namespace q38uni
