// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "qwen38_dev.h"
#include "qwen38_vision.h"
#include "qwen38_vision_ops.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace q38vis {

void VisionTower::load(q38rt::Qwen38Runtime &rt, const std::string &vision_ttq_path) {
    TtqFile ttq(vision_ttq_path.c_str());
    uint32_t pad_dummy = 0u;
    patch_w = upload_vis_mat_sharded(rt, ttq, "model.visual.patch_embed.proj.weight", pad_dummy);
    read_vec_f32(ttq, "model.visual.patch_embed.proj.bias", patch_b);
    read_vec_f32(ttq, "model.visual.pos_embed.weight", pos_embed);

    blocks.resize(kVisDepth);
    for (uint32_t l = 0u; l < kVisDepth; ++l) {
        const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
        auto &b = blocks[l];
        read_vec_f32(ttq, p + "norm1.weight", b.norm1_w);
        read_vec_f32(ttq, p + "norm1.bias", b.norm1_b);
        read_vec_f32(ttq, p + "norm2.weight", b.norm2_w);
        read_vec_f32(ttq, p + "norm2.bias", b.norm2_b);
        read_vec_f32(ttq, p + "attn.qkv.bias", b.qkv_b);
        read_vec_f32(ttq, p + "attn.proj.bias", b.proj_b);
        read_vec_f32(ttq, p + "mlp.linear_fc1.bias", b.fc1_b);
        read_vec_f32(ttq, p + "mlp.linear_fc2.bias", b.fc2_b);
        b.qkv_w = upload_vis_mat_sharded(rt, ttq, p + "attn.qkv.weight", pad_dummy);
        b.proj_w = upload_vis_mat_sharded(rt, ttq, p + "attn.proj.weight", pad_dummy);
        b.fc1_w = upload_vis_mat_sharded(rt, ttq, p + "mlp.linear_fc1.weight", b.fc1_pad_rows);
        b.fc2_w = upload_vis_mat_sharded(rt, ttq, p + "mlp.linear_fc2.weight", pad_dummy);
    }

    read_vec_f32(ttq, "model.visual.merger.norm.weight", merger_norm_w);
    read_vec_f32(ttq, "model.visual.merger.norm.bias", merger_norm_b);
    read_vec_f32(ttq, "model.visual.merger.linear_fc1.bias", merger_fc1_b);
    read_vec_f32(ttq, "model.visual.merger.linear_fc2.bias", merger_fc2_b);
    merger_fc1_w = upload_vis_mat_sharded(rt, ttq, "model.visual.merger.linear_fc1.weight", pad_dummy);
    merger_fc2_w = upload_vis_mat_sharded(rt, ttq, "model.visual.merger.linear_fc2.weight", pad_dummy);
    loaded = true;
}

void VisionTower::run_linear_480c(q38rt::Qwen38Runtime &rt, const Qwen38MatDesc &w, const std::vector<float> &bias,
                                  const float *x_f32, uint32_t n_toks, uint32_t in_dim, uint32_t out_dim,
                                  float *y_f32) const {
    const size_t nc = rt.num_chips();
    const uint32_t k_strips = in_dim / 16u;
    const uint32_t chip_out_rows = w.total_strips * 16u;
    std::vector<uint16_t> x_tiled(size_t(k_strips) * 8u * 16u, 0u);
    std::vector<float> y_chip(size_t(w.total_strips) * 8u * 16u, 0.0f);
    std::vector<Qwen38Status> statuses(nc);

    for (uint32_t t0 = 0u; t0 < n_toks; t0 += 8u) {
        const uint32_t R = std::min(8u, n_toks - t0);
        const bool row1 = (R == 1u);
        const uint32_t x_bytes = k_strips * (row1 ? 32u : 256u);
        const uint32_t y_bytes = w.total_strips * (row1 ? 64u : 512u);
        if (row1) {
            for (uint32_t k = 0u; k < in_dim; ++k) {
                x_tiled[k] = q38_f32_to_bf16(x_f32[size_t(t0) * in_dim + k]);
            }
        } else {
            std::fill(x_tiled.begin(), x_tiled.end(), 0u);
            for (uint32_t r = 0u; r < R; ++r) {
                const float *xr = x_f32 + size_t(t0 + r) * in_dim;
                for (uint32_t s = 0u; s < k_strips; ++s) {
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        x_tiled[(s * 8u + r) * 16u + l] = q38_f32_to_bf16(xr[s * 16u + l]);
                    }
                }
            }
        }
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_l1(c, rt.coord_noc(c), TT_Q38_L1_X_ACT_ADDR, x_tiled.data(), x_bytes);
        }
        Qwen38Cmd cmd{};
        cmd.op = TT_Q38_OP_MATVEC_TEST;
        cmd.rows = R;
        cmd.test_cols = w.cols;
        cmd.test_strips = w.total_strips;
        cmd.test_wfmt = w.wfmt;
        cmd.test_dram_addr = w.dram_addr;
        cmd.test_strip_bytes = w.strip_bytes;
        cmd.test_max_strips_per_w = w.max_strips_per_w;
        rt.run_cmd(cmd, statuses, 30.0);

        for (size_t c = 0; c < nc; ++c) {
            rt.session().read_l1(c, rt.coord_noc(c), TT_Q38_SCRATCH_Y_AUX, y_chip.data(), y_bytes);
            const uint32_t base_row = uint32_t(c) * chip_out_rows;
            const uint32_t rp = row1 ? 1u : 8u;
            for (uint32_t s = 0u; s < w.total_strips; ++s) {
                for (uint32_t l = 0u; l < 16u; ++l) {
                    const uint32_t o = base_row + s * 16u + l;
                    if (o >= out_dim) {
                        continue;
                    }
                    const float bv = bias[o];
                    for (uint32_t r = 0u; r < R; ++r) {
                        y_f32[size_t(t0 + r) * out_dim + o] = y_chip[(s * rp + r) * 16u + l] + bv;
                    }
                }
            }
        }
    }
}

void VisionTower::encode_patches(q38rt::Qwen38Runtime &rt, const float *patches_f32, uint32_t grid_t, uint32_t grid_h,
                                 uint32_t grid_w, std::vector<uint16_t> &out_bf16, std::vector<float> *out_f32) {
    if (grid_t == 0u || grid_h == 0u || grid_w == 0u || (grid_h % kVisMerge) != 0u || (grid_w % kVisMerge) != 0u) {
        throw std::runtime_error("VisionTower: grid_t/h/w must be > 0 and grid_h/grid_w divisible by 2");
    }
    const uint32_t n_toks = grid_t * grid_h * grid_w;
    const uint32_t n_merged = n_toks / (kVisMerge * kVisMerge);

    // Feature cache lookup (byte-level FNV-1a over grid + pixels, bounded to 64 entries).
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    mix(grid_t);
    mix(grid_h);
    mix(grid_w);
    const auto *bp = reinterpret_cast<const uint8_t *>(patches_f32);
    const size_t nbytes = size_t(n_toks) * kVisPatchIn * sizeof(float);
    for (size_t i = 0; i < nbytes; ++i) {
        mix(bp[i]);
    }
    const std::string key = std::to_string(h) + "_" + std::to_string(grid_t) + "x" + std::to_string(grid_h) + "x" +
                            std::to_string(grid_w);
    if (!out_f32) {
        auto it = feature_cache.find(key);
        if (it != feature_cache.end()) {
            out_bf16 = it->second;
            return;
        }
    }
    if (feature_cache.size() >= 64u) {
        feature_cache.clear();
    }

    std::vector<float> hidden(size_t(n_toks) * kVisDim);
    run_linear_480c(rt, patch_w, patch_b, patches_f32, n_toks, kVisPatchIn, kVisDim, hidden.data());
    vis_add_pos_embed(pos_embed, grid_t, grid_h, grid_w, hidden.data());

    std::vector<float> cos_tbl, sin_tbl;
    vis_build_2d_rope(grid_t, grid_h, grid_w, cos_tbl, sin_tbl);

    std::vector<float> norm_buf(size_t(n_toks) * kVisDim);
    std::vector<float> qkv_buf(size_t(n_toks) * 3u * kVisDim);
    std::vector<float> attn_buf(size_t(n_toks) * kVisDim);
    std::vector<float> proj_buf(size_t(n_toks) * kVisDim);
    std::vector<float> mlp_buf(size_t(n_toks) * kVisInter);

    for (uint32_t l = 0u; l < kVisDepth; ++l) {
        const auto &b = blocks[l];
        vis_layernorm(hidden.data(), b.norm1_w.data(), b.norm1_b.data(), n_toks, kVisDim, norm_buf.data());
        run_linear_480c(rt, b.qkv_w, b.qkv_b, norm_buf.data(), n_toks, kVisDim, 3u * kVisDim, qkv_buf.data());
        vis_apply_rope_and_attn(qkv_buf.data(), cos_tbl, sin_tbl, n_toks, attn_buf.data());
        run_linear_480c(rt, b.proj_w, b.proj_b, attn_buf.data(), n_toks, kVisDim, kVisDim, proj_buf.data());
        for (size_t i = 0; i < hidden.size(); ++i) {
            hidden[i] += proj_buf[i];
        }

        vis_layernorm(hidden.data(), b.norm2_w.data(), b.norm2_b.data(), n_toks, kVisDim, norm_buf.data());
        run_linear_480c(rt, b.fc1_w, b.fc1_b, norm_buf.data(), n_toks, kVisDim, kVisInter, mlp_buf.data());
        for (size_t i = 0; i < mlp_buf.size(); ++i) {
            mlp_buf[i] = gelu_pytorch_tanh(mlp_buf[i]);
        }
        run_linear_480c(rt, b.fc2_w, b.fc2_b, mlp_buf.data(), n_toks, kVisInter, kVisDim, proj_buf.data());
        for (size_t i = 0; i < hidden.size(); ++i) {
            hidden[i] += proj_buf[i];
        }
    }

    // 2x2 Spatial Merger: norm(1152) -> concat 4 patches [4608] -> fc1(4608->4608) -> GELU -> fc2(4608->2560)!
    vis_layernorm(hidden.data(), merger_norm_w.data(), merger_norm_b.data(), n_toks, kVisDim, norm_buf.data());
    constexpr uint32_t kMergeIn = kVisDim * kVisMerge * kVisMerge; // 4608
    std::vector<float> m1(size_t(n_merged) * kMergeIn);
    run_linear_480c(rt, merger_fc1_w, merger_fc1_b, norm_buf.data(), n_merged, kMergeIn, kMergeIn, m1.data());
    for (size_t i = 0; i < m1.size(); ++i) {
        m1[i] = gelu_pytorch_tanh(m1[i]);
    }
    std::vector<float> m2(size_t(n_merged) * kVisOutDim);
    run_linear_480c(rt, merger_fc2_w, merger_fc2_b, m1.data(), n_merged, kMergeIn, kVisOutDim, m2.data());

    out_bf16.resize(m2.size());
    for (size_t i = 0; i < m2.size(); ++i) {
        out_bf16[i] = q38_f32_to_bf16(m2[i]);
    }
    feature_cache[key] = out_bf16;
    if (out_f32) {
        *out_f32 = std::move(m2);
    }
}

static void ref_linear_bfp8(const TtqFile &ttq, const std::string &wname, const std::vector<float> &bias,
                            const float *x, uint32_t n_toks, uint32_t in_dim, uint32_t out_dim, float *y) {
    const auto &rec = ttq.require(wname);
    const auto *wbase = (const uint8_t *)ttq.data(rec);
    const uint32_t sb = in_dim * 17u;
    std::vector<float> wrow(in_dim);
    for (uint32_t o = 0u; o < out_dim; ++o) {
        const uint32_t s = o >> 4;
        const uint32_t r16 = o & 15u;
        q38wt::unpack_bfp8_strip_row(wbase + size_t(s) * sb, in_dim, r16, wrow.data());
        const float bv = bias[o];
        for (uint32_t t = 0u; t < n_toks; ++t) {
            const float *xp = x + size_t(t) * in_dim;
            double acc = double(bv);
            for (uint32_t k = 0u; k < in_dim; ++k) {
                acc += double(xp[k]) * double(wrow[k]);
            }
            y[size_t(t) * out_dim + o] = float(acc);
        }
    }
}

void vision_forward_ref_fp32(const TtqFile &ttq, const float *patches_f32, uint32_t grid_t, uint32_t grid_h,
                             uint32_t grid_w, std::vector<float> &out_f32) {
    const uint32_t n_toks = grid_t * grid_h * grid_w;
    const uint32_t n_merged = n_toks / (kVisMerge * kVisMerge);
    std::vector<float> pb, pos_emb;
    read_vec_f32(ttq, "model.visual.patch_embed.proj.bias", pb);
    read_vec_f32(ttq, "model.visual.pos_embed.weight", pos_emb);
    std::vector<float> hidden(size_t(n_toks) * kVisDim);
    ref_linear_bfp8(ttq, "model.visual.patch_embed.proj.weight", pb, patches_f32, n_toks, kVisPatchIn, kVisDim,
                    hidden.data());
    vis_add_pos_embed(pos_emb, grid_t, grid_h, grid_w, hidden.data());

    std::vector<float> cos_tbl, sin_tbl;
    vis_build_2d_rope(grid_t, grid_h, grid_w, cos_tbl, sin_tbl);

    std::vector<float> norm_buf(size_t(n_toks) * kVisDim), qkv_buf(size_t(n_toks) * 3u * kVisDim);
    std::vector<float> attn_buf(size_t(n_toks) * kVisDim), proj_buf(size_t(n_toks) * kVisDim);
    std::vector<float> mlp_buf(size_t(n_toks) * kVisInter);
    std::vector<float> nw, nb, qb, prb, f1b, f2b;

    for (uint32_t l = 0u; l < kVisDepth; ++l) {
        const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
        read_vec_f32(ttq, p + "norm1.weight", nw);
        read_vec_f32(ttq, p + "norm1.bias", nb);
        read_vec_f32(ttq, p + "attn.qkv.bias", qb);
        read_vec_f32(ttq, p + "attn.proj.bias", prb);
        vis_layernorm(hidden.data(), nw.data(), nb.data(), n_toks, kVisDim, norm_buf.data());
        ref_linear_bfp8(ttq, p + "attn.qkv.weight", qb, norm_buf.data(), n_toks, kVisDim, 3u * kVisDim, qkv_buf.data());
        vis_apply_rope_and_attn(qkv_buf.data(), cos_tbl, sin_tbl, n_toks, attn_buf.data());
        ref_linear_bfp8(ttq, p + "attn.proj.weight", prb, attn_buf.data(), n_toks, kVisDim, kVisDim, proj_buf.data());
        for (size_t i = 0; i < hidden.size(); ++i) {
            hidden[i] += proj_buf[i];
        }
        read_vec_f32(ttq, p + "norm2.weight", nw);
        read_vec_f32(ttq, p + "norm2.bias", nb);
        read_vec_f32(ttq, p + "mlp.linear_fc1.bias", f1b);
        read_vec_f32(ttq, p + "mlp.linear_fc2.bias", f2b);
        vis_layernorm(hidden.data(), nw.data(), nb.data(), n_toks, kVisDim, norm_buf.data());
        ref_linear_bfp8(ttq, p + "mlp.linear_fc1.weight", f1b, norm_buf.data(), n_toks, kVisDim, kVisInter,
                        mlp_buf.data());
        for (size_t i = 0; i < mlp_buf.size(); ++i) {
            mlp_buf[i] = gelu_pytorch_tanh(mlp_buf[i]);
        }
        ref_linear_bfp8(ttq, p + "mlp.linear_fc2.weight", f2b, mlp_buf.data(), n_toks, kVisInter, kVisDim,
                        proj_buf.data());
        for (size_t i = 0; i < hidden.size(); ++i) {
            hidden[i] += proj_buf[i];
        }
    }
    read_vec_f32(ttq, "model.visual.merger.norm.weight", nw);
    read_vec_f32(ttq, "model.visual.merger.norm.bias", nb);
    read_vec_f32(ttq, "model.visual.merger.linear_fc1.bias", f1b);
    read_vec_f32(ttq, "model.visual.merger.linear_fc2.bias", f2b);
    vis_layernorm(hidden.data(), nw.data(), nb.data(), n_toks, kVisDim, norm_buf.data());
    constexpr uint32_t kMergeIn = kVisDim * kVisMerge * kVisMerge;
    std::vector<float> m1(size_t(n_merged) * kMergeIn);
    ref_linear_bfp8(ttq, "model.visual.merger.linear_fc1.weight", f1b, norm_buf.data(), n_merged, kMergeIn, kMergeIn,
                    m1.data());
    for (size_t i = 0; i < m1.size(); ++i) {
        m1[i] = gelu_pytorch_tanh(m1[i]);
    }
    out_f32.resize(size_t(n_merged) * kVisOutDim);
    ref_linear_bfp8(ttq, "model.visual.merger.linear_fc2.weight", f2b, m1.data(), n_merged, kMergeIn, kVisOutDim,
                    out_f32.data());
}

double compute_pcc(const float *a, const float *b, size_t n) {
    double ma = 0.0, mb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        ma += double(a[i]);
        mb += double(b[i]);
    }
    ma /= double(n);
    mb /= double(n);
    double num = 0.0, da = 0.0, db = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double xa = double(a[i]) - ma;
        const double xb = double(b[i]) - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    return (da > 0.0 && db > 0.0) ? (num / std::sqrt(da * db)) : 0.0;
}

bool run_qwen38_vision_check(TtFirmwareBackend backend, const char *sim_path, const char *model_dir) {
    const std::string vis_path = std::string(model_dir) + "/vision-bfp8.ttq";
    q38rt::Qwen38Runtime rt;
    rt.open(backend, sim_path, 4u, q38dev::brisc_qwen38_program, q38dev::brisc_qwen38_program_size);

    const auto tl0 = std::chrono::steady_clock::now();
    VisionTower vt;
    vt.load(rt, vis_path);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
    std::printf("Loaded 27-layer Vision Tower onto 4 chips in %.1f ms (DRAM used: %u MiB/chip)\n", load_ms,
                rt.dram_used_mb());

    // Deterministic synthetic 128x128 RGB image (grid 1x8x8 = 64 patches -> 16 merged visual tokens of dim 2560)!
    constexpr uint32_t gT = 1u, gH = 8u, gW = 8u;
    std::vector<float> patches(size_t(gT * gH * gW) * kVisPatchIn);
    for (size_t i = 0; i < patches.size(); ++i) {
        patches[i] = std::sin(float(i) * 0.013f) * 0.5f;
    }

    std::vector<uint16_t> dev_bf16;
    std::vector<float> dev_f32;
    const auto te0 = std::chrono::steady_clock::now();
    vt.encode_patches(rt, patches.data(), gT, gH, gW, dev_bf16, &dev_f32);
    const double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();

    // Verify feature cache hit!
    std::vector<uint16_t> cached_bf16;
    const auto tc0 = std::chrono::steady_clock::now();
    vt.encode_patches(rt, patches.data(), gT, gH, gW, cached_bf16, nullptr);
    const double cache_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

    TtqFile ttq(vis_path.c_str());
    std::vector<float> ref_f32;
    vision_forward_ref_fp32(ttq, patches.data(), gT, gH, gW, ref_f32);

    const double pcc = compute_pcc(dev_f32.data(), ref_f32.data(), ref_f32.size());
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref_f32.size(); ++i) {
        const float d = std::fabs(dev_f32[i] - ref_f32[i]);
        if (d > max_diff) {
            max_diff = d;
        }
    }
    const bool cache_ok = (cached_bf16 == dev_bf16);
    const bool ok = (pcc >= 0.998) && cache_ok;
    std::printf("%s [vision-480c-27L]: grid=%ux%ux%u (64 patches -> 16 vis toks x 2560) | PCC=%.6f (gate>=0.998) | "
                "max_diff=%.4f | encode=%.1f ms | cache_hit=%.3f ms (%s)\n",
                ok ? "PASS" : "FAIL", gT, gH, gW, pcc, max_diff, enc_ms, cache_ms, cache_ok ? "EXACT" : "MISMATCH");
    return ok;
}

} // namespace q38vis
