// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Bit-exact P1/P2 checks for QSA sparse attention (gated at pos=4098!) and TP4 MoE.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "qwen38_check_ops.h"
#include "qwen38_fw.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "qwen38_runtime.h"

namespace {

using namespace q38chk;
using namespace q38proxy;
using namespace q38rt;

bool want_check(const char *only, const char *name) {
    return !only || std::strcmp(only, name) == 0;
}

struct ProxyQsaPartial {
    float m[TT_Q38_QSA_Q_HEADS];
    float l[TT_Q38_QSA_Q_HEADS];
    float o[TT_Q38_QSA_Q_HEADS][TT_Q38_QSA_HEAD_DIM];
};

void proxy_qsa_norm_rope(float *vec, const uint16_t *nw, uint32_t dim, const float *rope_cs) {
    float sq = 0.0f;
    for (uint32_t d = 0u; d < dim; ++d) {
        sq += vec[d] * vec[d];
    }
    const float ir = q38_rsqrtf(sq * (1.0f / float(dim)) + 1e-6f);
    for (uint32_t d = 0u; d < dim; ++d) {
        vec[d] = q38_bf16_to_f32(q38_f32_to_bf16(vec[d] * ir * (1.0f + q38_bf16_to_f32(nw[d]))));
    }
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float c = rope_cs[i];
        const float s = rope_cs[32u + i];
        const float x0 = vec[i];
        const float x1 = vec[32u + i];
        vec[i] = x0 * c - x1 * s;
        vec[32u + i] = x1 * c + x0 * s;
    }
}

void proxy_online_add(ProxyQsaPartial &part, const float q[6][256], const float *kt, const float *vt) {
    for (uint32_t h = 0u; h < 6u; ++h) {
        float dot = 0.0f;
        for (uint32_t d = 0u; d < 256u; ++d) {
            dot += q[h][d] * kt[d];
        }
        const float s = dot * 0.0625f;
        if (part.l[h] == 0.0f) {
            part.m[h] = s;
            part.l[h] = 1.0f;
            for (uint32_t d = 0u; d < 256u; ++d) {
                part.o[h][d] = vt[d];
            }
        } else if (s > part.m[h]) {
            const float sc = q38_expf(part.m[h] - s);
            part.m[h] = s;
            part.l[h] = part.l[h] * sc + 1.0f;
            for (uint32_t d = 0u; d < 256u; ++d) {
                part.o[h][d] = part.o[h][d] * sc + vt[d];
            }
        } else {
            const float w = q38_expf(s - part.m[h]);
            part.l[h] = part.l[h] + w;
            for (uint32_t d = 0u; d < 256u; ++d) {
                part.o[h][d] = part.o[h][d] + w * vt[d];
            }
        }
    }
}

void proxy_merge(ProxyQsaPartial &dst, const ProxyQsaPartial &src) {
    for (uint32_t h = 0u; h < 6u; ++h) {
        if (src.l[h] == 0.0f) {
            continue;
        }
        if (dst.l[h] == 0.0f) {
            dst.m[h] = src.m[h];
            dst.l[h] = src.l[h];
            for (uint32_t d = 0u; d < 256u; ++d) {
                dst.o[h][d] = src.o[h][d];
            }
            continue;
        }
        if (src.m[h] > dst.m[h]) {
            const float sc = q38_expf(dst.m[h] - src.m[h]);
            dst.m[h] = src.m[h];
            dst.l[h] = dst.l[h] * sc + src.l[h];
            for (uint32_t d = 0u; d < 256u; ++d) {
                dst.o[h][d] = dst.o[h][d] * sc + src.o[h][d];
            }
        } else {
            const float sc = q38_expf(src.m[h] - dst.m[h]);
            dst.l[h] = dst.l[h] + src.l[h] * sc;
            for (uint32_t d = 0u; d < 256u; ++d) {
                dst.o[h][d] = dst.o[h][d] + src.o[h][d] * sc;
            }
        }
    }
}

// 4. QSA Sparse Attention + Indexer gated at pos=4098 (1024 complete blocks -> top-512 + 3-tok tail!).
bool check_qsa4096(Qwen38Runtime &rt, std::vector<Qwen38LayerDesc> &layers, Qwen38GlobalDesc &gd, Qwen38PleDesc &ple) {
    SplitRng rng(4004ull);
    const size_t nc = rt.num_chips();
    const uint32_t sub_cnt = rt.num_workers() / TT_Q38_DRAM_CHANNELS;
    constexpr uint32_t kPos = 4098u; // 4099 visible = 1024 complete blocks (>512!) + 3-tok tail!
    constexpr uint32_t kNumBlks = 1024u;
    const uint32_t rows = 1u;

    const auto rope = make_rope_table(4112u);
    const auto x_in = make_synth_bf16(rng, TT_Q38_DIM, 0.5f);
    std::vector<uint16_t> x_tiled;
    pack_tiled_bf16(x_in.data(), rows, TT_Q38_DIM, x_tiled);

    std::vector<std::vector<uint8_t>> m0s(nc), m1s(nc), m2s(nc), m3s(nc), m4s(nc);
    std::vector<const uint8_t *> m0p(nc), m1p(nc), m2p(nc), m3p(nc), m4p(nc);
    std::vector<uint16_t> qn_w = make_synth_bf16(rng, 256u, 0.2f);
    std::vector<uint16_t> kn_w = make_synth_bf16(rng, 256u, 0.2f);
    std::vector<uint16_t> iqn_w = make_synth_bf16(rng, 128u, 0.2f);
    std::vector<uint16_t> ikn_w = make_synth_bf16(rng, 128u, 0.2f);

    // Pre-populate 1024 complete BFP8 KV blocks + 1024 compressed index block keys + 2 pre-existing tail toks (0,1).
    const uint32_t blks_per_ch = kNumBlks / 8u;
    const uint32_t p0_addr = rt.alloc_dram_ch0(1536u);
    const uint32_t kv_addr = rt.alloc_dram_all_ch(blks_per_ch * TT_Q38_KV_BFP8_BLK_BYTES);
    const uint32_t ik_addr = rt.alloc_dram_all_ch(blks_per_ch * 256u);
    const uint32_t tail_addr = rt.alloc_dram_ch0(10240u);

    std::vector<std::vector<uint8_t>> all_kv(nc, std::vector<uint8_t>(kNumBlks * TT_Q38_KV_BFP8_BLK_BYTES, 0u));
    std::vector<uint16_t> all_ik(kNumBlks * 128u, 0u);
    for (uint32_t b = 0u; b < kNumBlks; ++b) {
        // Give odd/selected blocks varied magnitudes so top-512 selection is strictly nontrivial.
        const float sc = ((b % 3u) == 0u) ? 0.6f : 0.15f;
        for (uint32_t d = 0u; d < 128u; ++d) {
            all_ik[b * 128u + d] = rng.next_bf16(sc);
        }
    }
    struct TailBuf {
        float k[4][256];
        float v[4][256];
        float idx_k[4][128];
    };
    std::vector<TailBuf> tails(nc);
    for (size_t c = 0; c < nc; ++c) {
        std::memset(&tails[c], 0, sizeof(TailBuf));
        for (uint32_t t = 0u; t < 2u; ++t) {
            for (uint32_t d = 0u; d < 256u; ++d) {
                tails[c].k[t][d] = rng.next_f32(0.3f);
                tails[c].v[t][d] = rng.next_f32(0.3f);
            }
            for (uint32_t d = 0u; d < 128u; ++d) {
                tails[c].idx_k[t][d] = rng.next_f32(0.3f);
            }
        }
        for (uint32_t b = 0u; b < kNumBlks; ++b) {
            float tk[4 * 256], tv[4 * 256];
            for (uint32_t i = 0u; i < 1024u; ++i) {
                tk[i] = rng.next_f32(0.25f);
                tv[i] = rng.next_f32(0.25f);
            }
            uint8_t *dst = all_kv[c].data() + size_t(b) * TT_Q38_KV_BFP8_BLK_BYTES;
            q38_pack_kv4_bfp8_half(tk, dst);
            q38_pack_kv4_bfp8_half(tv, dst + TT_Q38_KV_BFP8_HALF_BYTES);
        }
        m0s[c] = make_synth_strips(rng, 96u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.06f);
        m1s[c] = make_synth_strips(rng, 96u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.06f);
        m2s[c] = make_synth_strips(rng, 32u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.06f);
        m3s[c] = make_synth_strips(rng, 160u, TT_Q38_QSA_Q_DIM, TT_Q38_WFMT_BFP8, 0.06f);
        m4s[c] = (c == 0u) ? make_synth_strips(rng, 40u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.06f) : m4s[0];
        m0p[c] = m0s[c].data();
        m1p[c] = m1s[c].data();
        m2p[c] = m2s[c].data();
        m3p[c] = m3s[c].data();
        m4p[c] = m4s[c].data();

        uint8_t p0[1536]{};
        std::memcpy(p0, qn_w.data(), 512u);
        std::memcpy(p0 + 512u, kn_w.data(), 512u);
        std::memcpy(p0 + 1024u, iqn_w.data(), 256u);
        std::memcpy(p0 + 1280u, ikn_w.data(), 256u);
        rt.session().write_dram(c, 0u, p0_addr, p0, sizeof(p0));
        rt.session().write_dram(c, 0u, tail_addr, &tails[c], sizeof(TailBuf));
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::vector<uint8_t> ch_kv(blks_per_ch * TT_Q38_KV_BFP8_BLK_BYTES);
            std::vector<uint16_t> ch_ik(blks_per_ch * 128u);
            for (uint32_t lb = 0u; lb < blks_per_ch; ++lb) {
                const uint32_t b = lb * 8u + ch;
                std::memcpy(ch_kv.data() + lb * TT_Q38_KV_BFP8_BLK_BYTES,
                            all_kv[c].data() + b * TT_Q38_KV_BFP8_BLK_BYTES, TT_Q38_KV_BFP8_BLK_BYTES);
                std::memcpy(ch_ik.data() + lb * 128u, all_ik.data() + b * 128u, 256u);
            }
            rt.session().write_dram(c, ch, kv_addr, ch_kv.data(), ch_kv.size());
            rt.session().write_dram(c, ch, ik_addr, ch_ik.data(), ch_ik.size() * 2u);
        }
        rt.session().write_l1(c, rt.coord_noc(c), TT_Q38_L1_X_ACT_ADDR, x_tiled.data(), x_tiled.size() * 2u);
    }

    layers[3].is_qsa = 1u;
    layers[3].m0 = rt.upload_mat_strips(TT_Q38_DIM, 96u, TT_Q38_WFMT_BFP8, m0p);
    layers[3].m1 = rt.upload_mat_strips(TT_Q38_DIM, 96u, TT_Q38_WFMT_BFP8, m1p);
    layers[3].m2 = rt.upload_mat_strips(TT_Q38_DIM, 32u, TT_Q38_WFMT_BFP8, m2p);
    layers[3].m3 = rt.upload_mat_strips(TT_Q38_QSA_Q_DIM, 160u, TT_Q38_WFMT_BFP8, m3p);
    layers[3].m4 = rt.upload_mat_strips(TT_Q38_DIM, 40u, TT_Q38_WFMT_BFP8, m4p);
    layers[3].param0_addr = p0_addr;
    layers[3].state_addr = kv_addr;
    layers[3].aux_state_addr = tail_addr;
    layers[3].idx_k_blocks_addr = ik_addr;
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
    }

    Qwen38Cmd cmd{};
    cmd.op = TT_Q38_OP_QSA_TEST;
    cmd.rows = rows;
    cmd.layer_start = 3u;
    cmd.test_pos_override = kPos;
    cmd.flags = TT_Q38_FLAG_RELOAD_DESC;
    std::vector<Qwen38Status> st;
    rt.run_cmd(cmd, st);

    bool ok = true;
    for (size_t c = 0; c < nc; ++c) {
        if (st[c].qsa_selected_blocks != TT_Q38_IDX_TOP_BLOCKS) {
            std::printf("FAIL [qsa4096:chip%zu]: selected_blocks=%u != 512\n", c, st[c].qsa_selected_blocks);
            ok = false;
        }
    }

    // Host bit-exact proxy of `run_qsa_core` at pos=4098!
    std::vector<std::vector<float>> out_parts(nc);
    for (size_t c = 0; c < nc; ++c) {
        std::vector<float> qf, gf, kvf, iqf;
        proxy_matmul(m0s[c].data(), 96u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, x_in.data(), 1u, qf);
        proxy_matmul(m1s[c].data(), 96u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, x_in.data(), 1u, gf);
        proxy_matmul(m2s[c].data(), 32u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, x_in.data(), 1u, kvf);
        proxy_matmul(m4s[c].data(), 40u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, x_in.data(), 1u, iqf);

        float qh[6][256];
        for (uint32_t h = 0u; h < 6u; ++h) {
            for (uint32_t d = 0u; d < 256u; ++d) {
                qh[h][d] = q38_bf16_to_f32(pack_f32_to_bf16_bh(qf[h * 256u + d]));
            }
            proxy_qsa_norm_rope(qh[h], qn_w.data(), 256u, rope.data() + kPos * 64u);
        }
        float idx_q[4][128];
        for (uint32_t h = 0u; h < 4u; ++h) {
            for (uint32_t d = 0u; d < 128u; ++d) {
                idx_q[h][d] = q38_bf16_to_f32(pack_f32_to_bf16_bh(iqf[h * 128u + d]));
            }
            proxy_qsa_norm_rope(idx_q[h], iqn_w.data(), 128u, rope.data() + kPos * 64u);
        }
        for (uint32_t d = 0u; d < 256u; ++d) {
            tails[c].k[2][d] = q38_bf16_to_f32(pack_f32_to_bf16_bh(kvf[d]));
            tails[c].v[2][d] = q38_bf16_to_f32(pack_f32_to_bf16_bh(kvf[256u + d]));
        }
        proxy_qsa_norm_rope(tails[c].k[2], kn_w.data(), 256u, rope.data() + kPos * 64u);

        // Exact top-512 block selection matching indexer!
        std::vector<std::pair<float, uint32_t>> scores(kNumBlks);
        for (uint32_t b = 0u; b < kNumBlks; ++b) {
            float total = 0.0f;
            for (uint32_t h = 0u; h < 4u; ++h) {
                float dot = 0.0f;
                for (uint32_t d = 0u; d < 128u; ++d) {
                    dot += idx_q[h][d] * q38_bf16_to_f32(all_ik[b * 128u + d]);
                }
                if (dot > 0.0f) {
                    total += dot;
                }
            }
            scores[b] = {total * 0.08838834764831845f, b};
        }
        std::partial_sort(scores.begin(), scores.begin() + 512u, scores.end(), [](auto a, auto b) {
            return (a.first > b.first) || (a.first == b.first && a.second < b.second);
        });
        std::vector<uint32_t> sel(512u);
        for (uint32_t i = 0u; i < 512u; ++i) {
            sel[i] = scores[i].second;
        }
        std::sort(sel.begin(), sel.end());

        // Exact deterministic channel-major merge order (ch=0..7, sub=0..sub_cnt-1) matching `run_qsa_core`!
        ProxyQsaPartial glob{};
        for (uint32_t h = 0u; h < 6u; ++h) {
            glob.m[h] = -1e30f;
            glob.l[h] = 0.0f;
            std::memset(glob.o[h], 0, 256u * sizeof(float));
        }
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::vector<ProxyQsaPartial> sub_p(sub_cnt);
            for (uint32_t sub = 0u; sub < sub_cnt; ++sub) {
                for (uint32_t h = 0u; h < 6u; ++h) {
                    sub_p[sub].m[h] = -1e30f;
                    sub_p[sub].l[h] = 0.0f;
                    std::memset(sub_p[sub].o[h], 0, 256u * sizeof(float));
                }
            }
            uint32_t seen = 0u;
            for (uint32_t blk : sel) {
                if ((blk & 7u) != ch) {
                    continue;
                }
                const uint32_t sub = (seen++) % sub_cnt;
                float kb[1024], vb[1024];
                const uint8_t *raw = all_kv[c].data() + size_t(blk) * TT_Q38_KV_BFP8_BLK_BYTES;
                q38_unpack_kv4_bfp8_half(raw, kb);
                q38_unpack_kv4_bfp8_half(raw + TT_Q38_KV_BFP8_HALF_BYTES, vb);
                for (uint32_t t = 0u; t < 4u; ++t) {
                    proxy_online_add(sub_p[sub], qh, kb + t * 256u, vb + t * 256u);
                }
            }
            if (ch == 0u) {
                for (uint32_t t = 0u; t < 3u; ++t) {
                    proxy_online_add(sub_p[0], qh, tails[c].k[t], tails[c].v[t]);
                }
            }
            for (uint32_t sub = 0u; sub < sub_cnt; ++sub) {
                proxy_merge(glob, sub_p[sub]);
            }
        }
        std::vector<uint16_t> ao(TT_Q38_QSA_Q_DIM, 0u);
        for (uint32_t h = 0u; h < 6u; ++h) {
            const float inv_l = (glob.l[h] > 0.0f) ? q38_recipf(glob.l[h]) : 0.0f;
            for (uint32_t d = 0u; d < 256u; ++d) {
                const float g = q38_bf16_to_f32(pack_f32_to_bf16_bh(gf[h * 256u + d]));
                ao[h * 256u + d] = q38_f32_to_bf16(glob.o[h][d] * inv_l * q38_sigmoid(g));
            }
        }
        proxy_matmul(m3s[c].data(), 160u, TT_Q38_QSA_Q_DIM, TT_Q38_WFMT_BFP8, ao.data(), 1u, out_parts[c]);
    }
    std::vector<uint16_t> exp_out(TT_Q38_DIM, 0u);
    for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
        float acc = 0.0f;
        for (size_t c = 0; c < nc; ++c) {
            acc += out_parts[c][i];
        }
        exp_out[i] = q38_f32_to_bf16(acc);
    }
    for (size_t c = 0; c < nc; ++c) {
        std::vector<uint16_t> raw(160u * 128u), got;
        rt.session().read_l1(c, rt.coord_noc(c), TT_Q38_L1_X_ACT_ADDR, raw.data(), raw.size() * 2u);
        unpack_tiled_bf16(raw.data(), 1u, TT_Q38_DIM, got);
        if (!check_bf16_exact(("qsa4096:chip" + std::to_string(c)).c_str(), got.data(), exp_out.data(),
                              exp_out.size())) {
            ok = false;
        }
    }
    return ok;
}

// 5. Unified TP4 MoE (BF16 router + BFP8 shared expert + 10 routed BFP4 experts with zero-pad pair striping!).
bool check_moe(Qwen38Runtime &rt, std::vector<Qwen38LayerDesc> &layers, Qwen38GlobalDesc &gd, Qwen38PleDesc &ple) {
    SplitRng rng(5005ull);
    const size_t nc = rt.num_chips();
    const uint32_t rows = 1u;

    const auto x_in = make_synth_bf16(rng, TT_Q38_DIM, 0.4f);
    std::vector<uint16_t> x_tiled;
    pack_tiled_bf16(x_in.data(), rows, TT_Q38_DIM, x_tiled);

    // Replicated BF16 router (512 x 2560 = 32 strips) + shared_expert_gate (2560 BF16).
    const auto router_s = make_synth_strips(rng, 32u, TT_Q38_DIM, TT_Q38_WFMT_BF16, 0.08f);
    const auto sg_w = make_synth_bf16(rng, TT_Q38_DIM, 0.05f);
    std::vector<const uint8_t *> rp(nc, router_s.data());

    // Exact monotonic top-10 on raw logits + 10-expf renorm (matches `run_moe_core` bit-for-bit!).
    std::vector<float> rlog;
    proxy_matmul(router_s.data(), 32u, TT_Q38_DIM, TT_Q38_WFMT_BF16, x_in.data(), 1u, rlog);
    float top_v[10];
    uint32_t top_e[10]{};
    float top_w[10]{};
    for (uint32_t k = 0u; k < 10u; ++k) {
        top_v[k] = -1e30f;
    }
    for (uint32_t e = 0u; e < 512u; ++e) {
        const float v = rlog[e];
        if (v > top_v[9]) {
            uint32_t pos = 9u;
            while (pos > 0u && v > top_v[pos - 1u]) {
                top_v[pos] = top_v[pos - 1u];
                top_e[pos] = top_e[pos - 1u];
                --pos;
            }
            top_v[pos] = v;
            top_e[pos] = e;
        }
    }
    const float max_l = top_v[0];
    float top_sum = 0.0f;
    for (uint32_t k = 0u; k < 10u; ++k) {
        top_w[k] = q38_expf(top_v[k] - max_l);
        top_sum += top_w[k];
    }
    const float inv_top = q38_recipf(top_sum);
    for (uint32_t k = 0u; k < 10u; ++k) {
        top_w[k] = top_w[k] * inv_top;
    }

    const uint32_t sg_addr = rt.alloc_dram_ch0(TT_Q38_DIM * 2u);
    constexpr uint32_t kGuSb = TT_Q38_DIM * 9u;
    constexpr uint32_t kDnRawSb = TT_Q38_MOE_INTER_CHIP * 9u;
    constexpr uint32_t kDnSb = (kDnRawSb + 63u) & ~63u; // 1472 B (64B DRAM-aligned)
    const uint32_t gu_dram = rt.alloc_dram_all_ch(256u * 5u * kGuSb);
    const uint32_t dn_dram = rt.alloc_dram_all_ch(512u * 20u * kDnSb);

    std::vector<std::vector<uint8_t>> sh_gu(nc), sh_dn(nc);
    std::vector<const uint8_t *> sh_gup(nc), sh_dnp(nc);
    std::vector<std::array<std::vector<uint8_t>, 10>> exp_gu(nc), exp_dn(nc);

    // Zero-init full 512-expert MoE DRAM arenas so subsequent composed tests (mtp, stack2, stack48)
    // routing to other experts never read uninitialized silicon GDDR6 garbage (NaN/Inf).
    {
        const std::vector<uint8_t> z_gu(256u * 5u * kGuSb, 0u);
        const std::vector<uint8_t> z_dn(512u * 20u * kDnSb, 0u);
        for (size_t c = 0; c < nc; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                rt.session().write_dram(c, ch, gu_dram, z_gu.data(), z_gu.size());
                rt.session().write_dram(c, ch, dn_dram, z_dn.data(), z_dn.size());
            }
        }
    }

    for (size_t c = 0; c < nc; ++c) {
        sh_gu[c] = make_synth_strips(rng, 20u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, 0.06f);
        sh_dn[c] = make_synth_strips(rng, 160u, TT_Q38_MOE_INTER_CHIP, TT_Q38_WFMT_BFP8, 0.06f);
        sh_gup[c] = sh_gu[c].data();
        sh_dnp[c] = sh_dn[c].data();
        rt.session().write_dram(c, 0u, sg_addr, sg_w.data(), sg_w.size() * 2u);
        for (uint32_t k = 0u; k < 10u; ++k) {
            const uint32_t e = top_e[k];
            exp_gu[c][k] = make_synth_strips(rng, 20u, TT_Q38_DIM, TT_Q38_WFMT_BFP4, 0.08f);
            exp_dn[c][k] = make_synth_strips(rng, 160u, TT_Q38_MOE_INTER_CHIP, TT_Q38_WFMT_BFP4, 0.08f);
            const uint32_t pair = e >> 1;
            const uint32_t half_s = (e & 1u) * 20u;
            for (uint32_t s = 0u; s < 20u; ++s) {
                const uint32_t gs = half_s + s;
                rt.session().write_dram(c, gs & 7u, gu_dram + (pair * 5u + (gs >> 3)) * kGuSb,
                                        exp_gu[c][k].data() + s * kGuSb, kGuSb);
            }
            std::vector<uint8_t> dn_pad(kDnSb, 0u);
            for (uint32_t s = 0u; s < 160u; ++s) {
                std::memcpy(dn_pad.data(), exp_dn[c][k].data() + s * kDnRawSb, kDnRawSb);
                rt.session().write_dram(c, s & 7u, dn_dram + (e * 20u + (s >> 3)) * kDnSb, dn_pad.data(), kDnSb);
            }
        }
        rt.session().write_l1(c, rt.coord_noc(c), TT_Q38_L1_X_ACT_ADDR, x_tiled.data(), x_tiled.size() * 2u);
    }

    layers[0].router_mat = rt.upload_mat_strips(TT_Q38_DIM, 32u, TT_Q38_WFMT_BF16, rp);
    layers[0].shared_gate_w_addr = sg_addr;
    layers[0].sh_gate_up = rt.upload_mat_strips(TT_Q38_DIM, 20u, TT_Q38_WFMT_BFP8, sh_gup);
    layers[0].sh_down = rt.upload_mat_strips(TT_Q38_MOE_INTER_CHIP, 160u, TT_Q38_WFMT_BFP8, sh_dnp);
    layers[0].moe_gu_dram_addr = gu_dram;
    layers[0].moe_down_dram_addr = dn_dram;
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
    }

    Qwen38Cmd cmd{};
    cmd.op = TT_Q38_OP_MOE_TEST;
    cmd.rows = rows;
    cmd.layer_start = 0u;
    cmd.flags = TT_Q38_FLAG_RELOAD_DESC;
    std::vector<Qwen38Status> st;
    rt.run_cmd(cmd, st);

    bool ok = true;
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t k = 0u; k < 10u; ++k) {
            if (st[c].moe_top_experts[k] != top_e[k]) {
                std::printf("FAIL [moe-router:chip%zu]: slot %u got=%u exp=%u\n", c, k, st[c].moe_top_experts[k],
                            top_e[k]);
                ok = false;
            }
        }
    }

    float sg_dot = 0.0f;
    for (uint32_t w = 0u; w < rt.num_workers(); ++w) {
        uint32_t s0 = 0u, s1 = 0u;
        q38_strip_range(160u, w, rt.num_workers(), s0, s1);
        float loc = 0.0f;
        for (uint32_t s = s0; s < s1; ++s) {
            for (uint32_t l = 0u; l < 16u; ++l) {
                const uint32_t idx = s * 16u + l;
                loc += q38_bf16_to_f32(x_in[idx]) * q38_bf16_to_f32(sg_w[idx]);
            }
        }
        sg_dot += loc;
    }
    const float sh_gate = q38_sigmoid(sg_dot);

    std::vector<std::vector<float>> chip_tot(nc, std::vector<float>(TT_Q38_DIM, 0.0f));
    for (size_t c = 0; c < nc; ++c) {
        std::vector<float> sgu, sdn;
        proxy_matmul(sh_gu[c].data(), 20u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, x_in.data(), 1u, sgu);
        std::vector<uint16_t> sh_h(160u);
        for (uint32_t i = 0u; i < 160u; ++i) {
            sh_h[i] = q38_f32_to_bf16(q38_silu(sgu[i]) * sgu[160u + i] * sh_gate);
        }
        proxy_matmul(sh_dn[c].data(), 160u, 160u, TT_Q38_WFMT_BFP8, sh_h.data(), 1u, sdn);

        std::vector<float> rt_acc(TT_Q38_DIM, 0.0f);
        for (uint32_t k = 0u; k < 10u; ++k) {
            std::vector<float> gu, dn;
            proxy_matmul(exp_gu[c][k].data(), 20u, TT_Q38_DIM, TT_Q38_WFMT_BFP4, x_in.data(), 1u, gu);
            std::vector<uint16_t> eh(160u);
            for (uint32_t i = 0u; i < 160u; ++i) {
                eh[i] = q38_f32_to_bf16(q38_silu(gu[i]) * gu[160u + i]);
            }
            proxy_matmul(exp_dn[c][k].data(), 160u, 160u, TT_Q38_WFMT_BFP4, eh.data(), 1u, dn);
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                rt_acc[i] += top_w[k] * dn[i];
            }
        }
        for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
            chip_tot[c][i] = sdn[i] + rt_acc[i];
        }
    }
    std::vector<uint16_t> exp_out(TT_Q38_DIM, 0u);
    for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
        float acc = 0.0f;
        for (size_t c = 0; c < nc; ++c) {
            acc += chip_tot[c][i];
        }
        exp_out[i] = q38_f32_to_bf16(acc);
    }
    for (size_t c = 0; c < nc; ++c) {
        std::vector<uint16_t> raw(160u * 128u), got;
        rt.session().read_l1(c, rt.coord_noc(c), TT_Q38_L1_X_ACT_ADDR, raw.data(), raw.size() * 2u);
        unpack_tiled_bf16(raw.data(), 1u, TT_Q38_DIM, got);
        if (!check_bf16_exact(("moe:chip" + std::to_string(c)).c_str(), got.data(), exp_out.data(), exp_out.size())) {
            ok = false;
        }
    }
    return ok;
}

} // namespace

bool run_qwen38_check_p3(Qwen38Runtime &rt, std::vector<Qwen38LayerDesc> &layers, Qwen38GlobalDesc &gd,
                         Qwen38PleDesc &ple, const char *only);

bool run_qwen38_check_p2(Qwen38Runtime &rt, std::vector<Qwen38LayerDesc> &layers, Qwen38GlobalDesc &gd,
                         Qwen38PleDesc &ple, const char *only) {
    bool ok = true;
    if (want_check(only, "qsa4096")) {
        ok &= check_qsa4096(rt, layers, gd, ple);
    }
    if (want_check(only, "moe")) {
        ok &= check_moe(rt, layers, gd, ple);
    }
    ok &= run_qwen38_check_p3(rt, layers, gd, ple, only);
    return ok;
}
