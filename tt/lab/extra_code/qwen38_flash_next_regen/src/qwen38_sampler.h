// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Production Top-32 + full-vocab-LSE logit sampler supporting temperature, top_k, top_p (nucleus),
// min_p (vLLM order: penalties -> temperature -> top_k -> top_p -> min_p -> multinomial),
// presence/frequency/repetition penalties, deterministic per-user PRNG, and exact Leviathan/Chen
// lossless speculative rejection sampling with residual resampling!
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "qwen38_fw.h"

namespace q38 {

struct SamplerParams {
    float temperature = 0.0f; // <= 0 => exact greedy argmax
    int top_k = 32;           // <= 0 => full vocab (uses device LSE when available)
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    uint64_t seed = 42u;

    bool is_greedy_exact() const {
        return temperature <= 0.0f && presence_penalty == 0.0f && repetition_penalty == 1.0f &&
               frequency_penalty == 0.0f;
    }
    bool uses_device_penalties() const {
        return presence_penalty != 0.0f || (repetition_penalty != 1.0f && repetition_penalty > 0.0f);
    }
    bool needs_full_vocab_lse() const {
        return temperature > 0.0f && (top_k <= 0 || top_k > 32);
    }
};

struct LsePair {
    bool valid = false;
    float m = -1e30f;
    float s = 0.0f;
};

struct FilteredDist {
    int n = 0;
    int32_t tokens[32]{};
    float probs[32]{};

    float prob_of(int32_t tok) const {
        for (int i = 0; i < n; ++i) {
            if (tokens[i] == tok) {
                return probs[i];
            }
        }
        return 0.0f;
    }
};

struct TokenSampler {
    SamplerParams params;
    uint64_t rng_state = 42u;
    std::unordered_map<int32_t, uint32_t> seen_counts;
    std::unordered_map<int32_t, bool> prompt_seen;

    explicit TokenSampler(const SamplerParams &p = {})
        : params(p), rng_state(p.seed ? p.seed : 0x9E3779B97F4A7C15ULL) {}

    void observe_prompt(int32_t tok) {
        if (tok >= 0 && tok < int32_t(TT_Q38_VOCAB)) {
            prompt_seen[tok] = true;
        }
    }

    void observe(int32_t tok) {
        if (tok >= 0 && tok < int32_t(TT_Q38_VOCAB)) {
            ++seen_counts[tok];
        }
    }

    void reset(uint64_t new_seed = 0u) {
        seen_counts.clear();
        prompt_seen.clear();
        if (new_seed != 0u) {
            rng_state = new_seed;
        }
    }

    float next_u01() {
        uint64_t x = (rng_state += 0x9E3779B97F4A7C15ULL);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
        return float((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    }

    // Build exact filtered probability distribution in vLLM order:
    //   penalties -> temperature -> top_k -> top_p -> min_p -> renormalize.
    // When `device_penalties_applied` is true, device has already applied exact full-vocab
    // presence_penalty & repetition_penalty (including speculative prefix); host applies only
    // frequency_penalty if non-zero.
    FilteredDist build_dist(const Qwen38Top32 &top32, const LsePair &lse = {}, bool dev_pres_applied = false,
                            const int32_t *spec_prefix = nullptr, int spec_len = 0,
                            int dev_rep_override = -1) const {
        const bool dev_rep_applied = (dev_rep_override >= 0) ? (dev_rep_override != 0) : dev_pres_applied;
        struct Cand {
            int32_t tok;
            float logit;
        };
        Cand cands[32];
        int n = 0;
        for (int i = 0; i < 32; ++i) {
            const int32_t tk = top32.tokens[i];
            if (tk < 0 || tk >= int32_t(TT_Q38_VOCAB) || top32.logits[i] <= -1e29f) {
                continue;
            }
            float l = top32.logits[i];
            uint32_t gen_cnt = 0u;
            bool in_ctx = false;
            if (!dev_pres_applied || !dev_rep_applied || params.frequency_penalty != 0.0f) {
                const auto it = seen_counts.find(tk);
                gen_cnt = (it != seen_counts.end()) ? it->second : 0u;
                for (int j = 0; j < spec_len; ++j) {
                    if (spec_prefix[j] == tk) {
                        ++gen_cnt;
                    }
                }
                in_ctx = gen_cnt > 0u || prompt_seen.find(tk) != prompt_seen.end();
            }
            if (!dev_rep_applied) {
                if (in_ctx && params.repetition_penalty != 1.0f && params.repetition_penalty > 0.0f) {
                    l = (l > 0.0f) ? (l / params.repetition_penalty) : (l * params.repetition_penalty);
                }
            }
            if (!dev_pres_applied) {
                if (gen_cnt > 0u && params.presence_penalty != 0.0f) {
                    l -= params.presence_penalty;
                }
            }
            if (gen_cnt > 0u && params.frequency_penalty != 0.0f) {
                l -= params.frequency_penalty * float(gen_cnt);
            }
            cands[n++] = {tk, l};
        }
        FilteredDist out{};
        if (n == 0) {
            out.n = 1;
            const int32_t fb = top32.tokens[0];
            out.tokens[0] = (fb >= 0 && fb < int32_t(TT_Q38_VOCAB)) ? fb : 248046; // Audit M6: never return 0x7FFFFFFF!
            out.probs[0] = 1.0f;
            return out;
        }
        std::sort(cands, cands + n, [](const Cand &a, const Cand &b) {
            return (a.logit > b.logit) || (a.logit == b.logit && a.tok < b.tok);
        });
        if (params.temperature <= 0.0f) {
            out.n = 1;
            out.tokens[0] = cands[0].tok;
            out.probs[0] = 1.0f;
            return out;
        }
        const int k = (params.top_k > 0) ? std::clamp(params.top_k, 1, n) : n;
        const float inv_t = 1.0f / params.temperature;
        const float max_l = cands[0].logit;
        float w[32];
        float sum_k = 0.0f;
        for (int i = 0; i < k; ++i) {
            w[i] = std::exp((cands[i].logit - max_l) * inv_t);
            sum_k += w[i];
        }
        float z = sum_k;
        if ((params.top_k <= 0 || params.top_k > 32) && lse.valid && lse.s > 0.0f) {
            const float z_full = lse.s * std::exp((lse.m - max_l) * inv_t);
            if (std::isfinite(z_full) && z_full > z) {
                z = z_full;
            }
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        float probs[32];
        for (int i = 0; i < k; ++i) {
            probs[i] = w[i] * inv_z;
        }
        // top_p (nucleus)
        int keep = k;
        if (params.top_p > 0.0f && params.top_p < 1.0f) {
            float cum = 0.0f;
            for (int i = 0; i < k; ++i) {
                cum += probs[i];
                if (cum >= params.top_p) {
                    keep = i + 1;
                    break;
                }
            }
        }
        // min_p (relative to p_max = probs[0], always keeping index 0)
        if (params.min_p > 0.0f && params.min_p <= 1.0f) {
            const float thresh = params.min_p * probs[0];
            int mk = 1;
            for (int i = 1; i < keep; ++i) {
                if (probs[i] >= thresh) {
                    mk = i + 1;
                } else {
                    break;
                }
            }
            keep = mk;
        }
        float keep_sum = 0.0f;
        for (int i = 0; i < keep; ++i) {
            keep_sum += probs[i];
        }
        const float inv_keep = (keep_sum > 0.0f) ? (1.0f / keep_sum) : 1.0f;
        out.n = keep;
        for (int i = 0; i < keep; ++i) {
            out.tokens[i] = cands[i].tok;
            out.probs[i] = probs[i] * inv_keep;
        }
        return out;
    }

    int32_t sample_dist(const FilteredDist &dist) {
        if (dist.n <= 1) {
            return dist.tokens[0];
        }
        float u = next_u01();
        for (int i = 0; i < dist.n - 1; ++i) {
            u -= dist.probs[i];
            if (u < 0.0f) {
                return dist.tokens[i];
            }
        }
        return dist.tokens[dist.n - 1];
    }

    int32_t sample(const Qwen38Top32 &top32, const LsePair &lse = {}, bool device_penalties_applied = false) {
        const FilteredDist d = build_dist(top32, lse, device_penalties_applied);
        const int32_t chosen = sample_dist(d);
        observe(chosen);
        return chosen;
    }

    // Exact Leviathan / Chen lossless speculative rejection sampling:
    // Accepts `draft_tok` with prob min(1, p_target(d) / q_draft(d)).
    // On reject, resamples from norm(max(0, p_target - q_draft)) (fallback to p_target if residual <= 1e-9).
    bool verify_speculative_step(const FilteredDist &p_target, const FilteredDist &q_draft, int32_t draft_tok,
                                 int32_t &out_tok) {
        const float pt = p_target.prob_of(draft_tok);
        const float qd = q_draft.prob_of(draft_tok);
        const float u = next_u01();
        if (qd > 0.0f && u * qd < pt) {
            out_tok = draft_tok;
            return true;
        }
        FilteredDist resid{};
        float sum_r = 0.0f;
        for (int i = 0; i < p_target.n; ++i) {
            const float diff = p_target.probs[i] - q_draft.prob_of(p_target.tokens[i]);
            if (diff > 0.0f) {
                resid.tokens[resid.n] = p_target.tokens[i];
                resid.probs[resid.n] = diff;
                sum_r += diff;
                ++resid.n;
            }
        }
        if (sum_r <= 1e-9f || resid.n == 0) {
            out_tok = sample_dist(p_target);
            return false;
        }
        const float inv_r = 1.0f / sum_r;
        for (int i = 0; i < resid.n; ++i) {
            resid.probs[i] *= inv_r;
        }
        out_tok = sample_dist(resid);
        return false;
    }
};

} // namespace q38
