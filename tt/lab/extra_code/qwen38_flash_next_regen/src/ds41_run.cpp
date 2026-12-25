// tt-strata Q-D D3-4: `tt-lab ds41-run --device --weights DIR --pack DIR --prompts FILE.jsonl --out FILE.jsonl [--max-new 96] [--prefill [--prefill-min N]]
// [--max-ctx 8192] [--layers N] [--no-lane] [--dump-pos P --dump-out FILE]`: greedy streams of DeepSeek-V4.1-Flash on the 4 chips
// (ds41_engine.h). Each prompt (JSONL rows with "name" and "prompt_ids", e.g. a ds_ref streams file) is fed one token at a time
// through the decode forward (the prompt through decode, D3-4; the prefill image is D3-5), then up to --max-new tokens are
// generated, stopping after EOS. Output rows: {"name", "prompt_ids", "ids", "eos", "ms_per_token", "lane_ms_per_token"} (what
// tt/ref/ds_compare.py items / check read). --dump-pos P writes, for the first prompt, the state after every layer at position P
// ([layer][4][5120] F32) to --dump-out, for comparison with ds_ref's per-layer dumps. --prefill: positions 0 .. N-2 through the
// prefill (D3-5b) when there are at least --prefill-min of them (default 1), else through decode (the short-prompt path).
// --profile [--profile-out FILE] (D5-0): the device's stage bins for every forward and prefill chunk; per prompt a summary on stderr
// and a JSON row in FILE (tt/tools/ds41_profile.py turns them into tables).
#include "ds41_run.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "ds41_engine.h"
#include "json.h"

namespace ds41run_host {
const uint8_t brisc_ds41_bm_program[] = {
#include "brisc_ds41_bm.inc"
};
const size_t brisc_ds41_bm_program_size = sizeof(brisc_ds41_bm_program);

// D5-0: stage names (ds41_bm_fw.h's enums, in order)
const char *const kDecStage[DS41_PD_N] = {"start", "engram", "mhc_a", "att_misc", "a1_wqa_wkv", "a2_root", "a3_wqb", "a3b_q",
                                          "a3b_score", "a3b_cand", "a3b_radix", "a3b_ag", "a3b_merge", "a4_partials", "a5_merge",
                                          "a6_woa", "a78_wob", "mhc_f", "moe_misc", "m1_router_shared", "m2_route", "m3_res_gu",
                                          "m4_swiglu", "m4_ag", "m5_down", "m5_lane_wait", "m5_ag", "dump", "head"};
const char *const kPfStage[DS41_PP_N] = {"start", "engram", "mhc_pre_a", "att_misc", "att_kv", "att_sel", "att_core", "att_out",
                                         "mhc_post_a", "mhc_pre_f", "moe_misc", "moe_a", "moe_b", "moe_b2_cold", "moe_c_ag", "moe_d2_cold",
                                         "moe_d", "moe_e_ag", "mhc_post_f", "dump"};
const char *const kHelperBin[DS41_PH_N] = {"b2_tasks", "b2_xload", "b2_pull", "b2_decode", "b2_fpu", "b2_tail", "d2_tasks", "d2_xload",
                                           "d2_pull", "d2_decode", "d2_fpu", "d2_tail", "list"};

// One accumulator as JSON: counts, times, the bins [41][32] and (prefill) the helper bins.
std::string prof_json(const ds41host::ProfAcc &a) {
    std::ostringstream j;
    j << "{\"n\": " << a.n << ", \"host_ms\": " << a.host_ms << ", \"dev_cycles\": " << a.dev_cycles << ", \"lane_records\": " << a.lane_records
      << ", \"lane_experts\": " << a.lane_experts << ", \"lane_ms\": " << a.lane_ms << ", \"lane_read_ms\": " << a.lane_read_ms
      << ", \"lane_compute_ms\": " << a.lane_compute_ms << ", \"lane_write_ms\": " << a.lane_write_ms << ", \"bins\": [";
    for (size_t i = 0; i < a.bins.size(); ++i) j << (i ? "," : "") << a.bins[i];
    j << "], \"hbins\": [";
    for (size_t i = 0; i < a.hbins.size(); ++i) j << (i ? "," : "") << a.hbins[i];
    j << "]}";
    return j.str();
}

// The stages summed over the rows, in ms scaled to the host time (the device clock may run below 1,350 MHz when a chip throttles),
// largest first; the rest of the command's cycles (between marks) as "unmarked".
void prof_print(const char *what, const ds41host::ProfAcc &a, const char *const *names, uint32_t n_stages, double per) {
    if (a.n == 0u || a.dev_cycles == 0u) return;
    std::vector<std::pair<uint64_t, uint32_t>> tot;
    uint64_t marked = 0u;
    for (uint32_t s = 0; s < n_stages; ++s) {
        uint64_t c = 0u;
        for (uint32_t r = 0; r < TT_DS41_PROF_ROWS; ++r) c += a.bins[size_t(r) * TT_DS41_PROF_STAGES + s];
        marked += c;
        if (c) tot.emplace_back(c, s);
    }
    std::sort(tot.begin(), tot.end(), [](const auto &x, const auto &y) { return x.first > y.first; });
    const double ms_per_cyc = a.host_ms / double(a.dev_cycles);
    std::fprintf(stderr, "[ds41-prof] %s: n %llu, host %.1f ms, device %.1f M cycles (%.0f MHz implied), marked %.1f%%; per %s:\n", what,
                 (unsigned long long)a.n, a.host_ms, double(a.dev_cycles) / 1e6, double(a.dev_cycles) / (a.host_ms * 1e3),
                 100.0 * double(marked) / double(a.dev_cycles), per > 1.5 ? "chunk" : "token");
    for (const auto &[c, s] : tot) {
        std::fprintf(stderr, "[ds41-prof]   %-18s %10.3f ms  %5.1f%%\n", names[s], double(c) * ms_per_cyc / double(a.n),
                     100.0 * double(c) / double(a.dev_cycles));
    }
    if (a.lane_records) {
        std::fprintf(stderr, "[ds41-prof]   lane (host): %.2f records, %.2f experts, %.3f ms (read %.3f, compute %.3f, write %.3f) a token\n",
                     double(a.lane_records) / double(a.n), double(a.lane_experts) / double(a.n), a.lane_ms / double(a.n),
                     a.lane_read_ms / double(a.n), a.lane_compute_ms / double(a.n), a.lane_write_ms / double(a.n));
    }
}
} // namespace ds41run_host

int run_ds41_run(TtFirmwareBackend backend, int argc, char **argv) {
    ds41host::Options o;
    std::string prompts, out, dump_out;
    uint32_t max_new = 96u, dump_pos = 0xFFFFFFFFu;
    bool prefill = false, profile = false;
    uint32_t prefill_min = 1u, verify_T = 0u, verify_bad = 0u, batch_n = 1u;
    std::string profile_out, verify_oracle, dspark_dump;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        const bool hv = i + 1 < argc;
        if (a == "--weights" && hv) o.weights_dir = argv[++i];
        else if (a == "--pack" && hv) o.pack_dir = argv[++i];
        else if (a == "--prompts" && hv) prompts = argv[++i];
        else if (a == "--out" && hv) out = argv[++i];
        else if (a == "--max-new" && hv) max_new = uint32_t(std::stoul(argv[++i]));
        else if (a == "--max-ctx" && hv) o.max_ctx = uint32_t(std::stoul(argv[++i]));
        else if (a == "--layers" && hv) o.n_layers = uint32_t(std::stoul(argv[++i]));
        else if (a == "--no-lane") o.lane = false;
        else if (a == "--prefill") prefill = true;
        else if (a == "--prefill-min" && hv) prefill_min = uint32_t(std::stoul(argv[++i]));
        else if (a == "--dump-pos" && hv) dump_pos = uint32_t(std::stoul(argv[++i]));
        else if (a == "--dump-out" && hv) dump_out = argv[++i];
        else if (a == "--profile") profile = true;
        else if (a == "--profile-out" && hv) profile_out = argv[++i];
        else if (a == "--adapt-every" && hv) o.adapt_every = uint32_t(std::stoul(argv[++i]));
        else if (a == "--adapt-swaps" && hv) o.adapt_swaps = uint32_t(std::stoul(argv[++i]));
        else if (a == "--cold-bfp4") o.cold_bfp4 = true;
        else if (a == "--verify-T" && hv) verify_T = uint32_t(std::stoul(argv[++i]));
        else if (a == "--verify-oracle" && hv) verify_oracle = argv[++i];
        else if (a == "--verify-bad" && hv) verify_bad = uint32_t(std::stoul(argv[++i]));
        else if (a == "--dspark" && hv) o.dspark_path = argv[++i];
        else if (a == "--dspark-conf" && hv) o.dspark_conf = std::stof(argv[++i]);
        else if (a == "--dspark-cum" && hv) o.dspark_cum = std::stof(argv[++i]);
        else if (a == "--dspark-block" && hv) o.dspark_block = uint32_t(std::stoul(argv[++i]));
        else if (a == "--dspark-dump" && hv) dspark_dump = argv[++i];
        else if (a == "--batch" && hv) batch_n = uint32_t(std::stoul(argv[++i]));
        else if (a == "--device") {}
        else {
            std::fprintf(stderr, "ds41-run: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (o.weights_dir.empty() || o.pack_dir.empty() || prompts.empty() || out.empty()) {
        std::fprintf(stderr, "ds41-run: --weights, --pack, --prompts and --out are required\n");
        return 2;
    }
    if (batch_n < 1u || batch_n > TT_DS41_MAX_USERS) {
        std::fprintf(stderr, "ds41-run: --batch must be in [1, %u]\n", TT_DS41_MAX_USERS);
        return 2;
    }
    o.users = batch_n;
    o.dump = dump_pos != 0xFFFFFFFFu;
    o.cold_arena = prefill;                                              // the prefill computes the cold experts on the device (D3-5b-5)
    std::vector<std::pair<std::string, std::vector<int32_t>>> items;
    {
        std::ifstream f(prompts);
        for (std::string line; std::getline(f, line);) {
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            const Json j = parse_json(line);
            std::vector<int32_t> ids;
            for (const Json &v : j.find("prompt_ids")->items) ids.push_back(int32_t(v.number));
            items.emplace_back(j.find("name")->text, ids);
        }
    }
    std::unordered_map<std::string, std::vector<int32_t>> oracle_ids;
    if (!verify_oracle.empty()) {
        std::ifstream f(verify_oracle);
        for (std::string line; std::getline(f, line);) {
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            const Json j = parse_json(line);
            std::vector<int32_t> ids;
            for (const Json &v : j.find("ids")->items) ids.push_back(int32_t(v.number));
            oracle_ids[j.find("name")->text] = std::move(ids);
        }
    }
    ds41host::Engine eng;
    eng.open(backend, ds41run_host::brisc_ds41_bm_program, ds41run_host::brisc_ds41_bm_program_size, o);
    std::fprintf(stderr, "[ds41-run] loaded in %.1f s, DRAM %u MB a chip used\n", eng.load_seconds(), eng.dram_used_mb());
    std::ofstream fo(out, std::ios::app);
    std::ofstream ddump;
    if (!dspark_dump.empty()) ddump.open(dspark_dump, std::ios::binary);
    auto dump_seed = [&](uint32_t p0, uint32_t n, const std::vector<float> &taps) {
        if (!ddump.is_open() || n == 0u) return;
        const int64_t hdr[4] = {'S', int64_t(p0), int64_t(n), int64_t(3u * TT_DS41_DIM)};
        ddump.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
        ddump.write(reinterpret_cast<const char *>(taps.data()), std::streamsize(taps.size() * 4u));
        ddump.flush();
    };
    auto dump_draft = [&](uint32_t p0, uint32_t y_tok, uint32_t T, const uint32_t *toks, const float *confs, const std::vector<float> &xh) {
        if (!ddump.is_open()) return;
        const int64_t hdr[4] = {'D', int64_t(p0), int64_t(y_tok), int64_t(T)};
        ddump.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
        ddump.write(reinterpret_cast<const char *>(toks), std::streamsize(T * 4u));
        ddump.write(reinterpret_cast<const char *>(confs), std::streamsize(T * 4u));
        ddump.write(reinterpret_cast<const char *>(xh.data()), std::streamsize(xh.size() * 4u));
        ddump.flush();
    };
    eng.set_profile(profile);
    if (batch_n > 1u) {
        struct BSlot {
            bool used = false, eos = false;
            size_t item_idx = 0u;
            std::string name;
            std::vector<int32_t> prompt, hist, gen;
            uint32_t pos = 0u;
            double ms_share = 0.0, lane_share = 0.0;
        };
        std::vector<BSlot> slots(batch_n);
        size_t next_item = 0u, finished = 0u;
        uint64_t rounds_b[TT_DS41_MAX_USERS + 1u] = {};
        double ms_b[TT_DS41_MAX_USERS + 1u] = {}, lane_b[TT_DS41_MAX_USERS + 1u] = {};
        std::vector<std::string> out_rows(items.size());
        while (finished < items.size()) {
            for (uint32_t u = 0u; u < batch_n && next_item < items.size(); ++u) {
                if (slots[u].used) continue;
                BSlot &s = slots[u];
                s.used = true;
                s.eos = false;
                s.item_idx = next_item++;
                s.name = items[s.item_idx].first;
                s.prompt = items[s.item_idx].second;
                s.hist = s.prompt;
                s.gen.clear();
                s.ms_share = 0.0;
                s.lane_share = 0.0;
                const uint32_t before = uint32_t(s.prompt.size()) - 1u;
                uint32_t p = 0u;
                if (prefill && before > 0u && before >= prefill_min) {
                    double pfs = 0.0;
                    for (uint32_t p0 = 0u; p0 < before; p0 += ds41host::Engine::kPfChunk) {
                        const uint32_t n = std::min<uint32_t>(ds41host::Engine::kPfChunk, before - p0);
                        pfs += eng.prefill_chunk(s.hist, p0, n, -1, nullptr, {}, u);
                    }
                    std::fprintf(stderr, "[ds41-run] slot %u %s: prefill of %u positions in %.3f s\n", u, s.name.c_str(), before, pfs);
                    p = before;
                }
                for (; p < before; ++p) {
                    (void)eng.step(s.hist, p, false, nullptr, nullptr, false, false, u);
                }
                s.pos = before;
            }
            uint32_t act_u[TT_DS41_MAX_USERS] = {}, act_pos[TT_DS41_MAX_USERS] = {};
            const std::vector<int32_t> *act_hist[TT_DS41_MAX_USERS] = {};
            uint32_t B = 0u;
            for (uint32_t u = 0u; u < batch_n; ++u) {
                if (!slots[u].used) continue;
                act_u[B] = u;
                act_pos[B] = slots[u].pos;
                act_hist[B] = &slots[u].hist;
                ++B;
            }
            if (B == 0u) break;
            uint32_t out_tok[TT_DS41_MAX_USERS] = {};
            double bms = 0.0;
            eng.step_batch(act_hist, act_u, act_pos, B, out_tok, nullptr, false, &bms);
            const double blane = eng.last_lane_ms();
            ++rounds_b[B];
            ms_b[B] += bms;
            lane_b[B] += blane;
            for (uint32_t i = 0u; i < B; ++i) {
                const uint32_t u = act_u[i];
                BSlot &s = slots[u];
                const int32_t tok = int32_t(out_tok[i]);
                s.gen.push_back(tok);
                s.ms_share += bms / double(B);
                s.lane_share += blane / double(B);
                if (uint32_t(tok) == eng.eos()) s.eos = true;
                ++s.pos;
                s.hist.push_back(tok);
                if (s.eos || s.gen.size() >= max_new || s.pos >= o.max_ctx) {
                    const double mpt = s.gen.empty() ? 0.0 : s.ms_share / double(s.gen.size());
                    const double lpt = s.gen.empty() ? 0.0 : s.lane_share / double(s.gen.size());
                    std::ostringstream row;
                    row << "{\"name\": \"" << s.name << "\", \"prompt_ids\": [";
                    for (size_t k = 0; k < s.prompt.size(); ++k) row << (k ? "," : "") << s.prompt[k];
                    row << "], \"ids\": [";
                    for (size_t k = 0; k < s.gen.size(); ++k) row << (k ? "," : "") << s.gen[k];
                    row << "], \"eos\": " << (s.eos ? "true" : "false") << ", \"ms_per_token\": " << mpt
                        << ", \"lane_ms_per_token\": " << lpt << "}\n";
                    out_rows[s.item_idx] = row.str();
                    std::fprintf(stderr, "[ds41-run] [batch=%u slot=%u] %s: %zu prompt + %zu new (%.1f ms/tok eff [%.1f tok/s], lane %.1f)\n",
                                 batch_n, u, s.name.c_str(), s.prompt.size(), s.gen.size(), mpt, mpt > 0.0 ? 1000.0 / mpt : 0.0, lpt);
                    s.used = false;
                    ++finished;
                }
            }
        }
        for (const std::string &r : out_rows) fo << r;
        fo.flush();
        for (uint32_t B = 1u; B <= batch_n; ++B) {
            if (rounds_b[B] == 0u) continue;
            const double rnd_ms = ms_b[B] / double(rounds_b[B]);
            const double agg_tps = 1000.0 * double(B) / rnd_ms;
            const double usr_tps = 1000.0 / rnd_ms;
            std::fprintf(stderr, "[ds41-run] batch B=%u summary: %llu rounds, %.1f ms/round -> %.1f tok/s agg (%.1f tok/s/user, lane %.1f ms/round)\n",
                         B, (unsigned long long)rounds_b[B], rnd_ms, agg_tps, usr_tps, lane_b[B] / double(rounds_b[B]));
        }
        if (profile) {
            for (uint32_t b = 0u; b < ds41host::Profile::kBuckets; ++b) {
                if (eng.profile().dec[b].n == 0u) continue;
                std::string label = "batch decode, positions from " + std::to_string(ds41host::Profile::kBucketLo[b]);
                ds41run_host::prof_print(label.c_str(), eng.profile().dec[b], ds41run_host::kDecStage, DS41_PD_N, 1.0);
            }
        }
        if (o.adapt_every > 0u) {
            std::fprintf(stderr, "[ds41-run] LFU adapt: %llu swaps in %.1f ms total (%.2f ms/swap)\n",
                         (unsigned long long)eng.adapt_swaps_done(), eng.adapt_total_ms(),
                         eng.adapt_swaps_done() ? eng.adapt_total_ms() / double(eng.adapt_swaps_done()) : 0.0);
        }
        return 0;
    }
    for (size_t it = 0; it < items.size(); ++it) {
        const auto &[name, prompt] = items[it];
        eng.reset_profile();
        std::vector<int32_t> hist = prompt;
        std::vector<int32_t> gen;
        double ms_sum = 0.0, lane_sum = 0.0;
        uint32_t n_ms = 0;
        bool eos = false;
        uint32_t next = 0;
        double prefill_s = 0.0;
        uint32_t first = 0u;                                             // the first position fed through decode
        const bool do_ddump = it == 0u && ddump.is_open();
        if (prefill && prompt.size() > 1u && prompt.size() - 1u >= prefill_min) {   // positions 0 .. N-2 by the prefill (D3-5b-6)
            const uint32_t n_pf = uint32_t(prompt.size()) - 1u;
            for (uint32_t p0 = 0; p0 < n_pf; p0 += ds41host::Engine::kPfChunk) {
                const uint32_t n = std::min<uint32_t>(ds41host::Engine::kPfChunk, n_pf - p0);
                const bool dump_here = it == 0u && o.dump && dump_pos >= p0 && dump_pos < p0 + n;
                std::vector<float> dump;
                prefill_s += eng.prefill_chunk(hist, p0, n, dump_here ? int32_t(dump_pos - p0) : -1, dump_here ? &dump : nullptr);
                if (do_ddump && eng.has_dspark() && eng.last_pf_tap_n() > 0u) {
                    std::vector<float> taps;
                    eng.read_pf_taps(eng.last_pf_tap_n(), taps);
                    dump_seed(eng.last_pf_tap_p0(), eng.last_pf_tap_n(), taps);
                }
                if (dump_here) {
                    std::ofstream fd(dump_out, std::ios::binary);
                    fd.write(reinterpret_cast<const char *>(dump.data()), std::streamsize(dump.size() * 4u));
                    std::fprintf(stderr, "[ds41-run] dumped position %u (%u layers, prefill) to %s\n", dump_pos, eng.n_layers(), dump_out.c_str());
                }
            }
            first = n_pf;
            std::fprintf(stderr, "[ds41-run] %s: prefill of %u positions in %.3f s\n", name.c_str(), n_pf, prefill_s);
        }
        for (uint32_t p = first; p < prompt.size(); ++p) {
            double ms = 0.0;
            const bool last = p + 1u == prompt.size();
            const bool want_tap = eng.has_dspark() && (p + TT_DS41_WINDOW >= prompt.size());
            next = eng.step(hist, p, last, nullptr, &ms, false, want_tap);
            if (want_tap) {
                eng.dspark_seed_from_step(p);
                if (do_ddump) {
                    std::vector<float> tap;
                    eng.read_step_tap(tap);
                    dump_seed(p, 1u, tap);
                }
            }
            if (it == 0u && o.dump && p == dump_pos) {
                std::ofstream fd(dump_out, std::ios::binary);
                for (uint32_t l = 0; l < o.n_layers; ++l) {
                    const auto h = eng.dumped_state(l);
                    fd.write(reinterpret_cast<const char *>(h.data()), std::streamsize(h.size() * 4u));
                }
                std::fprintf(stderr, "[ds41-run] dumped position %u (%u layers) to %s\n", p, o.n_layers, dump_out.c_str());
            }
        }
        uint32_t n_ver_wins = 0u, n_ver_acc = 0u, n_ver_off = 0u;
        uint32_t n_ds_rounds = 0u, n_ds_step1 = 0u, n_ds_ver = 0u, n_ds_off = 0u, n_ds_acc = 0u;
        uint32_t ds_reached[TT_DS41_DSPARK_MAX_T] = {}, ds_kept[TT_DS41_DSPARK_MAX_T] = {};
        double ds_draft_ms = 0.0, ds_ver_ms = 0.0, ds_step1_ms = 0.0, ds_seed_ms = 0.0;
        if (eng.has_dspark()) {
            gen.push_back(int32_t(next));
            if (next == eng.eos()) eos = true;
            while (!eos && gen.size() < max_new) {
                const uint32_t p0 = uint32_t(hist.size());
                const uint32_t rem = max_new - uint32_t(gen.size());
                const uint32_t room_ctx = (o.max_ctx > p0) ? (o.max_ctx - p0) : 0u;
                if (room_ctx == 0u) break;
                if (rem == 1u || room_ctx == 1u) {
                    hist.push_back(int32_t(next));
                    double sms = 0.0;
                    next = eng.step(hist, p0, true, nullptr, &sms, false, false);
                    gen.push_back(int32_t(next));
                    if (next == eng.eos()) eos = true;
                    ms_sum += sms;
                    ds_step1_ms += sms;
                    lane_sum += eng.last_lane_ms();
                    ++n_ms;
                    ++n_ds_step1;
                    break;
                }
                const uint32_t T_d = eng.dspark_block();
                const uint32_t max_ver_d = std::min<uint32_t>(TT_DS41_MAX_VER - 1u, std::min<uint32_t>(rem - 1u, room_ctx - 1u));
                uint32_t dtok[TT_DS41_MAX_VER] = {};
                float dconf[TT_DS41_MAX_VER] = {};
                uint32_t keep_d = 0u;
                const bool use_suffix = (std::getenv("TT_DS41_SUFFIX") == nullptr) || (std::atoi(std::getenv("TT_DS41_SUFFIX")) != 0);
                // Phase S3: Lossless verbatim suffix hit (len >= 6, avail >= 4) skips DSpark (0 ms draft, up to T=8)!
                if (use_suffix && max_ver_d >= 4u) {
                    const uint32_t ns = ds41host::ds41_suffix_draft(hist, int32_t(next), nullptr, 0u, dtok, max_ver_d, 6u);
                    if (ns >= 4u) keep_d = ns;
                }
                if (keep_d == 0u) {
                    double dms = 0.0;
                    eng.dspark_draft(p0, next, T_d, dtok, dconf, &dms);
                    ms_sum += dms;
                    ds_draft_ms += dms;
                    ++n_ds_rounds;
                    if (do_ddump && n_ds_rounds <= 8u) {
                        std::vector<float> xh;
                        eng.read_dspark_x(T_d, xh);
                        dump_draft(p0, next, T_d, dtok, dconf, xh);
                    }
                    float cum = 1.0f;
                    const uint32_t max_d = std::min<uint32_t>(T_d, max_ver_d);
                    while (keep_d < max_d && dconf[keep_d] >= o.dspark_conf && (cum *= dconf[keep_d]) >= o.dspark_cum) {
                        ++keep_d;
                    }
                    // Verbatim tail extension (len >= 6) into unused Row8 slots (up to T=8) — zero wasted MoE misses!
                    if (use_suffix && keep_d >= 4u && keep_d < max_ver_d) {
                        const uint32_t ext = ds41host::ds41_suffix_draft(hist, int32_t(next), dtok, keep_d, dtok + keep_d,
                                                                         max_ver_d - keep_d, 6u);
                        keep_d += ext;
                    }
                }
                if (keep_d == 0u) {
                    hist.push_back(int32_t(next));
                    double sms = 0.0, seed_ms = 0.0;
                    next = eng.step(hist, p0, true, nullptr, &sms, false, true);
                    eng.dspark_seed_from_step(p0, &seed_ms);
                    if (do_ddump && n_ds_rounds <= 8u) {
                        std::vector<float> tap;
                        eng.read_step_tap(tap);
                        dump_seed(p0, 1u, tap);
                    }
                    gen.push_back(int32_t(next));
                    if (next == eng.eos()) eos = true;
                    ms_sum += sms + seed_ms;
                    ds_step1_ms += sms;
                    ds_seed_ms += seed_ms;
                    lane_sum += eng.last_lane_ms();
                    ++n_ms;
                    ++n_ds_step1;
                } else {
                    const uint32_t T_v = keep_d + 1u;
                    hist.push_back(int32_t(next));
                    for (uint32_t d = 0u; d < keep_d; ++d) hist.push_back(int32_t(dtok[d]));
                    uint32_t vtok[TT_DS41_MAX_VER] = {};
                    double vms = 0.0, seed_ms = 0.0;
                    eng.verify_window(hist, p0, T_v, vtok, nullptr, true, true, false, false, &vms);
                    uint32_t m = 0u;
                    while (m < keep_d && vtok[m] == dtok[m]) ++m;
                    const uint32_t keep_v = m + 1u;
                    if (keep_v < T_v) eng.rollback_window(keep_v);
                    eng.dspark_seed_from_verify(p0, keep_v, &seed_ms);
                    if (do_ddump && n_ds_rounds <= 8u) {
                        std::vector<float> taps;
                        eng.read_verify_taps(keep_v, taps);
                        dump_seed(p0, keep_v, taps);
                    }
                    hist.resize(p0 + keep_v);
                    ++n_ds_ver;
                    n_ds_off += keep_d;
                    n_ds_acc += m;
                    for (uint32_t di = 0u; di < keep_d && di <= m && di < TT_DS41_DSPARK_MAX_T; ++di) {
                        ++ds_reached[di];
                        if (di < m) ++ds_kept[di];
                    }
                    uint32_t emitted = 0u;
                    for (uint32_t j = 0u; j <= m; ++j) {
                        const uint32_t tok_e = vtok[j];
                        gen.push_back(int32_t(tok_e));
                        ++emitted;
                        if (tok_e == eng.eos()) {
                            eos = true;
                            break;
                        }
                        if (gen.size() >= max_new) break;
                    }
                    next = vtok[m];
                    ms_sum += vms + seed_ms;
                    ds_ver_ms += vms;
                    ds_seed_ms += seed_ms;
                    lane_sum += eng.last_lane_ms();
                    n_ms += emitted;
                }
            }
        } else if (verify_T > 0u) {
            const auto oit = oracle_ids.find(name);
            const std::vector<int32_t> *orac = (oit != oracle_ids.end()) ? &oit->second : nullptr;
            gen.push_back(int32_t(next));
            if (next == eng.eos()) eos = true;
            while (!eos && gen.size() < max_new) {
                const uint32_t p0 = uint32_t(hist.size());
                const uint32_t rem = max_new - uint32_t(gen.size());
                const uint32_t T = std::min<uint32_t>(verify_T, std::min<uint32_t>(rem, o.max_ctx - p0));
                if (T == 0u) break;
                hist.push_back(int32_t(next));
                const uint32_t n_draft = T - 1u;
                const uint32_t n_good = (verify_bad < n_draft) ? (n_draft - verify_bad) : 0u;
                for (uint32_t d = 0u; d < n_draft; ++d) {
                    int32_t dt = (int32_t(next) + int32_t(d) + 17) % 100000;
                    if (orac != nullptr && d < n_good && gen.size() + d < orac->size()) {
                        dt = (*orac)[gen.size() + d];
                    }
                    hist.push_back(dt);
                }
                uint32_t out_tok[TT_DS41_MAX_VER] = {};
                double ms = 0.0;
                eng.verify_window(hist, p0, T, out_tok, nullptr, true, false, false, false, &ms);
                uint32_t m = 0u;
                while (m < n_draft && int32_t(out_tok[m]) == hist[p0 + 1u + m]) ++m;
                const uint32_t keep = m + 1u;
                if (keep < T) eng.rollback_window(keep);
                hist.resize(p0 + keep);
                ++n_ver_wins;
                n_ver_off += n_draft;
                n_ver_acc += m;
                uint32_t emitted = 0u;
                for (uint32_t j = 0u; j <= m; ++j) {
                    const uint32_t tok_e = out_tok[j];
                    gen.push_back(int32_t(tok_e));
                    ++emitted;
                    if (tok_e == eng.eos()) {
                        eos = true;
                        break;
                    }
                    if (gen.size() >= max_new) break;
                }
                next = out_tok[m];
                ms_sum += ms;
                lane_sum += eng.last_lane_ms();
                n_ms += emitted;
            }
        } else {
            for (uint32_t t = 0; t < max_new; ++t) {
                gen.push_back(int32_t(next));
                hist.push_back(int32_t(next));
                if (next == eng.eos()) {
                    eos = true;
                    break;
                }
                if (t + 1u == max_new) break;
                double ms = 0.0;
                next = eng.step(hist, uint32_t(hist.size() - 1u), true, nullptr, &ms);
                ms_sum += ms;
                lane_sum += eng.last_lane_ms();
                ++n_ms;
            }
        }
        std::ostringstream row;
        row << "{\"name\": \"" << name << "\", \"prompt_ids\": [";
        for (size_t i = 0; i < prompt.size(); ++i) row << (i ? "," : "") << prompt[i];
        row << "], \"ids\": [";
        for (size_t i = 0; i < gen.size(); ++i) row << (i ? "," : "") << gen[i];
        row << "], \"eos\": " << (eos ? "true" : "false") << ", \"ms_per_token\": " << (n_ms ? ms_sum / n_ms : 0.0)
            << ", \"lane_ms_per_token\": " << (n_ms ? lane_sum / n_ms : 0.0) << ", \"prefill_s\": " << prefill_s << "}";
        fo << row.str() << "\n";
        fo.flush();
        if (eng.has_dspark()) {
            const uint32_t tot_r = n_ds_ver + n_ds_step1;
            std::fprintf(stderr,
                         "[ds41-run] %s: %zu prompt + %zu new (dspark conf=%.2f: %u ver + %u step1, acc %u/%u = %.1f%%, %.2f tok/rnd, "
                         "draft %.1f ms/rnd, ver %.1f ms/win, seed %.2f ms/rnd, %.1f ms/tok [%.1f tok/s], lane %.1f)\n",
                         name.c_str(), prompt.size(), gen.size(), o.dspark_conf, n_ds_ver, n_ds_step1, n_ds_acc, n_ds_off,
                         n_ds_off ? 100.0 * double(n_ds_acc) / double(n_ds_off) : 0.0, tot_r ? double(n_ms) / double(tot_r) : 0.0,
                         n_ds_rounds ? ds_draft_ms / double(n_ds_rounds) : 0.0, n_ds_ver ? ds_ver_ms / double(n_ds_ver) : 0.0,
                         tot_r ? ds_seed_ms / double(tot_r) : 0.0, n_ms ? ms_sum / n_ms : 0.0,
                         (n_ms && ms_sum > 0.0) ? 1000.0 * double(n_ms) / ms_sum : 0.0, n_ms ? lane_sum / n_ms : 0.0);
        } else if (verify_T > 0u) {
            std::fprintf(stderr, "[ds41-run] %s: %zu prompt + %zu new (verify T=%u, %u wins, acc %u/%u, %.1f ms/win, %.1f ms/tok, lane %.1f)\n",
                         name.c_str(), prompt.size(), gen.size(), verify_T, n_ver_wins, n_ver_acc, n_ver_off,
                         n_ver_wins ? ms_sum / n_ver_wins : 0.0, n_ms ? ms_sum / n_ms : 0.0, n_ms ? lane_sum / n_ms : 0.0);
        } else {
            std::fprintf(stderr, "[ds41-run] %s: %zu prompt + %zu new tokens, eos %d, %.1f ms a token (lane %.1f)\n", name.c_str(),
                         prompt.size(), gen.size(), int(eos), n_ms ? ms_sum / n_ms : 0.0, n_ms ? lane_sum / n_ms : 0.0);
        }
        if (profile) {
            using namespace ds41run_host;
            const auto &pr = eng.profile();
            prof_print((name + " prefill").c_str(), pr.pf, kPfStage, DS41_PP_N, 2.0);
            for (uint32_t b = 0; b < ds41host::Profile::kBuckets; ++b) {
                const std::string w = name + " decode, positions from " + std::to_string(ds41host::Profile::kBucketLo[b]);
                prof_print(w.c_str(), pr.dec[b], kDecStage, DS41_PD_N, 1.0);
            }
            if (!profile_out.empty()) {
                std::ofstream fp(profile_out, std::ios::app);
                fp << "{\"name\": \"" << name << "\", \"n_prompt\": " << prompt.size() << ", \"n_gen\": " << gen.size()
                   << ", \"prefill_s\": " << prefill_s << ", \"dec_stages\": [";
                for (uint32_t s2 = 0; s2 < DS41_PD_N; ++s2) fp << (s2 ? "," : "") << "\"" << kDecStage[s2] << "\"";
                fp << "], \"pf_stages\": [";
                for (uint32_t s2 = 0; s2 < DS41_PP_N; ++s2) fp << (s2 ? "," : "") << "\"" << kPfStage[s2] << "\"";
                fp << "], \"helper_bins\": [";
                for (uint32_t s2 = 0; s2 < DS41_PH_N; ++s2) fp << (s2 ? "," : "") << "\"" << kHelperBin[s2] << "\"";
                fp << "], \"rows\": " << TT_DS41_PROF_ROWS << ", \"stages\": " << TT_DS41_PROF_STAGES << ", \"hbins_per_helper\": "
                   << TT_DS41_PROF_HBINS << ", \"prefill\": " << prof_json(pr.pf) << ", \"decode\": [";
                for (uint32_t b = 0; b < ds41host::Profile::kBuckets; ++b) {
                    fp << (b ? "," : "") << "{\"from\": " << ds41host::Profile::kBucketLo[b] << ", \"acc\": " << prof_json(pr.dec[b]) << "}";
                }
                fp << "]}\n";
            }
        }
    }
    if (o.adapt_every > 0u) {
        const double inv = eng.adapt_swaps_done() ? (1.0 / double(eng.adapt_swaps_done())) : 0.0;
        std::fprintf(stderr,
                     "[ds41-run] LFU adapt: %llu swaps in %.1f ms total (%.2f ms/swap: pack %.2f, dma %.2f, slot %.2f)\n",
                     (unsigned long long)eng.adapt_swaps_done(), eng.adapt_total_ms(), eng.adapt_total_ms() * inv,
                     eng.swap_pack_ms() * inv, eng.swap_dma_ms() * inv, eng.swap_slot_ms() * inv);
    }
    return 0;
}
