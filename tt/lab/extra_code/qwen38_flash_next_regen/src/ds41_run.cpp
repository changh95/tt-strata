// tt-strata Q-D D3-4: `tt-lab ds41-run --device --weights DIR --pack DIR --prompts FILE.jsonl --out FILE.jsonl [--max-new 96] [--prefill [--prefill-min N]]
// [--max-ctx 8192] [--layers N] [--no-lane] [--dump-pos P --dump-out FILE]`: greedy streams of DeepSeek-V4.1-Flash on the 4 chips
// (ds41_engine.h). Each prompt (JSONL rows with "name" and "prompt_ids", e.g. a ds_ref streams file) is fed one token at a time
// through the decode forward (the prompt through decode, D3-4; the prefill image is D3-5), then up to --max-new tokens are
// generated, stopping after EOS. Output rows: {"name", "prompt_ids", "ids", "eos", "ms_per_token", "lane_ms_per_token"} (what
// tt/ref/ds_compare.py items / check read). --dump-pos P writes, for the first prompt, the state after every layer at position P
// ([layer][4][5120] F32) to --dump-out, for comparison with ds_ref's per-layer dumps. --prefill: positions 0 .. N-2 through the
// prefill (D3-5b) when there are at least --prefill-min of them (default 1), else through decode (the short-prompt path).
#include "ds41_run.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "ds41_engine.h"
#include "json.h"

namespace ds41run_host {
const uint8_t brisc_ds41_bm_program[] = {
#include "brisc_ds41_bm.inc"
};
const size_t brisc_ds41_bm_program_size = sizeof(brisc_ds41_bm_program);
} // namespace ds41run_host

int run_ds41_run(TtFirmwareBackend backend, int argc, char **argv) {
    ds41host::Options o;
    std::string prompts, out, dump_out;
    uint32_t max_new = 96u, dump_pos = 0xFFFFFFFFu;
    bool prefill = false;
    uint32_t prefill_min = 1u;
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
    ds41host::Engine eng;
    eng.open(backend, ds41run_host::brisc_ds41_bm_program, ds41run_host::brisc_ds41_bm_program_size, o);
    std::fprintf(stderr, "[ds41-run] loaded in %.1f s, DRAM %u MB a chip used\n", eng.load_seconds(), eng.dram_used_mb());
    std::ofstream fo(out, std::ios::app);
    for (size_t it = 0; it < items.size(); ++it) {
        const auto &[name, prompt] = items[it];
        std::vector<int32_t> hist = prompt;
        std::vector<int32_t> gen;
        double ms_sum = 0.0, lane_sum = 0.0;
        uint32_t n_ms = 0;
        bool eos = false;
        uint32_t next = 0;
        double prefill_s = 0.0;
        uint32_t first = 0u;                                             // the first position fed through decode
        if (prefill && prompt.size() > 1u && prompt.size() - 1u >= prefill_min) {   // positions 0 .. N-2 by the prefill (D3-5b-6)
            const uint32_t n_pf = uint32_t(prompt.size()) - 1u;
            for (uint32_t p0 = 0; p0 < n_pf; p0 += ds41host::Engine::kPfChunk) {
                const uint32_t n = std::min<uint32_t>(ds41host::Engine::kPfChunk, n_pf - p0);
                const bool dump_here = it == 0u && o.dump && dump_pos >= p0 && dump_pos < p0 + n;
                std::vector<float> dump;
                prefill_s += eng.prefill_chunk(hist, p0, n, dump_here ? int32_t(dump_pos - p0) : -1, dump_here ? &dump : nullptr);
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
            next = eng.step(hist, p, last, nullptr, &ms);
            if (it == 0u && o.dump && p == dump_pos) {
                std::ofstream fd(dump_out, std::ios::binary);
                for (uint32_t l = 0; l < o.n_layers; ++l) {
                    const auto h = eng.dumped_state(l);
                    fd.write(reinterpret_cast<const char *>(h.data()), std::streamsize(h.size() * 4u));
                }
                std::fprintf(stderr, "[ds41-run] dumped position %u (%u layers) to %s\n", p, o.n_layers, dump_out.c_str());
            }
        }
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
        std::ostringstream row;
        row << "{\"name\": \"" << name << "\", \"prompt_ids\": [";
        for (size_t i = 0; i < prompt.size(); ++i) row << (i ? "," : "") << prompt[i];
        row << "], \"ids\": [";
        for (size_t i = 0; i < gen.size(); ++i) row << (i ? "," : "") << gen[i];
        row << "], \"eos\": " << (eos ? "true" : "false") << ", \"ms_per_token\": " << (n_ms ? ms_sum / n_ms : 0.0)
            << ", \"lane_ms_per_token\": " << (n_ms ? lane_sum / n_ms : 0.0) << ", \"prefill_s\": " << prefill_s << "}";
        fo << row.str() << "\n";
        fo.flush();
        std::fprintf(stderr, "[ds41-run] %s: %zu prompt + %zu new tokens, eos %d, %.1f ms a token (lane %.1f)\n", name.c_str(),
                     prompt.size(), gen.size(), int(eos), n_ms ? ms_sum / n_ms : 0.0, n_ms ? lane_sum / n_ms : 0.0);
    }
    return 0;
}
