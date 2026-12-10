// tt-strata Q-L A1: tt-lab's own host-side loaders on a converted model directory, CPU only (no runtime, no chips):
// - TtqFile (requant.cpp) opens model-bfp4e-bfp8d-mtp.ttq (magic, version, directory bounds) and `require`s every name of a list;
// - q38wt::HostPleTable and q38bm_dev::BmFastPleTable open ple-table.bin (PleTableMemory: the whole table in anonymous memory) and look
//   up the same tokens; their rows must be equal and finite;
// - q38tok::HfBpeTokenizer loads tokenizer.json and encodes a sentence.
// usage: lab_check <model_dir> <names.txt>      prints key=value lines and "LAB CHECK: pass|FAIL"; exit 0 on pass.
#include "qwen38_bm_dev_util.h"
#include "qwen38_hf_tok.h"
#include "qwen38_weights.h"
#include "requant.h"

#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

namespace {

double since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

bool bf16_finite(uint16_t v) {
    return ((v >> 7) & 0xFFu) != 0xFFu;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <model_dir> <names.txt>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    bool ok = true;
    try {
        // 1. the .ttq through tt-lab's own reader
        TtqFile ttq((dir + "/model-bfp4e-bfp8d-mtp.ttq").c_str());
        const TtqHeader &h = ttq.header();
        std::printf("ttq_model=%u ttq_tensors=%u ttq_layers=%u ttq_experts=%u ttq_dim=%u ttq_vocab=%u ttq_top_k=%u\n", h.model,
                    h.tensor_count, h.layer_count, h.expert_count, h.dim, h.vocab, ttq_header_top_k(h));
        std::ifstream names(argv[2]);
        size_t asked = 0, missing = 0;
        for (std::string name; std::getline(names, name);) {
            if (name.empty()) {
                continue;
            }
            ++asked;
            if (ttq.find(name) == nullptr) {
                ++missing;
                std::printf("missing=%s\n", name.c_str());
            }
        }
        std::printf("names_asked=%zu names_missing=%zu\n", asked, missing);
        ok = ok && missing == 0u && asked > 0u;

        // 2. the PLE table through both of tt-lab's readers
        const std::string table = dir + "/ple-table.bin";
        const std::vector<int32_t> toks = {0, 1, 1000, 151643, 248000, 248319, 1000, 0};
        std::vector<uint16_t> host_rows(toks.size() * TT_Q38_DIM);
        {
            const auto t0 = std::chrono::steady_clock::now();
            q38wt::HostPleTable host;
            host.open_table(table);
            std::printf("host_open_s=%.2f\n", since(t0));
            for (size_t i = 0; i < toks.size(); ++i) {
                host.lookup_token(uint64_t(toks[i]), host_rows.data() + i * TT_Q38_DIM);
            }
        }
        size_t nonfinite = 0, nonzero = 0;
        for (uint16_t v : host_rows) {
            nonfinite += bf16_finite(v) ? 0u : 1u;
            nonzero += (v & 0x7FFFu) != 0u ? 1u : 0u;
        }
        std::printf("host_values=%zu host_nonfinite=%zu host_nonzero=%zu\n", host_rows.size(), nonfinite, nonzero);
        ok = ok && nonfinite == 0u && nonzero > 0u;
        {
            q38bm_dev::BmFastPleTable fast;
            fast.open_table(table, 4u);
            const PleTableMemory &m = fast.memory();
            std::printf("fast_bytes=%zu fast_load_s=%.2f fast_format=%s\n", m.size(), m.load_seconds(),
                        m.format() == PleRowFormat::iq4_nl ? "iq4_nl" : "bfp4");
            std::vector<uint16_t> fast_rows(toks.size() * TT_Q38_DIM);
            uint64_t prev[2] = {qwen38::kEosTokenId, qwen38::kEosTokenId};
            fast.lookup_seq(toks.data(), uint32_t(toks.size()), prev, fast_rows.data());
            const bool same = fast_rows == host_rows;
            std::printf("fast_equals_host=%d\n", same ? 1 : 0);
            ok = ok && same;
        }

        // 3. the tokenizer
        q38tok::HfBpeTokenizer tok;
        tok.load(dir + "/tokenizer.json");
        const auto ids = tok.encode("Hello, world. The quick brown fox.");
        std::printf("tokenizer_ids=%zu first=%d\n", ids.size(), ids.empty() ? -1 : ids[0]);
        ok = ok && !ids.empty();
    } catch (const std::exception &e) {
        std::printf("error=%s\n", e.what());
        ok = false;
    }
    std::printf("LAB CHECK: %s\n", ok ? "pass" : "FAIL");
    return ok ? 0 : 1;
}
