// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gguf.h"
#include "qwen38_bm_check.h"
#include "ds41_bm_check.h"
#include "ds41_run.h"
#include "qwen38_bm_dev.h"
#include "qwen38_dec_check.h"
#include "qwen38_dec_dev.h"
#include "qwen38_dev.h"
#include "qwen38_fw.h"
#include "qwen38_pf_check.h"
#include "qwen38_pf_dev.h"
#include "qwen38_sample_check.h"
#include "qwen38_grammar_check.h"
#include "qwen38_serve.h"
#include "qwen38_t5_check.h"
#include "qwen38_vision.h"
#include "requant.h"
#include "tokenizer.h"
#include "tt_backend.h"

#include <cstdio>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

void usage(const char *program) {
    std::cerr
        << "usage: " << program << " check (--sim LIBTTSIM | --device) [--tiles 1|8|32] [--only NAME] "
        << "[--repeat N]\n"
        << "       " << program << " bench-eth (--sim LIBTTSIM | --device) [--repeat N]\n"
        << "       " << program << " bench-mm (--sim LIBTTSIM | --device) [--chips 1|4] [--repeat N]\n"
        << "       " << program << " bench-hostread --device [--chips 1|4] [--mib 64..1024] [--iatu] [--small-pages] [--repeat N]\n"
        << "       " << program << " bench-hostread --device [--chips 1|4] --pin-mib 1024..19460 [--chunk-mib 0|1024] [--repeat N]\n"
        << "       " << program << " bench-hostread --device [--chips 1|4] --write-bytes 64..61376 [--exchange 64..65536] [--repeat N]\n"
        << "       " << program << " bench-hostread --device [--chips 1|4] --bulk-mib 2..64 [--cores 1..64] [--slots 1..15] [--repeat N]\n"
        << "       " << program << " bench-hostread --device [--chips 1|4] --dram-bar-mib 8..1024 [--repeat N]\n"
        << "       " << program << " qwen38-check (--sim LIBTTSIM | --device) [--chips 1|4] [--only NAME]\n"
        << "       " << program
        << " qwen38-run (--sim LIBTTSIM | --device) --model-dir DIR [--tokens CSV] [--max-tokens N] [--max-layers N]\n"
        << "       " << program << " inspect -m MODEL\n"
        << "       " << program << " tokenize -m MODEL -p PROMPT\n"
        << "check: run every firmware primitive check, bit-exact against the host proxy.\n"
        << "--tiles 1|8|32: 32 selects four chips.\n"
        << "bench-hostread: Tensix cores read pinned anonymous host memory over PCIe (--mib a chip, default 256).\n"
        << "  --pin-mib: the large-pin probe (MiB a chip, even; needs MemAvailable > pins + 64 GiB; exit 5 = pin refused).\n";
}

void print_value(const GgufFile &file, std::string_view key, const GgufValue &value) {
    if (value.type == GgufType::string) {
        constexpr size_t limit = 100;
        std::cout << std::quoted(std::string(value.text.substr(0, limit)));
        if (value.text.size() > limit) {
            std::cout << "...";
        }
    } else if (value.type == GgufType::array) {
        std::cout << gguf_type_name(value.element_type) << '[' << value.count << ']';
    } else if (value.type == GgufType::boolean) {
        std::cout << (file.boolean(key) ? "true" : "false");
    } else if (value.type == GgufType::f32 || value.type == GgufType::f64) {
        std::cout << file.number(key);
    } else {
        std::cout << file.integer(key);
    }
}

void print_info(const GgufFile &file) {
    std::cout << "GGUF version " << file.version() << ", " << file.keys().size() << " metadata keys, "
              << file.tensors().size() << " tensors\n";
    for (const std::string_view key : file.keys()) {
        std::cout << "  " << key << " = ";
        print_value(file, key, *file.find(key));
        std::cout << '\n';
    }
    std::cout << "tensor data offset: " << file.data_offset() << "\n";
    for (const GgufTensor &tensor : file.tensors()) {
        std::cout << "  " << tensor.name << " [";
        for (size_t d = 0; d < tensor.shape.size(); ++d) {
            if (d) {
                std::cout << " x ";
            }
            std::cout << tensor.shape[d];
        }
        std::cout << "] " << tensor_type_name(tensor.type) << " offset " << tensor.offset << '\n';
    }
}

bool parse_size(const std::string &text, size_t *output) {
    try {
        size_t used = 0;
        const unsigned long long parsed = std::stoull(text, &used);
        if (used != text.size() || parsed > std::numeric_limits<size_t>::max()) {
            return false;
        }
        *output = size_t(parsed);
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

void print_tokens(const std::string &prompt, const std::vector<int32_t> &tokens) {
    std::cout << "prompt: " << prompt << "\ntokens (" << tokens.size() << "): [";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i) {
            std::cout << ", ";
        }
        std::cout << tokens[i];
    }
    std::cout << "]\n";
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        usage(argv[0]);
        return 2;
    }
    const std::string command = argv[1];
    if (command == "-h" || command == "--help") {
        usage(argv[0]);
        return 0;
    }
    if (command == "ds41-run") {   // tt-strata Q-D D3-4: silicon only; its own argument parser
        try {
            return run_ds41_run(TtFirmwareBackend::silicon, argc, argv);
        } catch (const std::exception &e) {
            std::cerr << "ds41-run: " << e.what() << "\n";
            return 1;
        }
    }
    if (command != "check" && command != "bench-eth" && command != "bench-mm" && command != "bench-hostread" &&
        command != "qwen38-check" &&
        command != "qwen38-dec-check" && command != "qwen38-dec-run" && command != "qwen38-bm-check" && command != "ds41-bm-check" &&
        command != "qwen38-bm-run" && command != "qwen38-pf-check" && command != "qwen38-pf-run" &&
        command != "qwen38-sample-check" && command != "qwen38-grammar-check" && command != "qwen38-t5-check" &&
        command != "qwen38-run" && command != "qwen38-vision-check" &&
        command != "serve" && command != "convert-shard" && command != "finalize-ttq" && command != "inspect" &&
        command != "tokenize") {
        std::cerr << "unknown command: " << command << '\n';
        usage(argv[0]);
        return 2;
    }

    if (command == "convert-shard") {
        if (argc != 4) {
            std::cerr << "usage: " << argv[0] << " convert-shard <shard.safetensors> <out_dir>\n";
            return 2;
        }
        try {
            convert_qwen38_safetensors_shard(argv[2], argv[3]);
            return 0;
        } catch (const std::exception &error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }
    if (command == "finalize-ttq") {
        if (argc != 3) {
            std::cerr << "usage: " << argv[0] << " finalize-ttq <out_dir>\n";
            return 2;
        }
        try {
            finalize_qwen38_ttq(argv[2]);
            return 0;
        } catch (const std::exception &error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }

    const char *model_path = nullptr;
    const char *model_dir = nullptr;
    const char *prompt = nullptr;
    const char *sim_path = nullptr;
    const char *only = nullptr;
    const char *serve_host = "127.0.0.1";
    const char *serve_model_name = "Qwen/Qwen3.8-Flash-Next";
    size_t serve_port = 8080;
    size_t serve_users = 8;
    int32_t serve_mtp = -1; // -1 = auto (4 for users==1, adaptive <=32/B-1 for users>=2)
    int32_t serve_pfx_slots = -1; // -1 = auto, 0 = disabled, >0 = fixed N
    q38srv::VisionMode serve_vision = q38srv::VisionMode::auto_load;
    bool serve_ctx_set = false;
    bool device = false;
    bool kv_bfp4 = false;
    bool trace_rms = false;
    size_t shard_count = 1;
    size_t chips = 4;
    size_t repeat = 1;
    size_t max_tokens = 16;
    size_t max_layers = 48;
    size_t max_seq = 8192;
    size_t bench_iters = 0;
    size_t bm_batch = 1;
    size_t bm_mtp = 0;
    bool bm_distinct = false;
    uint32_t router_wfmt = TT_Q38_WFMT_BFP8;
    uint32_t sh_wfmt = TT_Q38_WFMT_BFP4;
    q38::SamplerParams run_sampler{};
    Qwen38PfRunOpts pf_opts{};
    bool pf_max_seq_set = false;
    size_t hostread_mib = 256;
    bool hostread_iatu = false;
    bool hostread_small_pages = false;
    size_t hostpin_mib = 0;
    size_t hostpin_chunk_mib = 0;
    size_t hostwrite_bytes = 0;
    size_t hostwrite_exchange = 0;
    size_t hostbulk_mib = 0;
    size_t hostbulk_cores = 4;
    size_t hostbulk_slots = 8;
    size_t drambar_mib = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        const bool is_dev_cmd = command == "check" || command == "bench-eth" || command == "bench-mm" ||
                                command == "bench-hostread" ||
                                command == "qwen38-check" || command == "qwen38-dec-check" ||
                                command == "qwen38-dec-run" || command == "qwen38-bm-check" || command == "ds41-bm-check" ||
                                command == "qwen38-bm-run" || command == "qwen38-pf-check" ||
                                command == "qwen38-pf-run" || command == "qwen38-sample-check" ||
                                command == "qwen38-grammar-check" || command == "qwen38-t5-check" ||
                                command == "qwen38-run" || command == "qwen38-vision-check" || command == "serve";
        const bool is_run_cmd = (command == "qwen38-run" || command == "qwen38-dec-run" || command == "qwen38-bm-run" ||
                                 command == "qwen38-pf-run");
        if (!is_dev_cmd && arg == "-m" && has_value) {
            model_path = argv[++i];
        } else if ((is_run_cmd || command == "qwen38-vision-check" || command == "qwen38-t5-check" ||
                    command == "serve") &&
                   arg == "--model-dir" && has_value) {
            model_dir = argv[++i];
        } else if (command == "serve" && arg == "--host" && has_value) {
            serve_host = argv[++i];
        } else if (command == "serve" && arg == "--served-model-name" && has_value) {
            serve_model_name = argv[++i];
        } else if (command == "serve" && arg == "--port" && has_value && parse_size(argv[i + 1], &serve_port) &&
                   serve_port > 0 && serve_port <= 65535) {
            ++i;
        } else if (command == "serve" && arg == "--users" && has_value && parse_size(argv[i + 1], &serve_users) &&
                   serve_users >= 1 && serve_users <= 8) {
            ++i;
        } else if (command == "serve" && arg == "--mtp" && has_value) {
            size_t mv = 0;
            if (!parse_size(argv[++i], &mv) || mv > 4) {
                std::cerr << "invalid --mtp (expected 0..4)\n";
                return 2;
            }
            serve_mtp = int32_t(mv);
        } else if (command == "serve" && arg == "--no-mtp") {
            serve_mtp = 0;
        } else if (command == "serve" && arg == "--no-prefix-cache") {
            serve_pfx_slots = 0;
        } else if (command == "serve" && arg == "--prefix-cache-slots" && has_value) {
            const std::string v = argv[++i];
            if (v == "auto") {
                serve_pfx_slots = -1;
            } else {
                size_t nv = 0;
                if (!parse_size(v.c_str(), &nv) || nv > 65535u) {
                    std::cerr << "invalid --prefix-cache-slots: " << v << "\n";
                    return 2;
                }
                serve_pfx_slots = int32_t(nv);
            }
        } else if (command == "serve" && arg == "--vision") {
            serve_vision = q38srv::VisionMode::force_on;
        } else if (command == "serve" && arg == "--no-vision") {
            serve_vision = q38srv::VisionMode::off;
        } else if ((is_run_cmd || command == "serve") && (arg == "--max-seq" || arg == "--context") && has_value &&
                   parse_size(argv[i + 1], &max_seq)) {
            ++i;
            pf_max_seq_set = true;
            serve_ctx_set = true;
        } else if ((is_run_cmd || command == "serve") && arg == "--kv-bfp4") {
            kv_bfp4 = true;
        } else if (is_run_cmd && arg == "--tokens" && has_value) {
            prompt = argv[++i];
        } else if (is_run_cmd && arg == "--max-tokens" && has_value && parse_size(argv[i + 1], &max_tokens)) {
            ++i;
        } else if (is_run_cmd && arg == "--max-layers" && has_value && parse_size(argv[i + 1], &max_layers)) {
            ++i;
        } else if (is_run_cmd && arg == "--bench" && has_value && parse_size(argv[i + 1], &bench_iters)) {
            ++i;
        } else if ((command == "qwen38-dec-run" || command == "qwen38-bm-run" || command == "serve") &&
                   arg == "--router-fmt" && has_value) {
            const std::string v = argv[++i];
            if (v == "bf16") {
                router_wfmt = TT_Q38_WFMT_BF16;
            } else if (v == "bfp8") {
                router_wfmt = TT_Q38_WFMT_BFP8;
            } else if (v == "bfp4") {
                router_wfmt = TT_Q38_WFMT_BFP4;
            } else {
                std::cerr << "invalid --router-fmt: " << v << "\n";
                return 2;
            }
        } else if ((command == "qwen38-dec-run" || command == "qwen38-bm-run" || command == "serve") &&
                   arg == "--shexp-fmt" && has_value) {
            const std::string v = argv[++i];
            if (v == "bfp8") {
                sh_wfmt = TT_Q38_WFMT_BFP8;
            } else if (v == "bfp4") {
                sh_wfmt = TT_Q38_WFMT_BFP4;
            } else {
                std::cerr << "invalid --shexp-fmt: " << v << "\n";
                return 2;
            }
        } else if (command == "qwen38-bm-run" && arg == "--batch" && has_value && parse_size(argv[i + 1], &bm_batch)) {
            ++i;
        } else if (command == "qwen38-bm-run" && arg == "--mtp" && has_value && parse_size(argv[i + 1], &bm_mtp)) {
            ++i;
        } else if (command == "qwen38-bm-run" && arg == "--distinct-prompts") {
            bm_distinct = true;
        } else if ((command == "qwen38-dec-run" || command == "qwen38-bm-run") && arg == "--temperature" && has_value) {
            run_sampler.temperature = std::strtof(argv[++i], nullptr);
        } else if ((command == "qwen38-dec-run" || command == "qwen38-bm-run") && arg == "--top-k" && has_value) {
            run_sampler.top_k = int(std::strtol(argv[++i], nullptr, 10));
        } else if ((command == "qwen38-dec-run" || command == "qwen38-bm-run") && arg == "--top-p" && has_value) {
            run_sampler.top_p = std::strtof(argv[++i], nullptr);
        } else if ((command == "qwen38-dec-run" || command == "qwen38-bm-run") && arg == "--min-p" && has_value) {
            run_sampler.min_p = std::strtof(argv[++i], nullptr);
        } else if ((command == "qwen38-dec-run" || command == "qwen38-bm-run") && arg == "--presence-penalty" &&
                   has_value) {
            run_sampler.presence_penalty = std::strtof(argv[++i], nullptr);
        } else if ((command == "qwen38-dec-run" || command == "qwen38-bm-run") && arg == "--repetition-penalty" &&
                   has_value) {
            run_sampler.repetition_penalty = std::strtof(argv[++i], nullptr);
        } else if ((command == "qwen38-dec-run" || command == "qwen38-bm-run") && arg == "--frequency-penalty" &&
                   has_value) {
            run_sampler.frequency_penalty = std::strtof(argv[++i], nullptr);
        } else if ((command == "qwen38-dec-run" || command == "qwen38-bm-run") && arg == "--seed" && has_value) {
            run_sampler.seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (command == "qwen38-pf-run" && arg == "--prompt" && has_value) {
            pf_opts.prompt = argv[++i];
        } else if (command == "qwen38-pf-run" && arg == "--prompt-file" && has_value) {
            pf_opts.prompt_file = argv[++i];
        } else if (command == "qwen38-pf-run" && arg == "--tokens-file" && has_value) {
            // tt-strata Q-L U2-0: comma-separated token ids from a file (a 128K prompt's ids exceed one argument's 128 KiB).
            std::ifstream tf(argv[++i]);
            if (!tf) {
                std::cerr << "cannot read --tokens-file " << argv[i] << "\n";
                return 2;
            }
            static std::string tokens_file_csv;
            tokens_file_csv.assign(std::istreambuf_iterator<char>(tf), std::istreambuf_iterator<char>());
            prompt = tokens_file_csv.c_str();
        } else if (command == "qwen38-pf-run" && arg == "--handoff" && has_value) {
            pf_opts.handoff = argv[++i];
        } else if (command == "qwen38-pf-run" && arg == "--dump-logits" && has_value) {
            pf_opts.dump_logits = argv[++i];
        } else if (command == "qwen38-pf-run" && arg == "--prompt-tokens" && has_value &&
                   parse_size(argv[i + 1], &bench_iters)) {
            pf_opts.prompt_tokens = uint32_t(bench_iters);
            bench_iters = 0;
            ++i;
        } else if (command == "qwen38-pf-run" && arg == "--chunk-size" && has_value &&
                   parse_size(argv[i + 1], &bench_iters)) {
            pf_opts.chunk_size = uint32_t(bench_iters);
            bench_iters = 0;
            ++i;
        } else if (command == "qwen38-pf-run" && arg == "--runs" && has_value && parse_size(argv[i + 1], &repeat) &&
                   repeat) {
            ++i;
        } else if (command == "qwen38-pf-run" && arg == "--needle-test") {
            pf_opts.needle_test = true;
        } else if (command == "qwen38-run" && arg == "--trace-rms") {
            trace_rms = true;
        } else if (command == "tokenize" && arg == "-p" && has_value) {
            prompt = argv[++i];
        } else if (is_dev_cmd && arg == "--sim" && has_value) {
            sim_path = argv[++i];
        } else if (is_dev_cmd && arg == "--device") {
            device = true;
        } else if ((command == "check" || command == "qwen38-check" || command == "qwen38-dec-check" ||
                    command == "qwen38-bm-check" || command == "qwen38-pf-check" || command == "qwen38-t5-check" ||
                    command == "ds41-bm-check") &&
                   arg == "--only" && has_value) {
            only = argv[++i];
        } else if (command == "check" && arg == "--tiles" && has_value && parse_size(argv[i + 1], &shard_count)) {
            ++i;
        } else if ((command == "bench-mm" || command == "bench-hostread" || command == "qwen38-check" ||
                    command == "qwen38-dec-check" || command == "qwen38-bm-check" || command == "ds41-bm-check" || command == "qwen38-pf-check" || command == "qwen38-sample-check" ||
                    command == "qwen38-grammar-check" || command == "qwen38-t5-check") &&
                   arg == "--chips" && has_value && parse_size(argv[i + 1], &chips) && (chips == 1 || chips == 4)) {
            ++i;
        } else if (is_dev_cmd && arg == "--repeat" && has_value && parse_size(argv[i + 1], &repeat) && repeat) {
            ++i;
        } else if (command == "bench-hostread" && arg == "--mib" && has_value && parse_size(argv[i + 1], &hostread_mib)) {
            ++i;
        } else if (command == "bench-hostread" && arg == "--iatu") {
            hostread_iatu = true;
        } else if (command == "bench-hostread" && arg == "--small-pages") {
            hostread_small_pages = true;
        } else if (command == "bench-hostread" && arg == "--pin-mib" && has_value && parse_size(argv[i + 1], &hostpin_mib) &&
                   hostpin_mib) {
            ++i;
        } else if (command == "bench-hostread" && arg == "--chunk-mib" && has_value &&
                   parse_size(argv[i + 1], &hostpin_chunk_mib)) {
            ++i;
        } else if (command == "bench-hostread" && arg == "--write-bytes" && has_value &&
                   parse_size(argv[i + 1], &hostwrite_bytes) && hostwrite_bytes) {
            ++i;
        } else if (command == "bench-hostread" && arg == "--exchange" && has_value &&
                   parse_size(argv[i + 1], &hostwrite_exchange) && hostwrite_exchange) {
            ++i;
        } else if (command == "bench-hostread" && arg == "--bulk-mib" && has_value && parse_size(argv[i + 1], &hostbulk_mib) &&
                   hostbulk_mib) {
            ++i;
        } else if (command == "bench-hostread" && arg == "--cores" && has_value && parse_size(argv[i + 1], &hostbulk_cores)) {
            ++i;
        } else if (command == "bench-hostread" && arg == "--slots" && has_value && parse_size(argv[i + 1], &hostbulk_slots)) {
            ++i;
        } else if (command == "bench-hostread" && arg == "--dram-bar-mib" && has_value && parse_size(argv[i + 1], &drambar_mib) &&
                   drambar_mib) {
            ++i;
        } else {
            std::cerr << "invalid argument for " << command << ": " << arg << '\n';
            usage(argv[0]);
            return 2;
        }
    }

    try {
        if (command == "check" || command == "bench-eth" || command == "bench-mm" || command == "bench-hostread" ||
            command == "qwen38-check" || command == "qwen38-dec-check" || command == "qwen38-dec-run" || command == "qwen38-bm-check" ||
            command == "ds41-bm-check" ||
            command == "qwen38-bm-run" || command == "qwen38-pf-check" || command == "qwen38-pf-run" ||
            command == "qwen38-sample-check" || command == "qwen38-grammar-check" || command == "qwen38-t5-check" || command == "qwen38-run" ||
            command == "qwen38-vision-check" || command == "serve") {
            if (device == bool(sim_path)) {
                std::cerr << command << " needs exactly one of --sim or --device\n";
                usage(argv[0]);
                return 2;
            }
            const TtFirmwareBackend backend = device ? TtFirmwareBackend::silicon : TtFirmwareBackend::sim;
            if (command == "check") {
                return run_tt_checks(backend, sim_path, TtMeshConfig{shard_count}, only, repeat) ? 0 : 1;
            }
            if (command == "bench-eth") {
                return run_qb2_eth_bench(backend, sim_path, repeat) ? 0 : 1;
            }
            if (command == "bench-hostread" && (hostbulk_mib || drambar_mib)) {
                if (hostwrite_bytes || hostwrite_exchange || hostpin_mib || hostpin_chunk_mib || hostread_mib != 256 || hostread_iatu ||
                    hostread_small_pages || (hostbulk_mib && drambar_mib)) {
                    std::cerr << "bench-hostread: --bulk-mib or --dram-bar-mib, alone (with --cores/--slots, --chips, --repeat)\n";
                    return 2;
                }
                return hostbulk_mib ? run_qb2_hostwrite_bulk(backend, sim_path, chips, hostbulk_mib, hostbulk_cores, hostbulk_slots, repeat)
                                    : run_qb2_dram_bar_bench(backend, sim_path, chips, drambar_mib, repeat);
            }
            if (command == "bench-hostread" && hostwrite_bytes) {
                if (hostpin_mib || hostpin_chunk_mib || hostread_mib != 256 || hostread_iatu || hostread_small_pages) {
                    std::cerr << "bench-hostread: --write-bytes takes no --pin-mib, --chunk-mib, --mib, --iatu or --small-pages\n";
                    return 2;
                }
                return run_qb2_hostwrite_probe(backend, sim_path, chips, hostwrite_bytes, hostwrite_exchange, repeat);
            }
            if (command == "bench-hostread" && hostwrite_exchange) {
                std::cerr << "bench-hostread: --exchange needs --write-bytes\n";
                return 2;
            }
            if (command == "bench-hostread" && hostpin_mib) {
                if (hostread_mib != 256 || hostread_iatu || hostread_small_pages) {
                    std::cerr << "bench-hostread: --pin-mib takes no --mib, --iatu or --small-pages\n";
                    return 2;
                }
                return run_qb2_hostpin_probe(backend, sim_path, chips, hostpin_mib, hostpin_chunk_mib, repeat);
            }
            if (command == "bench-hostread" && hostpin_chunk_mib) {
                std::cerr << "bench-hostread: --chunk-mib needs --pin-mib\n";
                return 2;
            }
            if (command == "bench-hostread") {
                return run_qb2_hostread_bench(backend, sim_path, chips, hostread_mib, repeat, hostread_iatu, hostread_small_pages) ? 0 : 1;
            }
            if (command == "qwen38-check") {
                return run_qwen38_check(backend, sim_path, chips, only) ? 0 : 1;
            }
            if (command == "qwen38-dec-check") {
                return run_qwen38_dec_check(backend, sim_path, chips, only) ? 0 : 1;
            }
            if (command == "qwen38-bm-check") {
                return run_qwen38_bm_check(backend, sim_path, chips, only) ? 0 : 1;
            }
            if (command == "ds41-bm-check") {   // tt-strata Q-D D3
                return run_ds41_bm_check(backend, sim_path, chips, only) ? 0 : 1;
            }
            if (command == "qwen38-pf-check") {
                return run_qwen38_pf_check(backend, sim_path, chips, only) ? 0 : 1;
            }
            if (command == "qwen38-sample-check") {
                return run_qwen38_sample_check(backend, sim_path, chips) ? 0 : 1;
            }
            if (command == "qwen38-grammar-check") {
                return run_qwen38_grammar_check(backend, sim_path, chips) ? 0 : 1;
            }
            if (command == "qwen38-t5-check") {
                return run_qwen38_t5_check(backend, sim_path, chips, model_dir, only) ? 0 : 1;
            }
            if (command == "qwen38-pf-run") {
                pf_opts.backend = backend;
                pf_opts.sim_path = sim_path;
                pf_opts.model_dir = model_dir;
                pf_opts.tokens_csv = prompt;
                pf_opts.max_seq_len = pf_max_seq_set ? uint32_t(max_seq) : 0u;
                pf_opts.max_layers = uint32_t(max_layers);
                pf_opts.max_tokens = max_tokens;
                pf_opts.runs = repeat;
                return run_qwen38_pf_device(pf_opts) ? 0 : 1;
            }
            if (command == "qwen38-bm-run") {
                if (!model_dir) {
                    std::cerr << "qwen38-bm-run requires --model-dir DIR\n";
                    return 2;
                }
                return run_qwen38_bm_device(backend, sim_path, model_dir, prompt, max_tokens, bm_batch, bm_mtp,
                                            bm_distinct, kv_bfp4, uint32_t(max_seq), uint32_t(max_layers), router_wfmt,
                                            sh_wfmt, run_sampler)
                           ? 0
                           : 1;
            }
            if (command == "qwen38-dec-run") {
                if (!model_dir) {
                    std::cerr << "qwen38-dec-run requires --model-dir DIR\n";
                    return 2;
                }
                return run_qwen38_dec_device(backend, sim_path, model_dir, prompt, max_tokens, kv_bfp4, bench_iters,
                                             uint32_t(max_seq), uint32_t(max_layers), router_wfmt, sh_wfmt, run_sampler)
                           ? 0
                           : 1;
            }
            if (command == "qwen38-vision-check") {
                if (!model_dir) {
                    std::cerr << "qwen38-vision-check requires --model-dir DIR\n";
                    return 2;
                }
                return q38vis::run_qwen38_vision_check(backend, sim_path, model_dir) ? 0 : 1;
            }
            if (command == "serve") {
                if (!model_dir) {
                    std::cerr << "serve requires --model-dir DIR\n";
                    return 2;
                }
                q38srv::ServeOpts sopts{};
                sopts.backend = backend;
                sopts.sim_path = sim_path;
                sopts.model_dir = model_dir;
                sopts.host = serve_host;
                sopts.port = uint16_t(serve_port);
                sopts.served_model_name = serve_model_name;
                sopts.max_users = uint32_t(serve_users);
                sopts.max_seq_len = serve_ctx_set ? uint32_t(max_seq) : 36864u;
                sopts.mtp_k = (serve_mtp >= 0) ? uint32_t(serve_mtp) : 4u;
                sopts.router_wfmt = router_wfmt;
                sopts.sh_wfmt = sh_wfmt;
                sopts.prefix_cache_slots = serve_pfx_slots;
                sopts.vision_mode = serve_vision;
                sopts.kv_bfp4 = kv_bfp4;
                return q38srv::run_qwen38_serve(sopts) ? 0 : 1;
            }
            if (command == "qwen38-run") {
                if (!model_dir) {
                    std::cerr << "qwen38-run requires --model-dir DIR\n";
                    return 2;
                }
                return run_qwen38_device(backend, sim_path, model_dir, prompt, max_tokens, kv_bfp4, trace_rms,
                                         bench_iters, uint32_t(max_seq), uint32_t(max_layers))
                           ? 0
                           : 1;
            }
            return run_qb2_mm_bench(backend, sim_path, chips, repeat) ? 0 : 1;
        }
        if (!model_path || (command == "tokenize") != bool(prompt)) {
            usage(argv[0]);
            return 2;
        }
        GgufFile file(model_path);
        if (command == "inspect") {
            print_info(file);
        } else {
            Tokenizer tokenizer(file);
            print_tokens(prompt, tokenizer.encode(prompt));
        }
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
