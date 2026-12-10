// tt-strata Q-L A1: tt-lab's own shard converter and finalizer as a host-only tool, built from the vendored, unchanged requant.cpp,
// json.cpp and unicode.cpp (tt/lab/extra_code/qwen38_flash_next_regen/src), so its output is byte for byte what `tt-lab convert-shard` /
// `tt-lab finalize-ttq` write (src/main.cpp:136-161) without building tt-lab's firmware images.
#include "requant.h"

#include <stdexcept>

#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <unistd.h>
#include <vector>

int main(int argc, char **argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    try {
        if (cmd == "convert-shard" && argc == 4) {
            convert_qwen38_safetensors_shard(argv[2], argv[3]);
            return 0;
        }
        if (cmd == "finalize-ttq" && (argc == 3 || argc == 4)) {   // [top_k] (Q-L B1b): 1..10 into the header; absent = unset = 10
            const unsigned long top_k = argc == 4 ? std::stoul(argv[3]) : 0ul;
            if (argc == 4 && (top_k < 1ul || top_k > 10ul)) {
                throw std::runtime_error("finalize-ttq: top_k must be in 1..10");
            }
            finalize_qwen38_ttq(argv[2], uint32_t(top_k));
            return 0;
        }
        if (cmd == "pack-strips" && argc == 7) {  // fp32 [rows, cols] -> tt-lab's bfp4 strips (format 3) or bfp8 qstrips (format 8)
            const size_t rows = std::stoul(argv[3]), cols = std::stoul(argv[4]);
            const std::string format = argv[5];
            if (rows % 16u != 0u || (format != "bfp4" && format != "bfp8q")) {
                throw std::runtime_error("rows % 16 and format bfp4 | bfp8q");
            }
            std::ifstream in(argv[2], std::ios::binary);
            std::vector<float> x(rows * cols);
            in.read(reinterpret_cast<char *>(x.data()), std::streamsize(x.size() * sizeof(float)));
            if (!in) {
                throw std::runtime_error("short fp32 input");
            }
            const size_t per = format == "bfp4" ? 9u : 17u;
            std::vector<uint8_t> out(rows / 16u * cols * per);
            for (size_t s = 0; s < rows / 16u; ++s) {
                if (format == "bfp4") {
                    pack_bfp4_strip(x.data() + s * 16u * cols, cols, out.data() + s * cols * per);
                } else {
                    pack_bfp8_qstrip(x.data() + s * 16u * cols, cols, out.data() + s * cols * per);
                }
            }
            std::ofstream o(argv[6], std::ios::binary);
            o.write(reinterpret_cast<const char *>(out.data()), std::streamsize(out.size()));
            return o ? 0 : 1;
        }
        if (cmd == "ple-mem-check" && (argc == 4 || argc == 5)) {   // [margin bytes] for the MemAvailable refusal (test)
            // The table through PleTableMemory (the readers' one source): after load, count this process's mappings of the table file
            // and its fds that point at it, say so on stdout, wait for a line on stdin (the caller rewrites the file meanwhile), then
            // write every row decoded from memory.
            PleTableMemory mem;
            mem.load(argv[2], 0u, argc == 5 ? size_t(std::stoull(argv[4])) : PleTableMemory::default_margin_bytes);
            const std::string target = std::filesystem::canonical(argv[2]).string();
            size_t maps = 0, fds = 0;
            std::ifstream m("/proc/self/maps");
            for (std::string line; std::getline(m, line);) {
                maps += line.find(target) != std::string::npos ? 1u : 0u;
            }
            for (const auto &e : std::filesystem::directory_iterator("/proc/self/fd")) {
                std::error_code ec;
                const auto to = std::filesystem::read_symlink(e.path(), ec);
                fds += !ec && to.string() == target ? 1u : 0u;
            }
            std::cout << "loaded maps=" << maps << " fds=" << fds << " rows=" << mem.size() / 90u << " seconds=" << mem.load_seconds()
                      << std::endl;
            std::string go;
            std::getline(std::cin, go);
            const size_t rows = mem.size() / 90u;
            std::vector<uint16_t> out(rows * 160u);
            for (size_t r = 0; r < rows; ++r) {
                unpack_ple_row160(mem.format(), mem.data() + r * 90u, out.data() + r * 160u);
            }
            std::ofstream o(argv[3], std::ios::binary);
            o.write(reinterpret_cast<const char *>(out.data()), std::streamsize(out.size() * 2u));
            return o ? 0 : 1;
        }
        if (cmd == "ple-decode" && argc == 5) {   // rows of 90 bytes -> rows of 160 BF16 values, through tt-lab's own row decoders
            const std::string format = argv[4];
            if (format != "iq4_nl" && format != "bfp4") {
                throw std::runtime_error("format must be iq4_nl or bfp4");
            }
            std::ifstream in(argv[2], std::ios::binary);
            const std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (raw.size() % 90u != 0u) {
                throw std::runtime_error("input is not whole 90-byte rows");
            }
            const size_t rows = raw.size() / 90u;
            std::vector<uint16_t> out(rows * 160u);
            const PleRowFormat f = format == "iq4_nl" ? PleRowFormat::iq4_nl : PleRowFormat::bfp4;
            for (size_t r = 0; r < rows; ++r) {
                unpack_ple_row160(f, raw.data() + r * 90u, out.data() + r * 160u);
            }
            std::ofstream o(argv[3], std::ios::binary);
            o.write(reinterpret_cast<const char *>(out.data()), std::streamsize(out.size() * 2u));
            return o ? 0 : 1;
        }
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    std::fprintf(stderr, "usage: %s convert-shard <shard.safetensors> <out_dir> | finalize-ttq <out_dir> | "
                         "ple-decode <rows90.bin> <out.bf16> <iq4_nl|bfp4> | pack-strips <in.f32> <rows> <cols> <bfp4|bfp8q> <out> | "
                         "ple-mem-check <ple-table.bin> <out.bf16> [margin]\n", argv[0]);
    return 2;
}
