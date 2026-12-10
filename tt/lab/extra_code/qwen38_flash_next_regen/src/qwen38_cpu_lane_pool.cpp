// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-L B3 (H2): the host CPU expert lane's compute core (see qwen38_cpu_lane_pool.h). Strata's headers are included as
// system headers (rules.py: -isystem), so tt-lab's warnings stay on for this file only.
#include "qwen38_cpu_lane_pool.h"

#include "ggml.h"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace scpu = strata::kernels::cpu;

namespace q38lane {

namespace {

static_assert(scpu::H == int(kCpuLaneDim) && scpu::FF == int(kCpuLaneFf), "Strata's CPU kernels are compiled for 2560 / 640");

float bf16_to_f32(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

[[noreturn]] void fail(const std::string &what) {
    throw std::runtime_error("CPU lane pool: " + what);
}

// A read-only mapping of one GGUF file and its tensor table (names, ggml types, shapes, data pointers). tt-lab's GgufFile
// refuses the packs' k-quant tensors (tensor.cpp knows only its own types); this one sizes nothing itself and lets ggml
// (ggml_row_size, every type the vendored ggml has, Q2_0 included) size the expert tensors it is asked for.
struct GgufMap {
    struct Tensor {
        std::string name;
        std::vector<uint64_t> ne;
        uint32_t type = 0;
        uint64_t offset = 0; // from the data section
    };
    std::string path;
    int fd = -1;
    size_t size = 0;
    const uint8_t *base = nullptr;
    uint64_t data_off = 0;
    std::map<std::string, std::string> strings;
    std::map<std::string, uint64_t> ints;
    std::vector<Tensor> tensors;

    explicit GgufMap(const std::string &p) : path(p) {
        fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) fail("cannot open " + p);
        struct stat st{};
        if (fstat(fd, &st) != 0) fail("cannot stat " + p);
        size = size_t(st.st_size);
        void *m = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) fail("cannot mmap " + p);
        base = static_cast<const uint8_t *>(m);
        parse();
    }
    ~GgufMap() {
        if (base != nullptr) munmap(const_cast<uint8_t *>(base), size);
        if (fd >= 0) close(fd);
    }
    GgufMap(const GgufMap &) = delete;
    GgufMap &operator=(const GgufMap &) = delete;

  private:
    size_t pos = 0;
    void need(size_t n) const {
        if (pos + n > size) fail(path + ": truncated GGUF header");
    }
    template <class T> T rd() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    std::string rd_str() {
        const uint64_t n = rd<uint64_t>();
        need(size_t(n));
        std::string s(reinterpret_cast<const char *>(base + pos), size_t(n));
        pos += size_t(n);
        return s;
    }
    // GGUF value types: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array, 10 u64, 11 i64, 12 f64
    static size_t fixed_size(uint32_t t) {
        switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
        }
    }
    void parse() {
        if (rd<uint32_t>() != 0x46554747u) fail(path + ": not a GGUF file");
        const uint32_t version = rd<uint32_t>();
        if (version < 2u || version > 3u) fail(path + ": GGUF version " + std::to_string(version));
        const uint64_t n_tensors = rd<uint64_t>(), n_kv = rd<uint64_t>();
        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = rd_str();
            const uint32_t t = rd<uint32_t>();
            if (t == 8u) {
                strings[key] = rd_str();
            } else if (t == 9u) {
                const uint32_t et = rd<uint32_t>();
                const uint64_t n = rd<uint64_t>();
                if (et == 8u) {
                    for (uint64_t k = 0; k < n; ++k) (void)rd_str();
                } else {
                    const size_t es = fixed_size(et);
                    if (es == 0u) fail(path + ": bad array type in " + key);
                    need(size_t(n) * es);
                    pos += size_t(n) * es;
                }
            } else {
                const size_t es = fixed_size(t);
                if (es == 0u) fail(path + ": bad value type in " + key);
                need(es);
                uint64_t v = 0;
                if (t == 0u || t == 2u || t == 4u || t == 10u) std::memcpy(&v, base + pos, es);
                else if (t == 1u || t == 3u || t == 5u || t == 11u) {
                    int64_t sv = 0;
                    std::memcpy(&sv, base + pos, es);
                    if (es < 8u) sv = (sv << (64u - 8u * es)) >> (64u - 8u * es);
                    v = uint64_t(sv);
                }
                pos += es;
                ints[key] = v;
                if (key == "general.alignment") alignment = v;
            }
        }
        for (uint64_t i = 0; i < n_tensors; ++i) {
            Tensor t;
            t.name = rd_str();
            const uint32_t nd = rd<uint32_t>();
            for (uint32_t d = 0; d < nd; ++d) t.ne.push_back(rd<uint64_t>());
            t.type = rd<uint32_t>();
            t.offset = rd<uint64_t>();
            tensors.push_back(std::move(t));
        }
        if (alignment == 0u) alignment = 32u;
        data_off = (uint64_t(pos) + alignment - 1u) / alignment * alignment;
    }
};

struct Range {
    int file = -1;           // index into Impl::files (-1: memory the caller owns)
    uint64_t file_off = 0;   // byte offset of the tensor's data in that file
    uint64_t bytes = 0;
    const uint8_t *ptr = nullptr;
};

} // namespace

struct CpuLanePool::Impl {
    std::vector<std::unique_ptr<GgufMap>> files;
    std::vector<PoolLayer> layers;
    std::vector<scpu::NativeFmt> fmts;
    std::vector<size_t> gu_slice, d_slice;
    std::vector<std::array<Range, 3>> ranges; // per layer: gate, up, down
    std::unique_ptr<scpu::ExpertPool> pool;
    scpu::ThreadAffinity prev_affinity; // the caller's placement before host_cpu (restored when the lane goes)

    std::vector<scpu::ActQ> actq;            // [kCpuLaneMaxRows]
    std::vector<uint8_t> nact;               // [kCpuLaneMaxRows][kNativeActBytes]
    std::vector<float> xf;                   // [kCpuLaneMaxRows][2560]
    std::vector<float> route_out;            // [routes][2560]
    std::vector<scpu::ExpertJobMulti> jobs;
    std::vector<scpu::NativeFmt> job_fmt;
    std::vector<uint32_t> order;

    void init(const CpuLanePoolOpts &opt) {
        if (!scpu::cpu_avx2_ok()) fail("this CPU has no AVX2: Strata's expert kernels cannot run");
        fmts.resize(layers.size());
        gu_slice.resize(layers.size());
        d_slice.resize(layers.size());
        for (size_t l = 0; l < layers.size(); ++l) {
            const PoolLayer &ly = layers[l];
            std::string err;
            if (!scpu::native_fmt(int(ly.gu_type), int(ly.d_type), kCpuLaneDim, kCpuLaneFf, fmts[l], err))
                fail("layer " + std::to_string(l) + ": " + err);
            fmts[l].layer = int(l);
            gu_slice[l] = fmts[l].gu_row * kCpuLaneFf;
            d_slice[l] = fmts[l].d_row * kCpuLaneDim;
        }
        // The pool reads the caller's allowed CPUs when it is built: build it before anyone pins this thread
        // (memory: ExpertPool pin after construct).
        // With host_cpu the pool plans the host on the first worker core's SMT sibling (B3-0's config A: workers 1-7,
        // host 9), so it neither warns about nor counts a worker on the host's core.
        if (opt.host_cpu >= 0) scpu::set_host_core(scpu::HostCore::Sibling);
        scpu::set_pool_cores(opt.cores);
        pool = std::make_unique<scpu::ExpertPool>(0, opt.pin, opt.host_works);
        if (opt.host_cpu >= 0) prev_affinity = scpu::pin_current_thread(opt.host_cpu);
        actq.resize(kCpuLaneMaxRows);
        nact.assign(size_t(kCpuLaneMaxRows) * scpu::kNativeActBytes, 0u);
        xf.assign(size_t(kCpuLaneMaxRows) * kCpuLaneDim, 0.0f);
        const size_t max_routes = size_t(kCpuLaneMaxRows) * 10u;
        route_out.assign(max_routes * kCpuLaneDim, 0.0f);
        jobs.resize(max_routes);
        job_fmt.resize(max_routes);
        order.resize(max_routes);
    }
};

std::unique_ptr<CpuLanePool> CpuLanePool::open_pack(const CpuLanePoolOpts &opt) {
    const std::string &pack_dir = opt.pack_dir, &tier = opt.tier;
    std::vector<std::string> shards;
    if (DIR *d = opendir(pack_dir.c_str())) {
        const std::string mid = "-" + tier + "-";
        while (dirent *e = readdir(d)) {
            const std::string n = e->d_name;
            if (n.find(mid) != std::string::npos && n.find("-of-") != std::string::npos && n.size() > 5 &&
                n.compare(n.size() - 5, 5, ".gguf") == 0)
                shards.push_back(pack_dir + "/" + n);
        }
        closedir(d);
    }
    std::sort(shards.begin(), shards.end());
    if (shards.empty()) fail("no " + tier + " shards in " + pack_dir);

    auto impl = std::make_unique<Impl>();
    std::map<std::string, std::pair<int, const GgufMap::Tensor *>> by_name;
    for (const std::string &p : shards) {
        impl->files.push_back(std::make_unique<GgufMap>(p));
        const int fi = int(impl->files.size()) - 1;
        for (const GgufMap::Tensor &t : impl->files.back()->tensors) by_name[t.name] = {fi, &t};
    }
    const GgufMap &g0 = *impl->files.front();
    const auto arch_it = g0.strings.find("general.architecture");
    if (arch_it == g0.strings.end()) fail(g0.path + ": no general.architecture");
    const auto bc_it = g0.ints.find(arch_it->second + ".block_count");
    if (bc_it == g0.ints.end()) fail(g0.path + ": no " + arch_it->second + ".block_count");
    const uint64_t n_layers = bc_it->second;
    for (uint64_t l = 0; l < n_layers; ++l) {
        const std::string base = "blk." + std::to_string(l) + ".ffn_";
        std::array<std::pair<int, const GgufMap::Tensor *>, 3> t{};
        const char *roles[3] = {"gate_exps.weight", "up_exps.weight", "down_exps.weight"};
        for (int r = 0; r < 3; ++r) {
            const std::string name = base + roles[r];
            auto it = by_name.find(name);
            if (it == by_name.end()) fail("no tensor " + name);
            t[size_t(r)] = it->second;
        }
        const GgufMap::Tensor &tg = *t[0].second, &tu = *t[1].second, &td = *t[2].second;
        if (tg.ne.size() != 3 || tg.ne[0] != kCpuLaneDim || tg.ne[1] != kCpuLaneFf || tu.ne != tg.ne ||
            td.ne.size() != 3 || td.ne[0] != kCpuLaneFf || td.ne[1] != kCpuLaneDim || td.ne[2] != tg.ne[2])
            fail("layer " + std::to_string(l) + ": unexpected expert tensor shapes");
        if (tg.type != tu.type) fail("layer " + std::to_string(l) + ": gate and up have different types");
        std::array<Range, 3> rg{};
        for (int r = 0; r < 3; ++r) {
            const GgufMap::Tensor &tt = *t[size_t(r)].second;
            const GgufMap &f = *impl->files[size_t(t[size_t(r)].first)];
            Range &x = rg[size_t(r)];
            x.file = t[size_t(r)].first;
            x.file_off = f.data_off + tt.offset;
            x.bytes = ggml_row_size(ggml_type(tt.type), int64_t(tt.ne[0])) * tt.ne[1] * tt.ne[2];
            if (x.file_off + x.bytes > f.size) fail(tt.name + " runs past the end of " + f.path);
            x.ptr = f.base + x.file_off;
        }
        PoolLayer ly;
        ly.gate = rg[0].ptr;
        ly.up = rg[1].ptr;
        ly.down = rg[2].ptr;
        ly.gu_type = tg.type;
        ly.d_type = td.type;
        ly.n_experts = uint32_t(tg.ne[2]);
        impl->layers.push_back(ly);
        impl->ranges.push_back(rg);
    }
    impl->init(opt);
    auto lane = std::unique_ptr<CpuLanePool>(new CpuLanePool(std::move(impl)));
    if (opt.willneed)
        for (uint32_t l = 0; l < lane->n_layers(); ++l) lane->willneed(l);
    return lane;
}

CpuLanePool::CpuLanePool(std::vector<PoolLayer> layers, const CpuLanePoolOpts &opt) : impl_(std::make_unique<Impl>()) {
    impl_->layers = std::move(layers);
    impl_->ranges.resize(impl_->layers.size());
    impl_->init(opt);
}

CpuLanePool::CpuLanePool(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

CpuLanePool::~CpuLanePool() {
    if (impl_ && impl_->prev_affinity.valid) {
        impl_->pool.reset(); // the workers first, then the caller's placement back
        scpu::restore_thread_affinity(impl_->prev_affinity);
    }
}

uint32_t CpuLanePool::n_layers() const { return uint32_t(impl_->layers.size()); }
const PoolLayer &CpuLanePool::layer(uint32_t layer) const { return impl_->layers.at(layer); }
uint32_t CpuLanePool::n_experts(uint32_t layer) const { return impl_->layers.at(layer).n_experts; }
uint32_t CpuLanePool::gu_type(uint32_t layer) const { return impl_->layers.at(layer).gu_type; }
uint32_t CpuLanePool::d_type(uint32_t layer) const { return impl_->layers.at(layer).d_type; }

uint64_t CpuLanePool::expert_bytes() const {
    uint64_t b = 0;
    for (size_t l = 0; l < impl_->layers.size(); ++l)
        b += uint64_t(impl_->layers[l].n_experts) * (2u * impl_->gu_slice[l] + impl_->d_slice[l]);
    return b;
}

std::string CpuLanePool::describe() const {
    std::map<std::pair<uint32_t, uint32_t>, int> kinds;
    for (const PoolLayer &l : impl_->layers) ++kinds[{l.gu_type, l.d_type}];
    std::string s = impl_->pool->placement_line() + "; " + std::to_string(impl_->layers.size()) + " layers (";
    bool first = true;
    for (const auto &k : kinds) {
        s += (first ? "" : ", ") + std::to_string(k.second) + "x " + ggml_type_name(ggml_type(k.first.first)) + "/" +
             ggml_type_name(ggml_type(k.first.second));
        first = false;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "), %.2f GB of experts", double(expert_bytes()) / 1e9);
    return s + buf;
}

void CpuLanePool::willneed(uint32_t layer) const {
    for (const Range &r : impl_->ranges.at(layer)) {
        if (r.ptr == nullptr || r.bytes == 0u) continue;
        const uintptr_t lo = uintptr_t(r.ptr) & ~uintptr_t(4095u);
        (void)madvise(reinterpret_cast<void *>(lo), size_t(uintptr_t(r.ptr) + r.bytes - lo), MADV_WILLNEED);
    }
}

void CpuLanePool::drop_cache(uint32_t layer) const {
    for (const Range &r : impl_->ranges.at(layer)) {
        if (r.ptr == nullptr || r.bytes == 0u || r.file < 0) continue;
        const uintptr_t lo = uintptr_t(r.ptr) & ~uintptr_t(4095u);
        (void)madvise(reinterpret_cast<void *>(lo), size_t(uintptr_t(r.ptr) + r.bytes - lo), MADV_DONTNEED);
        (void)posix_fadvise(impl_->files[size_t(r.file)]->fd, off_t(r.file_off), off_t(r.bytes), POSIX_FADV_DONTNEED);
    }
}

void CpuLanePool::phase_ms(double &gu, double &q, double &down) const {
    gu = impl_->pool->ms_multi_gu;
    q = impl_->pool->ms_multi_q;
    down = impl_->pool->ms_multi_down;
}

void CpuLanePool::compute(const CpuLaneJob &job, float *out) {
    Impl &m = *impl_;
    if (job.layer >= m.layers.size()) fail("layer " + std::to_string(job.layer) + " out of range");
    if (job.rows == 0u || job.rows > kCpuLaneMaxRows) fail("rows " + std::to_string(job.rows) + " out of 1..32");
    if (job.n_routes > m.order.size()) fail("too many routes");
    std::memset(out, 0, size_t(job.rows) * kCpuLaneDim * sizeof(float));
    if (job.n_routes == 0u) return;
    const PoolLayer &ly = m.layers[job.layer];
    const scpu::NativeFmt &lf = m.fmts[job.layer];

    // Rows the routes use: BF16 -> FP32, then the gate/up activation in the weight type's contract.
    bool used[kCpuLaneMaxRows] = {};
    for (uint32_t i = 0; i < job.n_routes; ++i) {
        const CpuLaneRoute &r = job.routes[i];
        if (r.row >= job.rows || r.expert >= ly.n_experts) fail("route out of range");
        used[r.row] = true;
    }
    const bool q2_gu = scpu::q2_native_kernels(int(ly.gu_type));
    for (uint32_t r = 0; r < job.rows; ++r) {
        if (!used[r]) continue;
        float *x = m.xf.data() + size_t(r) * kCpuLaneDim;
        const uint16_t *xb = job.x_bf16 + size_t(r) * kCpuLaneDim;
        for (uint32_t k = 0; k < kCpuLaneDim; ++k) x[k] = bf16_to_f32(xb[k]);
        if (q2_gu) scpu::act_quant_any(x, int(kCpuLaneDim), m.actq[r]);
        else scpu::native_quant_act(lf, x, m.nact.data() + size_t(r) * scpu::kNativeActBytes);
    }

    // One job an expert (a further one past MAXT rows): the gate rows are the blob, up and down at their distance.
    for (uint32_t i = 0; i < job.n_routes; ++i) m.order[i] = i;
    std::stable_sort(m.order.begin(), m.order.begin() + job.n_routes,
                     [&](uint32_t a, uint32_t b) { return job.routes[a].expert < job.routes[b].expert; });
    int nj = 0;
    for (uint32_t i = 0; i < job.n_routes;) {
        const uint32_t e = job.routes[m.order[i]].expert;
        scpu::ExpertJobMulti &j = m.jobs[size_t(nj)];
        scpu::NativeFmt &f = m.job_fmt[size_t(nj)];
        j = scpu::ExpertJobMulti{};
        j.blob = ly.gate + size_t(e) * m.gu_slice[job.layer];
        f = lf;
        f.up_off = size_t(uintptr_t(ly.up + size_t(e) * m.gu_slice[job.layer]) - uintptr_t(j.blob));
        f.down_off = size_t(uintptr_t(ly.down + size_t(e) * m.d_slice[job.layer]) - uintptr_t(j.blob));
        j.fmt = &f;
        while (i < job.n_routes && job.routes[m.order[i]].expert == e && j.nt < scpu::MAXT) {
            const uint32_t ri = m.order[i];
            const uint32_t row = job.routes[ri].row;
            j.act[j.nt] = &m.actq[row];
            j.nact[j.nt] = m.nact.data() + size_t(row) * scpu::kNativeActBytes;
            j.out[j.nt] = m.route_out.data() + size_t(ri) * kCpuLaneDim;
            ++j.nt;
            ++i;
        }
        ++nj;
    }
    m.pool->run_split_multi_native(lf, m.jobs.data(), nj);

    // The weighted sum in FP32, route by route in the order given.
    for (uint32_t i = 0; i < job.n_routes; ++i) {
        const CpuLaneRoute &r = job.routes[i];
        const float *src = m.route_out.data() + size_t(i) * kCpuLaneDim;
        float *dst = out + size_t(r.row) * kCpuLaneDim;
        for (uint32_t k = 0; k < kCpuLaneDim; ++k) dst[k] += r.weight * src[k];
    }
}

namespace {
std::unique_ptr<CpuLanePool> &pool_slot() {
    static std::unique_ptr<CpuLanePool> p;
    return p;
}

std::vector<int> parse_cpu_list(const char *name, const char *s) {
    std::vector<int> out;
    std::string t(s);
    size_t pos = 0u;
    while (pos < t.size()) {
        const size_t comma = t.find(',', pos);
        const std::string item = t.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        pos = (comma == std::string::npos) ? t.size() : comma + 1u;
        if (item.empty()) continue;
        const size_t dash = item.find('-');
        char *end = nullptr;
        const long a = std::strtol(item.c_str(), &end, 10);
        long b = a;
        if (dash != std::string::npos) b = std::strtol(item.c_str() + dash + 1u, &end, 10);
        if (end == nullptr || *end != '\0' || a < 0 || a > b || b > 1023)
            throw std::runtime_error(std::string(name) + ": bad item '" + item + "' (want n or a-b)");
        for (long v = a; v <= b; ++v) out.push_back(int(v));
    }
    if (out.empty()) throw std::runtime_error(std::string(name) + ": empty list");
    return out;
}

bool env_flag(const char *name, bool dflt) {
    const char *v = std::getenv(name);
    if (v == nullptr || *v == '\0') return dflt;
    if (std::strcmp(v, "1") == 0) return true;
    if (std::strcmp(v, "0") == 0) return false;
    throw std::runtime_error(std::string(name) + ": want 0 or 1");
}
} // namespace

std::string register_pool_compute(const CpuLanePoolOpts &opt) {
    compute_slot() = nullptr;
    pool_slot().reset();
    pool_slot() = CpuLanePool::open_pack(opt);
    CpuLanePool *p = pool_slot().get();
    compute_slot() = [p](const CpuLaneJob &job, float *out) { p->compute(job, out); };
    return p->describe();
}

void unregister_pool_compute() {
    compute_slot() = nullptr;
    pool_slot().reset();
}

const CpuLanePool *registered_pool() { return pool_slot().get(); }

CpuLanePoolOpts pool_opts_from_env() {
    CpuLanePoolOpts o;
    const char *pk = std::getenv("TT_Q38_CPU_LANE_PACK");
    if (pk == nullptr || *pk == '\0') throw std::runtime_error("TT_Q38_CPU_LANE_PACK=<GGUF pack dir>:<tier> is not set");
    const std::string s(pk);
    const size_t colon = s.rfind(':');
    if (colon == std::string::npos || colon == 0u || colon + 1u == s.size())
        throw std::runtime_error("TT_Q38_CPU_LANE_PACK: want <dir>:<tier>, got '" + s + "'");
    o.pack_dir = s.substr(0u, colon);
    o.tier = s.substr(colon + 1u);
    if (const char *c = std::getenv("TT_Q38_CPU_LANE_CORES")) o.cores = parse_cpu_list("TT_Q38_CPU_LANE_CORES", c);
    o.host_works = env_flag("TT_Q38_CPU_LANE_HOST_WORKS", true);
    o.willneed = env_flag("TT_Q38_CPU_LANE_WILLNEED", false);
    if (const char *h = std::getenv("TT_Q38_CPU_LANE_HOST_CPU")) {
        char *end = nullptr;
        const long v = std::strtol(h, &end, 10);
        if (end == h || *end != '\0' || v < -1 || v > 1023) throw std::runtime_error("TT_Q38_CPU_LANE_HOST_CPU: want -1..1023");
        o.host_cpu = int(v);
    }
    return o;
}

} // namespace q38lane

