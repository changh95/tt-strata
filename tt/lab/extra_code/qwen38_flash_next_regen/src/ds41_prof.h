// tt-strata Q-D D5-0: the device side of the profile (ds41_bm_fw.h "D5-0"; docs/tt/deepseek-lab.md "D5-0"). The root adds the
// wall-clock cycles since its previous mark into a (layer, stage) bin; helpers add cycles or counts into their own bins. Every call
// is one branch when the command did not ask for the profile, and none of them touches data the ops read or write.
// Included by brisc_ds41_bm.cpp inside namespace ds41bm (after q38bm's wall_clock_lo / wall_clock_hi).
#pragma once

inline bool g_ds41_prof = false;
inline uint32_t g_ds41_prof_l = TT_DS41_PROF_OUTSIDE;    // the row the root's marks go to
inline uint64_t g_ds41_prof_t = 0u;                     // the root's previous mark

// The 64-bit wall clock, consistent whether or not reading the low word latches the high one: if the high word changed across the
// first pair, read again (it cannot wrap twice in the few cycles between).
static inline uint64_t ds41_wall64() {
    (void)wall_clock_lo();
    const uint32_t h1 = wall_clock_hi();
    const uint32_t lo = wall_clock_lo();
    const uint32_t h2 = wall_clock_hi();
    if (h1 == h2) {
        return (uint64_t(h2) << 32) | lo;
    }
    const uint32_t lo3 = wall_clock_lo();
    const uint32_t h3 = wall_clock_hi();
    return (uint64_t(h3) << 32) | lo3;
}

static inline volatile uint64_t *ds41_prof_bins() {
    return (volatile uint64_t *)(TT_DS41_L1_PROF_ADDR + TT_DS41_PROF_BINS_OFF);
}

// Command start (every core): zero this core's area; the root stamps the start.
[[gnu::noinline]] static void ds41_prof_begin(bool on) {
    g_ds41_prof = on;
    g_ds41_prof_l = TT_DS41_PROF_OUTSIDE;
    if (!on) {
        return;
    }
    if (g_cfg.core_idx == 0u) {
        volatile uint32_t *w = (volatile uint32_t *)TT_DS41_L1_PROF_ADDR;
        for (uint32_t i = 0u; i < TT_DS41_PROF_BYTES / 4u; ++i) {
            w[i] = 0u;
        }
        g_ds41_prof_t = ds41_wall64();
        ((volatile uint64_t *)TT_DS41_L1_PROF_ADDR)[0] = g_ds41_prof_t;
    } else if (!g_cfg.is_lead) {
        volatile uint32_t *w = (volatile uint32_t *)TT_DS41_L1_PROF_ADDR;
        for (uint32_t i = 0u; i < TT_DS41_PROF_HBINS * 2u; ++i) {
            w[i] = 0u;
        }
    }
}

// Command end (root): stamp the end.
static inline void ds41_prof_end() {
    if (g_ds41_prof && g_cfg.core_idx == 0u) {
        ((volatile uint64_t *)TT_DS41_L1_PROF_ADDR)[1] = ds41_wall64();
    }
    g_ds41_prof = false;
}

[[gnu::noinline]] static void ds41_prof_slow(uint32_t stage) {
    const uint64_t t = ds41_wall64();
    volatile uint64_t *b = ds41_prof_bins() + g_ds41_prof_l * TT_DS41_PROF_STAGES + stage;
    *b = *b + (t - g_ds41_prof_t);
    g_ds41_prof_t = t;
}

// Root: the cycles since its previous mark into (the current row, stage). Any core may call it (only the root records).
static inline void ds41_prof(uint32_t stage) {
    if (__builtin_expect(g_ds41_prof, 0) && g_cfg.core_idx == 0u) {
        ds41_prof_slow(stage);
    }
}

static inline void ds41_prof_row(uint32_t l) {
    g_ds41_prof_l = l;
}

// Helpers: a timestamp (0 when off) and the cycles since it into a helper bin; a count.
static inline uint64_t ds41_hprof_t() {
    return __builtin_expect(g_ds41_prof, 0) ? ds41_wall64() : 0u;
}

static inline uint64_t ds41_hprof_add(uint32_t bin, uint64_t t0) {
    if (__builtin_expect(g_ds41_prof, 0)) {
        const uint64_t t = ds41_wall64();
        volatile uint64_t *b = (volatile uint64_t *)TT_DS41_L1_PROF_ADDR + bin;
        *b = *b + (t - t0);
        return t;
    }
    return 0u;
}

static inline void ds41_hprof_count(uint32_t bin) {
    if (__builtin_expect(g_ds41_prof, 0)) {
        volatile uint64_t *b = (volatile uint64_t *)TT_DS41_L1_PROF_ADDR + bin;
        *b = *b + 1u;
    }
}
