// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Clean-room bounded Thompson NFA -> Subset-Construction Byte DFA compiler for JSON Schema
// `pattern`, standard `format` strings, and exact integer decimal ranges (`minimum`/`maximum`).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <queue>
#include <string>
#include <string_view>
#include <vector>

#include "json.h"

namespace q38gram {

struct ByteSet {
    uint64_t w[4]{0u, 0u, 0u, 0u};

    void set(uint8_t b) { w[b >> 6] |= (1ull << (b & 63u)); }
    void clear(uint8_t b) { w[b >> 6] &= ~(1ull << (b & 63u)); }
    bool test(uint8_t b) const { return (w[b >> 6] & (1ull << (b & 63u))) != 0u; }
    void set_range(uint8_t lo, uint8_t hi) {
        for (uint32_t b = lo; b <= hi; ++b) set(uint8_t(b));
    }
    void invert() {
        for (int i = 0; i < 4; ++i) w[i] = ~w[i];
    }
    void or_with(const ByteSet &o) {
        for (int i = 0; i < 4; ++i) w[i] |= o.w[i];
    }
    bool empty() const { return (w[0] | w[1] | w[2] | w[3]) == 0u; }
};

struct ByteDfa {
    static constexpr uint16_t kDead = 0xFFFFu;
    std::vector<std::array<uint16_t, 256>> trans;
    std::vector<uint8_t> accept;
    std::vector<ByteSet> allowed_bytes; // Precomputed non-dead outgoing bytes per state!
    uint16_t start = 0u;

    uint16_t step(uint16_t st, uint8_t b) const {
        return (st < trans.size()) ? trans[st][b] : kDead;
    }
    bool is_accept(uint16_t st) const { return st < accept.size() && accept[st] != 0u; }
};

struct RegexCompiler {
    static constexpr size_t kMaxNfaStates = 2048u;
    static constexpr size_t kMaxDfaStates = 512u;

    struct NfaState {
        std::vector<uint16_t> eps;
        bool has_char = false;
        ByteSet cs{};
        uint16_t next = ByteDfa::kDead;
    };
    struct Frag {
        uint16_t start = 0u;
        uint16_t end = 0u;
    };

    std::string_view pat;
    size_t pos = 0u;
    std::vector<NfaState> nfa;

    uint16_t add_state() {
        if (nfa.size() >= kMaxNfaStates) throw RequestError("regex pattern exceeds complexity limit");
        nfa.emplace_back();
        return uint16_t(nfa.size() - 1u);
    }

    static ByteSet make_printable_dot() {
        ByteSet bs;
        bs.set_range(0x20u, 0x7Eu); // Valid printable ASCII (never invalid raw UTF-8 or control bytes!)
        return bs;
    }

    static ByteSet make_class_escape(char c, bool in_bracket = false) {
        ByteSet bs;
        if (c == 'd' || c == 'D') {
            bs.set_range('0', '9');
            if (c == 'D') { bs.invert(); for (uint32_t k = 0u; k < 0x20u; ++k) bs.clear(uint8_t(k)); bs.set('\t'); for (uint32_t k = 0x7Fu; k < 256u; ++k) bs.clear(uint8_t(k)); }
        } else if (c == 'w' || c == 'W') {
            bs.set_range('0', '9');
            bs.set_range('A', 'Z');
            bs.set_range('a', 'z');
            bs.set('_');
            if (c == 'W') { bs.invert(); for (uint32_t k = 0u; k < 0x20u; ++k) bs.clear(uint8_t(k)); bs.set('\t'); for (uint32_t k = 0x7Fu; k < 256u; ++k) bs.clear(uint8_t(k)); }
        } else if (c == 's' || c == 'S') {
            bs.set(' '); bs.set('\t'); bs.set('\n'); bs.set('\r');
            if (c == 'S') { bs.invert(); for (uint32_t k = 0u; k < 0x20u; ++k) bs.clear(uint8_t(k)); for (uint32_t k = 0x7Fu; k < 256u; ++k) bs.clear(uint8_t(k)); }
        } else if (c == 'n') bs.set('\n');
        else if (c == 't') bs.set('\t');
        else if (c == 'r') bs.set('\r');
        else if (c == 'f') bs.set('\f');
        else if (c == 'v') bs.set('\v');
        else if (c == 'b' && in_bracket) bs.set('\b');
        else if (c >= '0' && c <= '9') throw RequestError("regex backreferences/octal escapes are not supported in pattern");
        else if (c == 'b' || c == 'B') throw RequestError("regex word-boundary assertions are not supported in pattern");
        else if (c == 'x' || c == 'u' || c == 'p' || c == 'P' || c == 'c' || c == 'k')
            throw RequestError("unsupported regex escape sequence in pattern");
        else bs.set(uint8_t(c));
        return bs;
    }

    Frag frag_cs(const ByteSet &bs) {
        const uint16_t s = add_state(), e = add_state();
        nfa[s].has_char = true;
        nfa[s].cs = bs;
        nfa[s].next = e;
        return {s, e};
    }

    Frag frag_eps() {
        const uint16_t s = add_state(), e = add_state();
        nfa[s].eps.push_back(e);
        return {s, e};
    }

    Frag clone_frag(Frag f) {
        // Clone reachable states from f.start..f.end via BFS so `{m,n}` works cleanly.
        std::map<uint16_t, uint16_t> mp;
        std::queue<uint16_t> q;
        mp[f.start] = add_state();
        q.push(f.start);
        while (!q.empty()) {
            const uint16_t u = q.front();
            q.pop();
            const NfaState snap = nfa[u];
            const uint16_t nu = mp[u];
            for (uint16_t v : snap.eps) {
                if (!mp.count(v)) { mp[v] = add_state(); q.push(v); }
                nfa[nu].eps.push_back(mp[v]);
            }
            if (snap.has_char) {
                if (!mp.count(snap.next)) { mp[snap.next] = add_state(); q.push(snap.next); }
                nfa[nu].has_char = true;
                nfa[nu].cs = snap.cs;
                nfa[nu].next = mp[snap.next];
            }
        }
        if (!mp.count(f.end)) mp[f.end] = add_state();
        return {mp[f.start], mp[f.end]};
    }

    ByteSet parse_bracket() {
        ++pos; // consume '['
        bool neg = false;
        if (pos < pat.size() && pat[pos] == '^') { neg = true; ++pos; }
        ByteSet bs;
        if (pos < pat.size() && pat[pos] == ']') throw RequestError("empty character class '[]' in regex pattern");
        while (pos < pat.size() && pat[pos] != ']') {
            auto read_atom = [&](ByteSet &out, uint8_t &single, bool &is_single) {
                is_single = false;
                if (pat[pos] == '\\') {
                    ++pos;
                    if (pos >= pat.size()) throw RequestError("dangling escape in regex character class");
                    const char ec = pat[pos++];
                    if (ec == 'd' || ec == 'D' || ec == 'w' || ec == 'W' || ec == 's' || ec == 'S') {
                        out.or_with(make_class_escape(ec, true));
                        return;
                    }
                    ByteSet ebs = make_class_escape(ec, true);
                    out.or_with(ebs);
                    if (ec == 'n') single = '\n';
                    else if (ec == 't') single = '\t';
                    else if (ec == 'r') single = '\r';
                    else if (ec == 'f') single = '\f';
                    else if (ec == 'v') single = '\v';
                    else if (ec == 'b') single = '\b';
                    else single = uint8_t(ec);
                    is_single = true;
                } else {
                    single = uint8_t(pat[pos++]);
                    out.set(single);
                    is_single = true;
                }
            };
            uint8_t lo = 0u, hi = 0u;
            bool lo_s = false, hi_s = false;
            read_atom(bs, lo, lo_s);
            if (lo_s && pos + 1u < pat.size() && pat[pos] == '-' && pat[pos + 1u] != ']') {
                ++pos;
                read_atom(bs, hi, hi_s);
                if (!hi_s || hi < lo) throw RequestError("invalid range in regex character class");
                bs.set_range(lo, hi);
            }
        }
        if (pos >= pat.size() || pat[pos] != ']') throw RequestError("unclosed '[' in regex pattern");
        ++pos;
        if (neg) {
            bs.invert();
            for (uint32_t c = 0u; c < 0x20u; ++c) if (c != '\t') bs.clear(uint8_t(c));
            for (uint32_t c = 0x7Fu; c < 256u; ++c) bs.clear(uint8_t(c));
        }
        return bs;
    }

    Frag parse_atom() {
        if (pos >= pat.size()) return frag_eps();
        const char c = pat[pos];
        if (c == '(') {
            ++pos;
            if (pos < pat.size() && pat[pos] == '?') {
                if (pos + 1u < pat.size() && pat[pos + 1u] == ':') pos += 2u;
                else throw RequestError("unsupported regex group syntax '(?...' in pattern");
            }
            Frag f = parse_alt();
            if (pos >= pat.size() || pat[pos] != ')') throw RequestError("unclosed '(' in regex pattern");
            ++pos;
            return f;
        }
        if (c == '[') return frag_cs(parse_bracket());
        if (c == '.') { ++pos; return frag_cs(make_printable_dot()); }
        if (c == '\\') {
            ++pos;
            if (pos >= pat.size()) throw RequestError("trailing backslash in regex pattern");
            return frag_cs(make_class_escape(pat[pos++], false));
        }
        if (c == '^' || c == '$') throw RequestError("unsupported internal anchor '^'/'$' in regex pattern");
        if (c == '*' || c == '+' || c == '?' || c == '{') throw RequestError("unexpected quantifier in regex pattern");
        ++pos;
        ByteSet bs;
        bs.set(uint8_t(c));
        return frag_cs(bs);
    }

    Frag parse_quant() {
        Frag f = parse_atom();
        if (pos < pat.size()) {
            const char q = pat[pos];
            if (q == '*' || q == '+' || q == '?') {
                ++pos;
                const uint16_t s = add_state(), e = add_state();
                nfa[s].eps.push_back(f.start);
                nfa[f.end].eps.push_back(e);
                if (q == '*' || q == '?') nfa[s].eps.push_back(e);
                if (q == '*' || q == '+') nfa[f.end].eps.push_back(f.start);
                f = {s, e};
                if (pos < pat.size() && pat[pos] == '?') ++pos; // Lazy modifier (same language for DFA!)
            } else if (q == '{') {
                ++pos;
                auto read_u = [&]() -> int {
                    int v = 0, cnt = 0;
                    while (pos < pat.size() && pat[pos] >= '0' && pat[pos] <= '9') {
                        v = v * 10 + (pat[pos++] - '0');
                        if (++cnt > 3 || v > 64) throw RequestError("regex quantifier {m,n} exceeds limit 64");
                    }
                    return cnt > 0 ? v : -1;
                };
                const int m = read_u();
                if (m < 0) throw RequestError("invalid regex quantifier '{'");
                int hi = m;
                bool unbounded = false;
                if (pos < pat.size() && pat[pos] == ',') {
                    ++pos;
                    if (pos < pat.size() && pat[pos] == '}') unbounded = true;
                    else { hi = read_u(); if (hi < m) throw RequestError("invalid regex quantifier {m,n} with n < m"); }
                }
                if (pos >= pat.size() || pat[pos] != '}') throw RequestError("unclosed '{' in regex quantifier");
                ++pos;
                if (pos < pat.size() && pat[pos] == '?') ++pos; // Lazy {m,n}? modifier
                Frag acc = frag_eps();
                for (int i = 0; i < m; ++i) {
                    Frag c = clone_frag(f);
                    nfa[acc.end].eps.push_back(c.start);
                    acc.end = c.end;
                }
                if (unbounded) {
                    Frag c = clone_frag(f);
                    const uint16_t s = add_state(), e = add_state();
                    nfa[s].eps.push_back(c.start);
                    nfa[s].eps.push_back(e);
                    nfa[c.end].eps.push_back(c.start);
                    nfa[c.end].eps.push_back(e);
                    nfa[acc.end].eps.push_back(s);
                    acc.end = e;
                } else {
                    for (int i = m; i < hi; ++i) {
                        Frag c = clone_frag(f);
                        const uint16_t e = add_state();
                        nfa[acc.end].eps.push_back(c.start);
                        nfa[acc.end].eps.push_back(e);
                        nfa[c.end].eps.push_back(e);
                        acc.end = e;
                    }
                }
                f = acc;
            }
            if (pos < pat.size() && (pat[pos] == '*' || pat[pos] == '+' || pat[pos] == '?' || pat[pos] == '{'))
                throw RequestError("chained quantifiers are not valid in regex pattern");
        }
        return f;
    }

    Frag parse_concat() {
        Frag acc = frag_eps();
        while (pos < pat.size() && pat[pos] != '|' && pat[pos] != ')') {
            Frag next = parse_quant();
            nfa[acc.end].eps.push_back(next.start);
            acc.end = next.end;
        }
        return acc;
    }

    Frag parse_alt() {
        Frag f = parse_concat();
        while (pos < pat.size() && pat[pos] == '|') {
            ++pos;
            Frag r = parse_concat();
            const uint16_t s = add_state(), e = add_state();
            nfa[s].eps.push_back(f.start);
            nfa[s].eps.push_back(r.start);
            nfa[f.end].eps.push_back(e);
            nfa[r.end].eps.push_back(e);
            f = {s, e};
        }
        return f;
    }

    std::vector<uint16_t> eps_closure(const std::vector<uint16_t> &seeds) const {
        std::vector<uint8_t> vis(nfa.size(), 0u);
        std::vector<uint16_t> st = seeds;
        for (uint16_t u : st) vis[u] = 1u;
        for (size_t i = 0u; i < st.size(); ++i) {
            for (uint16_t v : nfa[st[i]].eps) {
                if (!vis[v]) { vis[v] = 1u; st.push_back(v); }
            }
        }
        std::sort(st.begin(), st.end());
        return st;
    }

    Frag make_dot_star() {
        Frag d = frag_cs(make_printable_dot());
        const uint16_t s = add_state(), e = add_state();
        nfa[s].eps.push_back(d.start);
        nfa[s].eps.push_back(e);
        nfa[d.end].eps.push_back(d.start);
        nfa[d.end].eps.push_back(e);
        return {s, e};
    }

    static bool is_unescaped_end_anchor(std::string_view s) {
        if (s.empty() || s.back() != '$') return false;
        size_t bs = 0u;
        for (size_t i = s.size() - 1u; i > 0u && s[i - 1u] == '\\'; --i) ++bs;
        return (bs & 1u) == 0u;
    }

    static std::vector<std::string_view> split_top_level_alt(std::string_view s) {
        std::vector<std::string_view> out;
        int depth = 0;
        bool in_br = false;
        size_t start = 0u;
        for (size_t i = 0u; i < s.size(); ++i) {
            const char c = s[i];
            if (c == '\\') { ++i; continue; }
            if (in_br) { if (c == ']') in_br = false; continue; }
            if (c == '[') { in_br = true; continue; }
            if (c == '(') ++depth;
            else if (c == ')') { if (--depth < 0) throw RequestError("unmatched ')' in regex pattern"); }
            else if (c == '|' && depth == 0) { out.push_back(s.substr(start, i - start)); start = i + 1u; }
        }
        if (in_br) throw RequestError("unclosed '[' in regex pattern");
        if (depth != 0) throw RequestError("unclosed '(' in regex pattern");
        out.push_back(s.substr(start));
        return out;
    }

    static ByteDfa compile(std::string_view raw_pat) {
        if (raw_pat.empty()) return compile("^.*$");
        const auto branches = split_top_level_alt(raw_pat);
        RegexCompiler rc;
        const uint16_t root_s = rc.add_state(), root_e = rc.add_state();
        for (std::string_view br : branches) {
            const bool anch_l = (!br.empty() && br.front() == '^');
            if (anch_l) br.remove_prefix(1u);
            const bool anch_r = is_unescaped_end_anchor(br);
            if (anch_r) br.remove_suffix(1u);
            rc.pat = br;
            rc.pos = 0u;
            Frag f = rc.parse_concat();
            if (rc.pos != rc.pat.size()) throw RequestError("unexpected syntax in regex pattern");
            if (!anch_l) {
                Frag pfx = rc.make_dot_star();
                rc.nfa[pfx.end].eps.push_back(f.start);
                f.start = pfx.start;
            }
            if (!anch_r) {
                Frag sfx = rc.make_dot_star();
                rc.nfa[f.end].eps.push_back(sfx.start);
                f.end = sfx.end;
            }
            rc.nfa[root_s].eps.push_back(f.start);
            rc.nfa[f.end].eps.push_back(root_e);
        }
        const Frag f{root_s, root_e};

        ByteDfa dfa;
        std::map<std::vector<uint16_t>, uint16_t> id_map;
        std::vector<std::vector<uint16_t>> sets;
        auto intern = [&](std::vector<uint16_t> s) -> uint16_t {
            auto it = id_map.find(s);
            if (it != id_map.end()) return it->second;
            if (sets.size() >= kMaxDfaStates) throw RequestError("regex DFA exceeds 512 states");
            const uint16_t id = uint16_t(sets.size());
            id_map[s] = id;
            sets.push_back(std::move(s));
            dfa.trans.emplace_back();
            dfa.trans.back().fill(ByteDfa::kDead);
            dfa.accept.push_back(std::binary_search(sets.back().begin(), sets.back().end(), f.end) ? 1u : 0u);
            dfa.allowed_bytes.emplace_back();
            return id;
        };
        dfa.start = intern(rc.eps_closure({f.start}));
        for (size_t si = 0u; si < sets.size(); ++si) {
            for (uint32_t b = 0u; b < 256u; ++b) {
                std::vector<uint16_t> nxt;
                for (uint16_t u : sets[si]) {
                    if (rc.nfa[u].has_char && rc.nfa[u].cs.test(uint8_t(b))) nxt.push_back(rc.nfa[u].next);
                }
                if (!nxt.empty()) {
                    const uint16_t dst = intern(rc.eps_closure(nxt));
                    dfa.trans[si][b] = dst;
                }
            }
        }
        // Prune dead states that cannot reach any accepting state so grammar never enters a dead-end!
        std::vector<uint8_t> live = dfa.accept;
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t s = 0u; s < dfa.trans.size(); ++s) {
                if (live[s]) continue;
                for (uint32_t b = 0u; b < 256u; ++b) {
                    const uint16_t t = dfa.trans[s][b];
                    if (t != ByteDfa::kDead && live[t]) { live[s] = 1u; changed = true; break; }
                }
            }
        }
        if (!live[dfa.start]) throw RequestError("regex pattern matches no valid strings");
        for (size_t s = 0u; s < dfa.trans.size(); ++s) {
            dfa.allowed_bytes[s] = ByteSet{};
            for (uint32_t b = 0u; b < 256u; ++b) {
                const uint16_t t = dfa.trans[s][b];
                if (t == ByteDfa::kDead || !live[t]) dfa.trans[s][b] = ByteDfa::kDead;
                else dfa.allowed_bytes[s].set(uint8_t(b));
            }
        }
        return dfa;
    }

    static std::string_view format_to_pattern(std::string_view fmt) {
        if (fmt == "date") return "^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$";
        if (fmt == "date-time")
            return "^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])[tT]([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\\.[0-9]+)?([zZ]|[+-]([01][0-9]|2[0-3]):[0-5][0-9])$";
        if (fmt == "uuid") return "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$";
        if (fmt == "email") return "^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}$";
        if (fmt == "uri") return "^https?://[A-Za-z0-9._~:/?#\\[\\]@!$&'()*+,;=-]+$";
        return {};
    }
};

// Exact fixed-width decimal range regex for equal-length digit strings `a <= b` (zero-padded).
inline std::string build_fixed_width_range(const std::string &a, const std::string &b) {
    if (a == b) return a;
    size_t p = 0u;
    while (p < a.size() && a[p] == b[p]) ++p;
    const std::string pfx = a.substr(0u, p);
    const size_t rem = a.size() - p;
    if (rem == 1u) return pfx + "[" + a[p] + "-" + b[p] + "]";
    auto all_c = [](std::string_view s, char c) {
        return std::all_of(s.begin(), s.end(), [&](char x) { return x == c; });
    };
    const char da = a[p], db = b[p];
    const std::string ta = a.substr(p + 1u), tb = b.substr(p + 1u);
    std::vector<std::string> alts;
    char mid_lo = da, mid_hi = db;
    if (!all_c(ta, '0')) {
        alts.push_back(std::string(1u, da) + build_fixed_width_range(ta, std::string(rem - 1u, '9')));
        ++mid_lo;
    }
    if (!all_c(tb, '9')) {
        alts.push_back(std::string(1u, db) + build_fixed_width_range(std::string(rem - 1u, '0'), tb));
        --mid_hi;
    }
    if (mid_lo <= mid_hi) {
        std::string mid = (mid_lo == mid_hi) ? std::string(1u, mid_lo) : (std::string("[") + mid_lo + "-" + mid_hi + "]");
        mid += "[0-9]{" + std::to_string(rem - 1u) + "}";
        alts.push_back(mid);
    }
    std::string out = pfx;
    if (alts.size() == 1u) return out + alts[0];
    out += "(";
    for (size_t i = 0u; i < alts.size(); ++i) {
        if (i) out += "|";
        out += alts[i];
    }
    out += ")";
    return out;
}

inline std::string build_pos_int_range_regex(uint64_t lo, uint64_t hi) {
    if (lo == hi) return std::to_string(lo);
    const std::string a = std::to_string(lo), b = std::to_string(hi);
    if (a.size() == b.size()) return build_fixed_width_range(a, b);
    std::string res = build_fixed_width_range(a, std::string(a.size(), '9'));
    for (size_t d = a.size() + 1u; d < b.size(); ++d) {
        res += "|[1-9]";
        if (d > 1u) res += "[0-9]{" + std::to_string(d - 1u) + "}";
    }
    res += "|" + build_fixed_width_range("1" + std::string(b.size() - 1u, '0'), b);
    return "(" + res + ")";
}

inline std::string build_int_range_regex(int64_t lo, int64_t hi) {
    if (lo > hi) throw RequestError("integer schema minimum exceeds maximum");
    if (lo >= 0) return "^" + build_pos_int_range_regex(uint64_t(lo), uint64_t(hi)) + "$";
    if (hi < 0) {
        const uint64_t ulo = uint64_t(-(hi + 1)) + 1ull;
        const uint64_t uhi = uint64_t(-(lo + 1)) + 1ull;
        return "^-" + build_pos_int_range_regex(ulo, uhi) + "$";
    }
    const uint64_t uneg = uint64_t(-(lo + 1)) + 1ull;
    return "^(-" + build_pos_int_range_regex(1ull, uneg) + "|" + build_pos_int_range_regex(0ull, uint64_t(hi)) + ")$";
}

} // namespace q38gram
