// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Comprehensive host unit tests for Track 6 JSON Schema & Qwen3.8 XML tool grammar engine:
// schema coverage, recursive $ref, regex DFA, integer ranges, <think> budget, tool_choice modes,
// MTP speculative clone/rollback, invalid-schema HTTP 400 errors, and mask-build speed!
#pragma once

#include <chrono>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen38_grammar_mask.h"
#include "qwen38_grammar_tools.h"

namespace q38gram_test {

using namespace q38gram;

struct SyntheticVocab {
    VocabGrammarIndex idx;
    GrammarTokenIds ids;
    int32_t tok_of_byte[256]{};
    std::vector<std::pair<std::string, int32_t>> multi;

    SyntheticVocab() {
        std::vector<std::string> pieces;
        // 0..255: every single byte as a BPE piece!
        for (int b = 0; b < 256; ++b) {
            tok_of_byte[b] = b;
            pieces.push_back(std::string(1u, char(b)));
        }
        // Add common multi-byte BPE tokens (whitespace-prefixed, quote-ending, XML fragments, words)
        const char *extras[] = {"  \"", "\",", "\"\n", "\": ", "true", "false", "null", "hello", " world",
                                "<function=", "<parameter=", "</parameter>", "</function>", "\n\n", "  {",
                                "\xC3\xA9", "\xC3", "\xA9", "Paris", "celsius", "123", "<tool_call>",
                                " 2", " 0", " ,", "\\<tool_call>", "\\</parameter>"};
        for (const char *s : extras) {
            multi.push_back({s, int32_t(pieces.size())});
            pieces.push_back(s);
        }
        ids.eot = int32_t(pieces.size()); pieces.push_back("<|endoftext|>");
        ids.im_end = int32_t(pieces.size()); pieces.push_back("<|im_end|>");
        ids.think_start = int32_t(pieces.size()); pieces.push_back("<think>");
        ids.think_end = int32_t(pieces.size()); pieces.push_back("</think>");
        ids.tool_start = int32_t(pieces.size()); pieces.push_back("<tool_call>");
        ids.tool_end = int32_t(pieces.size()); pieces.push_back("</tool_call>");
        const std::vector<int32_t> sp = {ids.eot, ids.im_end, ids.think_start, ids.think_end, ids.tool_start, ids.tool_end};
        // 4 chips x 8 strips/chip = 512 vocab slots (matches exact 4ch ShardedStripMask layout!).
        idx.build(pieces, sp, ids, 4u, 8u);
    }

    bool accepts_tokens(std::shared_ptr<GrammarProgram> prog, const std::vector<int32_t> &toks,
                        bool check_mask_each_step = true) const {
        GrammarState st = GrammarState::make_initial(std::move(prog));
        std::vector<uint16_t> mask(idx.mask_u16_count(), 0u);
        for (int32_t t : toks) {
            if (check_mask_each_step) {
                const uint32_t cnt = compute_allow_mask(idx, st, mask.data());
                if (cnt == 0u) return false;
                if (!idx.get_mask_bit_raw(mask.data(), t)) return false;
            }
            if (!step_grammar_token(idx, st, t)) return false;
        }
        return st.phase == ThinkPhase::Done;
    }

    std::vector<int32_t> bytes_to_toks(std::string_view s, bool add_eos = true) const {
        std::vector<int32_t> out;
        for (unsigned char c : s) out.push_back(tok_of_byte[c]);
        if (add_eos) out.push_back(ids.im_end);
        return out;
    }

    int32_t find_multi(std::string_view s) const {
        for (const auto &kv : multi) if (kv.first == s) return kv.second;
        throw std::runtime_error("missing multi token");
    }
};

inline void expect_req_error(const char *label, const std::function<void()> &fn) {
    bool threw = false;
    try { fn(); } catch (const RequestError &) { threw = true; }
    if (!threw) throw std::runtime_error(std::string("expected RequestError for: ") + label);
}

inline void run_all_grammar_tests() {
    SyntheticVocab sv;
    auto check_acc = [&](const char *tag, std::shared_ptr<GrammarProgram> p, std::string_view s, bool want) {
        const bool got = sv.accepts_tokens(p, sv.bytes_to_toks(s));
        if (got != want) throw std::runtime_error(std::string("grammar mismatch [") + tag + "] on: " + std::string(s));
    };

    // 1. Nested object + required + optional + additionalProperties:false + nullable + enum + const + array bounds
    {
        const Json sc = parse_json(R"({
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 2, "maxLength": 10},
                "role": {"type": "string", "enum": ["admin", "user"]},
                "ver": {"const": 2},
                "age": {"type": ["integer", "null"], "minimum": 0, "maximum": 120},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
                "active": {"type": "boolean"}
            },
            "required": ["name", "role", "ver", "tags"],
            "additionalProperties": false
        })");
        auto p = compile_json_schema(sc, false);
        check_acc("obj-full", p, R"({"name":"Ada","role":"admin","ver":2,"age":36,"tags":["a","b"],"active":true})", true);
        check_acc("obj-opt-null", p, R"({"name":"Jo","role":"user","ver":2,"age":null,"tags":["x"]})", true);
        check_acc("obj-opt-skip", p, R"({"name":"Jo","role":"user","ver":2,"tags":["x"]})", true);
        check_acc("obj-utf8-esc", p, "{\"name\":\"\\u0041\xC3\xA9\",\"role\":\"user\",\"ver\":2,\"tags\":[\"a\\\"b\"]}", true);
        check_acc("obj-bad-enum", p, R"({"name":"Ada","role":"guest","ver":2,"tags":["a"]})", false);
        check_acc("obj-bad-age", p, R"({"name":"Ada","role":"user","ver":2,"age":121,"tags":["a"]})", false);
        check_acc("obj-minItems", p, R"({"name":"Ada","role":"user","ver":2,"tags":[]})", false);
        check_acc("obj-maxItems", p, R"({"name":"Ada","role":"user","ver":2,"tags":["a","b","c"]})", false);
        check_acc("obj-extra-prop", p, R"({"name":"Ada","role":"user","ver":2,"tags":["a"],"extra":1})", false);
        check_acc("obj-minLen", p, R"({"name":"A","role":"user","ver":2,"tags":["a"]})", false);
    }

    // 2. Recursive $ref / $defs + anyOf + pattern + format + additionalProperties subschema
    {
        const Json sc = parse_json(R"({
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "pattern": "^[A-Z]{2}-[0-9]{3}$"},
                        "date": {"type": "string", "format": "date"},
                        "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]},
                        "meta": {"type": "object", "additionalProperties": {"type": "integer", "minimum": -50, "maximum": 50}}
                    },
                    "required": ["id", "date", "next"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/Node"
        })");
        auto p = compile_json_schema(sc, false);
        check_acc("rec-1", p, R"({"id":"AB-123","date":"2026-12-02","next":null})", true);
        check_acc("rec-2", p, R"({"id":"AB-123","date":"2026-12-02","next":{"id":"CD-456","date":"2025-01-09","next":null,"meta":{"k":-42,"m":50}}})", true);
        check_acc("rec-bad-pat", p, R"({"id":"ab-123","date":"2026-12-02","next":null})", false);
        check_acc("rec-bad-date", p, R"({"id":"AB-123","date":"2026-1-2","next":null})", false);
        check_acc("rec-bad-meta", p, R"({"id":"AB-123","date":"2026-12-02","next":null,"meta":{"k":51}})", false);
    }

    // 3. <think>...</think> wrapper + think_budget + MTP speculative clone/rollback!
    {
        const Json sc = parse_json(R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})");
        auto p = compile_json_schema(sc, true, 3u);
        std::vector<int32_t> seq = {sv.ids.think_start, sv.tok_of_byte['h'], sv.tok_of_byte['i'], sv.ids.think_end,
                                    sv.find_multi("\n\n")};
        auto body = sv.bytes_to_toks(R"({"ok":true})");
        seq.insert(seq.end(), body.begin(), body.end());
        if (!sv.accepts_tokens(p, seq)) throw std::runtime_error("<think> valid sequence rejected");
        // Verify think_budget=3 forces </think> after 3 reasoning tokens!
        GrammarState st = GrammarState::make_initial(p);
        std::vector<uint16_t> mask(sv.idx.mask_u16_count(), 0u);
        for (int32_t t : {sv.ids.think_start, sv.tok_of_byte['a'], sv.tok_of_byte['b'], sv.tok_of_byte['c']})
            if (!step_grammar_token(sv.idx, st, t)) throw std::runtime_error("think budget step fail");
        const uint32_t cnt = compute_allow_mask(sv.idx, st, mask.data());
        if (cnt != 1u || !sv.idx.get_mask_bit_raw(mask.data(), sv.ids.think_end))
            throw std::runtime_error("think_budget failed to force </think>");
        // Verify MTP clone + rollback parity
        GrammarState base = GrammarState::make_initial(compile_json_schema(sc, false));
        GrammarState spec = base;
        for (int32_t t : sv.bytes_to_toks(R"({"ok":true})", false)) {
            if (!step_grammar_token(sv.idx, spec, t)) throw std::runtime_error("mtp spec step fail");
        }
        // Rollback to base + first 6 bytes (`{"ok":`) + `false}`
        for (int32_t t : sv.bytes_to_toks(R"({"ok":false})", true)) {
            if (!step_grammar_token(sv.idx, base, t)) throw std::runtime_error("mtp rollback commit fail");
        }
        if (base.phase != ThinkPhase::Done) throw std::runtime_error("mtp rollback did not finish");
    }

    // 4. Qwen3.8 XML Tool Calling: none / auto / required / named / parallel_tool_calls + typed parser!
    {
        const std::string tools_json = R"([
            {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}},
            {"type":"function","function":{"name":"calc","parameters":{"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"number"}},"required":["x","y"]}}}
        ])";
        auto mk_spec = [&](const std::string &tc_field, bool par) {
            const Json req = parse_json(std::string("{\"tools\":") + tools_json + ",\"tool_choice\":" + tc_field +
                                        ",\"parallel_tool_calls\":" + (par ? "true" : "false") + "}");
            return parse_grammar_spec(req, true);
        };
        // 4a. tool_choice = "none" forbids tool_start AND literal "<tool_call>"
        auto p_none = compile_grammar_spec(mk_spec("\"none\"", true), sv.ids, false);
        check_acc("tc-none-text", p_none, "Just plain text answer.", true);
        if (sv.accepts_tokens(p_none, {sv.ids.tool_start, sv.ids.im_end}))
            throw std::runtime_error("tool_choice=none allowed <tool_call> token");
        check_acc("tc-none-lit", p_none, "Try <tool_call> now", false);

        // 4b. tool_choice = "required" + parallel=false
        auto p_req1 = compile_grammar_spec(mk_spec("\"required\"", false), sv.ids, false);
        check_acc("tc-req-text-reject", p_req1, "Plain text", false);
        auto mk_call = [&](std::string_view inner) {
            std::vector<int32_t> v = {sv.ids.tool_start};
            auto mid = sv.bytes_to_toks(inner, false);
            v.insert(v.end(), mid.begin(), mid.end());
            v.push_back(sv.ids.tool_end);
            return v;
        };
        auto c1 = mk_call("\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n");
        c1.push_back(sv.ids.im_end);
        if (!sv.accepts_tokens(p_req1, c1)) throw std::runtime_error("tc-req valid XML call rejected");
        auto c_bad_enum = mk_call("\n<function=get_weather>\n<parameter=city>Paris</parameter>\n<parameter=unit>kelvin</parameter>\n</function>\n");
        c_bad_enum.push_back(sv.ids.im_end);
        if (sv.accepts_tokens(p_req1, c_bad_enum)) throw std::runtime_error("tc-req invalid enum accepted");
        // Verify parallel_tool_calls=false rejects second tool call!
        auto c_two = mk_call("\n<function=calc>\n<parameter=x>3</parameter>\n<parameter=y>1.5</parameter>\n</function>\n");
        auto c_two_b = mk_call("\n<function=calc>\n<parameter=x>4</parameter>\n<parameter=y>2.5</parameter>\n</function>\n");
        c_two.insert(c_two.end(), c_two_b.begin(), c_two_b.end());
        c_two.push_back(sv.ids.im_end);
        if (sv.accepts_tokens(p_req1, c_two)) throw std::runtime_error("parallel_tool_calls=false allowed 2 calls");
        auto p_req_par = compile_grammar_spec(mk_spec("\"required\"", true), sv.ids, false);
        if (!sv.accepts_tokens(p_req_par, c_two)) throw std::runtime_error("parallel_tool_calls=true rejected 2 calls");

        // 4c. tool_choice = named("calc") rejects get_weather
        auto p_named = compile_grammar_spec(mk_spec("{\"type\":\"function\",\"function\":{\"name\":\"calc\"}}", false), sv.ids, false);
        if (sv.accepts_tokens(p_named, c1)) throw std::runtime_error("named tool_choice allowed wrong function");
        auto c_calc = mk_call("\n<function=calc>\n<parameter=x>7</parameter>\n<parameter=y>-2.5</parameter>\n</function>\n");
        c_calc.push_back(sv.ids.im_end);
        if (!sv.accepts_tokens(p_named, c_calc)) throw std::runtime_error("named tool_choice rejected calc");

        // 4d. tool_choice = "auto" accepts BOTH plain text AND tool call!
        auto p_auto = compile_grammar_spec(mk_spec("\"auto\"", true), sv.ids, false);
        check_acc("tc-auto-text", p_auto, "No tool needed.", true);
        if (!sv.accepts_tokens(p_auto, c1)) throw std::runtime_error("tc-auto rejected valid tool call");

        // 4e. Schema-aware XML reply parser preserves string-typed "123" as JSON string!
        const auto sp_tools = mk_spec("\"auto\"", true).tools;
        const auto pr = parse_qwen38_reply_with_tools(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\n123\n</parameter>\n</function>\n</tool_call>", sp_tools);
        if (pr.tool_calls.size() != 1u || pr.tool_calls[0].arguments_json != R"({"city":"123"})")
            throw std::runtime_error("schema-aware XML parser coerced string param: " +
                                     (pr.tool_calls.empty() ? "" : pr.tool_calls[0].arguments_json));
    }

    // 5. Negative HTTP 400 validation & Audit regression tests
    expect_req_error("unsupported not", []() { compile_json_schema(parse_json(R"({"not":{"type":"string"}})"), false); });
    expect_req_error("unsupported if", []() { compile_json_schema(parse_json(R"({"if":{"type":"string"},"then":{"minLength":1}})"), false); });
    expect_req_error("external ref", []() { compile_json_schema(parse_json(R"({"$ref":"https://example.com/a.json"})"), false); });
    expect_req_error("cyclic unsatisfiable ref", []() { compile_json_schema(parse_json(R"({"$defs":{"A":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"})"), false); });
    expect_req_error("lookahead pattern", []() { compile_json_schema(parse_json(R"({"type":"string","pattern":"^(?=a)a$"})"), false); });
    expect_req_error("required no tools", []() { parse_grammar_spec(parse_json(R"({"tool_choice":"required"})"), true); });
    expect_req_error("unknown named tool", []() {
        parse_grammar_spec(parse_json(R"({"tools":[{"type":"function","function":{"name":"a"}}],"tool_choice":{"type":"function","function":{"name":"b"}}})"), true);
    });
    // Audit B-C3, B-H4..H7: Regex wrapper breakout, lazy/chained quantifiers, bad escapes, wide int range
    expect_req_error("rx breakout )(", []() { RegexCompiler::compile(")("); });
    expect_req_error("rx breakout a)|(b", []() { RegexCompiler::compile("a)|(b"); });
    expect_req_error("rx trailing bs", []() { RegexCompiler::compile("a)\\"); });
    expect_req_error("rx chained quant", []() { RegexCompiler::compile("^a**$"); });
    expect_req_error("rx unsupported \\x", []() { RegexCompiler::compile("^\\x41$"); });
    expect_req_error("rx empty bracket", []() { RegexCompiler::compile("^[]$"); });
    {
        auto p_alt = compile_json_schema(parse_json(R"({"type":"string","pattern":"^foo|bar$"})"), false);
        check_acc("rx-alt-l", p_alt, R"("foo123")", true);
        check_acc("rx-alt-r", p_alt, R"("123bar")", true);
        auto p_lazy = compile_json_schema(parse_json(R"({"type":"string","pattern":"^a+?$", "minLength": 1})"), false);
        check_acc("rx-lazy-empty", p_lazy, R"("")", false);
        check_acc("rx-lazy-ok", p_lazy, R"("aa")", true);
        auto p_wide = compile_json_schema(parse_json(R"({"type":"integer","minimum":-888888888888,"maximum":888888888888})"), false);
        check_acc("int-wide-ok", p_wide, "-888888888888", true);
    }
    // Audit B-C1: Unbounded array with minItems==0 accepts [], [1], [1,2] and rejects [,1]
    {
        auto p_arr = compile_json_schema(parse_json(R"({"type":"array","items":{"type":"integer"}})"), false);
        check_acc("arr-empty", p_arr, "[]", true);
        check_acc("arr-one", p_arr, "[1]", true);
        check_acc("arr-two", p_arr, "[1, 2]", true);
        check_acc("arr-lead-comma", p_arr, "[, 1]", false);
    }
    // Audit A-C1 & A-H3: Exhaustive mask-soundness invariant on `{"a": 1` (must NOT allow " 2"!) & `\<tool_call>` in FreeText!
    {
        auto p_int = compile_json_schema(parse_json(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"],"additionalProperties":false})"), false);
        GrammarState st = GrammarState::make_initial(p_int);
        for (int32_t t : sv.bytes_to_toks(R"({"a": 1)", false)) {
            if (!step_grammar_token(sv.idx, st, t)) throw std::runtime_error("soundness prefix step fail");
        }
        std::vector<uint16_t> mask(sv.idx.mask_u16_count(), 0u);
        compute_allow_mask(sv.idx, st, mask.data());
        if (sv.idx.get_mask_bit_raw(mask.data(), sv.find_multi(" 2")))
            throw std::runtime_error("Audit A-C1 regression: mask allowed ' 2' after integer!");
        for (int32_t tid = 0; tid < int32_t(sv.idx.num_tokens()); ++tid) {
            GrammarState cp = st;
            const bool step_ok = step_grammar_token(sv.idx, cp, tid);
            const bool mask_ok = sv.idx.get_mask_bit_raw(mask.data(), tid);
            if (mask_ok != step_ok)
                throw std::runtime_error("Audit A-C1 soundness/completeness mismatch on tid=" + std::to_string(tid));
        }
        auto p_none2 = compile_grammar_spec(
            parse_grammar_spec(parse_json(R"({"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"none"})"), true),
            sv.ids, false);
        GrammarState st_ft = GrammarState::make_initial(p_none2);
        compute_allow_mask(sv.idx, st_ft, mask.data());
        if (sv.idx.get_mask_bit_raw(mask.data(), sv.find_multi("\\<tool_call>")))
            throw std::runtime_error("Audit A-H3 regression: mask allowed \\<tool_call> in FreeText!");
    }
    // Audit B-C2, B-H8..H10, B-M19..M23: deep $ref chain, dup allOf, sibling kw, empty interval, unsatisfiable pattern, RFC6901 array ref
    expect_req_error("deep ref chain", []() {
        std::string s = "{\"$ref\":\"#/$defs/r0\",\"$defs\":{";
        for (int i = 0; i < 160; ++i) {
            if (i) s += ",";
            s += "\"r" + std::to_string(i) + "\":";
            s += (i + 1 < 160) ? ("{\"$ref\":\"#/$defs/r" + std::to_string(i + 1) + "\"}") : "{\"type\":\"null\"}";
        }
        s += "}}";
        compile_json_schema(parse_json(s), false);
    });
    expect_req_error("dup allOf prop", []() {
        compile_json_schema(parse_json(R"({"allOf":[{"properties":{"x":{"type":"string"}}},{"properties":{"x":{"type":"string"}}}]})"), false);
    });
    expect_req_error("sibling kw on anyOf", []() {
        compile_json_schema(parse_json(R"({"type":"object","properties":{"a":{"type":"string"}},"anyOf":[{"required":["a"]}]})"), false);
    });
    expect_req_error("empty excl interval", []() {
        compile_json_schema(parse_json(R"({"type":"number","exclusiveMinimum":5,"exclusiveMaximum":5})"), false);
    });
    expect_req_error("unsatisfiable pattern+minLength", []() {
        compile_json_schema(parse_json(R"({"type":"string","pattern":"^ab$","minLength":5})"), false);
    });
    {
        auto p_arr_ref = compile_json_schema(parse_json(R"({"anyOf":[{"type":"integer"},{"type":"array","items":{"$ref":"#/anyOf/0"}}]})"), false);
        check_acc("rfc6901-arr-ref", p_arr_ref, "[1, 2, 3]", true);
    }
    // Audit B-H12 & B-H13: nullable string tool param (no double-quoting) & <tool_call> inside <think> non-desync!
    {
        const auto sp = parse_grammar_spec(parse_json(R"({"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"s":{"type":["string","null"]},"n":{"type":"integer"}},"required":["s","n"]}}}]})"), true);
        const auto pr = parse_qwen38_reply_with_tools(
            "<think>Maybe <tool_call><function=f><parameter=s>\"bad\"</parameter><parameter=n>9</parameter></function></tool_call></think>\n"
            "<tool_call>\n<function=f>\n<parameter=s>\n\"ok\"\n</parameter>\n<parameter=n>\n42\n</parameter>\n</function>\n</tool_call>",
            sp.tools);
        if (pr.tool_calls.size() != 1u || pr.tool_calls[0].arguments_json != R"({"s":"ok","n":42})")
            throw std::runtime_error("Audit B-H12/H13 tool parser regression: " +
                                     (pr.tool_calls.empty() ? "" : pr.tool_calls[0].arguments_json));
    }

    // 6. Full 248K-scale synthetic vocab mask latency sanity (< 0.5 ms/step across JSON states!)
    {
        std::vector<std::string> big_v(248044u);
        for (size_t i = 0u; i < big_v.size(); ++i) {
            if (i < 128u) big_v[i] = std::string(1u, char(i));
            else if (i % 4u == 0u) big_v[i] = " w" + std::to_string(i);
            else if (i % 7u == 0u) big_v[i] = "tok_" + std::to_string(i);
            else big_v[i] = "abc" + std::to_string(i % 997u);
        }
        big_v.resize(248077u);
        GrammarTokenIds gids{};
        big_v[size_t(gids.eot)] = "<|endoftext|>";
        big_v[size_t(gids.im_end)] = "<|im_end|>";
        big_v[size_t(gids.think_start)] = "<think>";
        big_v[size_t(gids.think_end)] = "</think>";
        big_v[size_t(gids.tool_start)] = "<tool_call>";
        big_v[size_t(gids.tool_end)] = "</tool_call>";
        VocabGrammarIndex big_idx;
        big_idx.build(big_v, {gids.eot, gids.im_end, gids.think_start, gids.think_end, gids.tool_start, gids.tool_end},
                      gids, 4u, 3880u);
        const Json sc = parse_json(R"({"type":"object","properties":{"city":{"type":"string"},"temp":{"type":"integer"}},"required":["city","temp"],"additionalProperties":false})");
        GrammarState st = GrammarState::make_initial(compile_json_schema(sc, false));
        std::vector<uint16_t> mask(big_idx.mask_u16_count(), 0u);
        const std::string sample = R"({"city":"Paris","temp":22})";
        const auto t0 = std::chrono::steady_clock::now();
        for (unsigned char c : sample) {
            compute_allow_mask(big_idx, st, mask.data());
            if (!step_grammar_token(big_idx, st, int32_t(c))) throw std::runtime_error("248K step fail");
        }
        compute_allow_mask(big_idx, st, mask.data());
        const double avg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
                              double(sample.size() + 1u);
        std::printf("qwen38_grammar: ALL PASS (nested/ref/regex/ranges/think/xml-tools/MTP-rollback/400s, 248K avg_mask=%.3f ms/step)\n", avg_ms);
        if (avg_ms > 0.5) throw std::runtime_error("248K grammar mask avg latency > 0.5 ms/step");
    }
}

} // namespace q38gram_test
