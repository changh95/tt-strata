// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Clean-room JSON Schema Draft 2020-12 -> `GrammarProgram` compiler supporting:
// object/properties/required/additionalProperties, array/items/prefixItems/minItems/maxItems,
// string/minLength/maxLength/pattern/format, number/integer/minimum/maximum, boolean, null,
// enum, const, anyOf/oneOf/allOf, nullable type arrays, and recursive `$ref`/`$defs`/`definitions`.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "json.h"
#include "qwen38_grammar_ir.h"

namespace q38gram {

class JsonSchemaCompiler {
  public:
    explicit JsonSchemaCompiler(GrammarProgram &prog, const Json &root_doc) : prog_(prog), root_(root_doc) {
        init_primitives();
    }

    uint32_t compile(const Json &schema, uint32_t depth = 0u) {
        if (depth > 128u) throw RequestError("JSON schema exceeds maximum nesting/reference depth (128)");
        check_unsupported(schema);
        auto check_no_val_siblings = [&](const char *primary, bool allow_type) {
            static const char *kValKw[] = {"properties", "required", "additionalProperties", "items", "prefixItems",
                                           "minItems", "maxItems", "minLength", "maxLength", "pattern", "format",
                                           "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "anyOf",
                                           "oneOf", "allOf", "$ref", "const", "enum"};
            for (const char *k : kValKw) {
                if (std::string_view(k) == primary) continue;
                if (schema.find(k) != nullptr)
                    throw RequestError(std::string("unsupported sibling keyword '") + k + "' alongside '" + primary + "'");
            }
            if (!allow_type && schema.find("type") != nullptr)
                throw RequestError(std::string("unsupported sibling keyword 'type' alongside '") + primary + "'");
        };
        if (const Json *ref = schema.find("$ref")) {
            if (ref->type != Json::Type::string) throw RequestError("$ref must be a string");
            check_no_val_siblings("$ref", false);
            return resolve_ref(ref->text, depth + 1u);
        }
        if (const Json *c = schema.find("const")) {
            check_no_val_siblings("const", true);
            return compile_const(*c, depth + 1u);
        }
        if (const Json *en = schema.find("enum")) {
            if (en->type != Json::Type::array || en->items.empty())
                throw RequestError("enum must be a non-empty array");
            check_no_val_siblings("enum", true);
            const uint32_t r = prog_.new_rule();
            for (const auto &v : en->items) {
                const uint32_t vr = compile_const(v, depth + 1u);
                prog_.add_alt(r, Alt{{prog_.make_ref(vr)}});
            }
            return r;
        }
        if (const Json *ao = schema.find("anyOf")) { check_no_val_siblings("anyOf", false); return compile_union(*ao, "anyOf", depth + 1u); }
        if (const Json *oo = schema.find("oneOf")) { check_no_val_siblings("oneOf", false); return compile_union(*oo, "oneOf", depth + 1u); }
        if (const Json *al = schema.find("allOf")) { check_no_val_siblings("allOf", false); return compile_all_of(*al, depth + 1u); }

        if (const Json *tp = schema.find("type")) {
            if (tp->type == Json::Type::string) return compile_typed(schema, tp->text, depth + 1u);
            if (tp->type == Json::Type::array && !tp->items.empty()) {
                const uint32_t r = prog_.new_rule();
                for (const auto &it : tp->items) {
                    if (it.type != Json::Type::string) throw RequestError("type array entries must be strings");
                    const uint32_t br = compile_typed(schema, it.text, depth + 1u);
                    prog_.add_alt(r, Alt{{prog_.make_ref(br)}});
                }
                return r;
            }
            throw RequestError("schema 'type' must be a string or non-empty string array");
        }
        if (schema.find("properties") || schema.find("required") || schema.find("additionalProperties"))
            return compile_object(schema, depth + 1u);
        if (schema.find("items") || schema.find("prefixItems") || schema.find("minItems") || schema.find("maxItems"))
            return compile_array(schema, depth + 1u);
        if (schema.find("pattern") || schema.find("format") || schema.find("minLength") || schema.find("maxLength"))
            return compile_string(schema);
        if (schema.find("minimum") || schema.find("maximum") || schema.find("exclusiveMinimum") ||
            schema.find("exclusiveMaximum"))
            return compile_number(schema, false);
        return r_any_;
    }

    uint32_t ws_rule() const { return r_ws_; }
    uint32_t any_rule() const { return r_any_; }

    static void check_unsupported(const Json &s) {
        if (s.type != Json::Type::object) throw RequestError("JSON schema node must be an object");
        static const char *kBad[] = {"not", "if", "then", "else", "dependentRequired", "dependentSchemas",
                                     "dependencies", "patternProperties", "contains", "propertyNames",
                                     "unevaluatedProperties", "unevaluatedItems", "multipleOf", "minProperties",
                                     "maxProperties", "additionalItems"};
        for (const char *k : kBad) {
            if (s.find(k) != nullptr) throw RequestError(std::string("unsupported JSON Schema keyword '") + k + "'");
        }
        if (const Json *ui = s.find("uniqueItems")) {
            if (ui->type != Json::Type::boolean) throw RequestError("uniqueItems must be a boolean");
            if (ui->boolean) throw RequestError("unsupported JSON Schema keyword 'uniqueItems: true'");
        }
    }

    static uint32_t parse_bound(const Json *j, const char *name, uint32_t max_allowed) {
        if (!j) return 0xFFFFFFFFu;
        if (j->type != Json::Type::number || !std::isfinite(j->number) || j->number < 0.0 ||
            std::floor(j->number) != j->number || j->number > double(max_allowed))
            throw RequestError(std::string("invalid ") + name);
        return uint32_t(j->number);
    }

    static bool dfa_has_len_in_range(const ByteDfa &dfa, uint32_t min_l, uint32_t max_l) {
        const size_t n = dfa.trans.size();
        const uint32_t cap = std::min<uint32_t>(max_l, uint32_t(n) + min_l + 4u);
        std::vector<uint8_t> cur(n, 0u), nxt(n, 0u);
        cur[dfa.start] = 1u;
        for (uint32_t len = 0u; len <= cap; ++len) {
            if (len >= min_l) {
                for (size_t s = 0u; s < n; ++s) if (cur[s] && dfa.is_accept(uint16_t(s))) return true;
            }
            if (len == cap) break;
            std::fill(nxt.begin(), nxt.end(), 0u);
            bool any = false;
            for (size_t s = 0u; s < n; ++s) {
                if (!cur[s]) continue;
                for (uint32_t b = 0u; b < 256u; ++b) {
                    const uint16_t t = dfa.trans[s][b];
                    if (t != ByteDfa::kDead) { nxt[t] = 1u; any = true; }
                }
            }
            if (!any) break;
            cur.swap(nxt);
        }
        return false;
    }

  private:
    GrammarProgram &prog_;
    const Json &root_;
    std::unordered_map<std::string, uint32_t> ref_cache_;
    uint32_t r_ws_ = 0u, r_null_ = 0u, r_bool_ = 0u, r_int_ = 0u, r_num_ = 0u, r_str_ = 0u;
    uint32_t r_any_obj_ = 0u, r_any_arr_ = 0u, r_any_ = 0u;

    void init_primitives() {
        ByteSet ws; ws.set(' '); ws.set('\t'); ws.set('\n');
        r_ws_ = prog_.new_rule();
        prog_.rules[r_ws_].alts.push_back(Alt{{prog_.make_cs(ws, 0u, 12u)}}); // Bounded <=12 B WS prevents WS-loop degeneracy!

        r_null_ = prog_.new_rule();
        prog_.rules[r_null_].alts.push_back(Alt{{prog_.make_lit("null")}});

        r_bool_ = prog_.new_rule();
        prog_.rules[r_bool_].alts.push_back(Alt{{prog_.make_lit("true")}});
        prog_.rules[r_bool_].alts.push_back(Alt{{prog_.make_lit("false")}});

        r_int_ = prog_.new_rule();
        prog_.rules[r_int_].alts.push_back(Alt{{prog_.make_dfa(RegexCompiler::compile("^-?(0|[1-9][0-9]*)$"), false)}});

        r_num_ = prog_.new_rule();
        prog_.rules[r_num_].alts.push_back(
            Alt{{prog_.make_dfa(RegexCompiler::compile("^-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?$"), false)}});

        r_str_ = prog_.new_rule();
        prog_.rules[r_str_].alts.push_back(Alt{{prog_.make_lit("\""), Elem{ElemKind::JsonString, 0u, 0u, 0u, 0xFFFFFFFFu}}});

        r_any_ = prog_.new_rule();
        r_any_obj_ = prog_.new_rule();
        r_any_arr_ = prog_.new_rule();

        // Generic object: { ws (pair (ws , ws pair)* ws)? }
        const uint32_t pair = prog_.new_rule();
        prog_.rules[pair].alts.push_back(
            Alt{{prog_.make_ref(r_str_), prog_.make_ref(r_ws_), prog_.make_lit(":"), prog_.make_ref(r_ws_), prog_.make_ref(r_any_)}});
        const uint32_t ptail = prog_.new_rule();
        prog_.rules[ptail].alts.push_back(Alt{{}});
        prog_.rules[ptail].alts.push_back(
            Alt{{prog_.make_ref(r_ws_), prog_.make_lit(","), prog_.make_ref(r_ws_), prog_.make_ref(pair), prog_.make_ref(ptail)}});
        prog_.rules[r_any_obj_].alts.push_back(Alt{{prog_.make_lit("{"), prog_.make_ref(r_ws_), prog_.make_lit("}")}});
        prog_.rules[r_any_obj_].alts.push_back(Alt{{prog_.make_lit("{"), prog_.make_ref(r_ws_), prog_.make_ref(pair),
                                                    prog_.make_ref(ptail), prog_.make_ref(r_ws_), prog_.make_lit("}")}});

        // Generic array: [ ws (any (ws , ws any)* ws)? ]
        const uint32_t atail = prog_.new_rule();
        prog_.rules[atail].alts.push_back(Alt{{}});
        prog_.rules[atail].alts.push_back(
            Alt{{prog_.make_ref(r_ws_), prog_.make_lit(","), prog_.make_ref(r_ws_), prog_.make_ref(r_any_), prog_.make_ref(atail)}});
        prog_.rules[r_any_arr_].alts.push_back(Alt{{prog_.make_lit("["), prog_.make_ref(r_ws_), prog_.make_lit("]")}});
        prog_.rules[r_any_arr_].alts.push_back(Alt{{prog_.make_lit("["), prog_.make_ref(r_ws_), prog_.make_ref(r_any_),
                                                    prog_.make_ref(atail), prog_.make_ref(r_ws_), prog_.make_lit("]")}});

        for (uint32_t sub : {r_null_, r_bool_, r_num_, r_str_, r_any_obj_, r_any_arr_})
            prog_.rules[r_any_].alts.push_back(Alt{{prog_.make_ref(sub)}});
    }

    const Json &lookup_pointer(std::string_view ref) const {
        if (ref.empty() || ref[0] != '#')
            throw RequestError("external $ref '" + std::string(ref) + "' is not supported (local '#/$defs/...' only)");
        const Json *cur = &root_;
        size_t i = 1u;
        while (i < ref.size()) {
            if (ref[i] != '/') throw RequestError("invalid $ref JSON pointer: " + std::string(ref));
            ++i;
            const size_t next = ref.find('/', i);
            std::string seg(ref.substr(i, next == std::string_view::npos ? ref.size() - i : next - i));
            std::string dec;
            for (size_t k = 0u; k < seg.size(); ++k) {
                if (seg[k] == '~') {
                    if (k + 1u >= seg.size() || (seg[k + 1u] != '0' && seg[k + 1u] != '1'))
                        throw RequestError("invalid '~' escape in $ref JSON pointer: " + std::string(ref));
                    dec.push_back(seg[k + 1u] == '1' ? '/' : '~');
                    ++k;
                } else dec.push_back(seg[k]);
            }
            if (cur->type == Json::Type::object) {
                cur = cur->find(dec);
                if (!cur) throw RequestError("unresolved $ref: " + std::string(ref));
            } else if (cur->type == Json::Type::array) {
                if (dec.empty() || (dec.size() > 1u && dec[0] == '0'))
                    throw RequestError("invalid array index in $ref: " + std::string(ref));
                size_t idx = 0u;
                for (char ch : dec) {
                    if (ch < '0' || ch > '9') throw RequestError("invalid array index in $ref: " + std::string(ref));
                    idx = idx * 10u + size_t(ch - '0');
                    if (idx >= cur->items.size()) throw RequestError("out-of-range array $ref: " + std::string(ref));
                }
                cur = &cur->items[idx];
            } else {
                throw RequestError("unresolved $ref: " + std::string(ref));
            }
            if (next == std::string_view::npos) break;
            i = next;
        }
        return *cur;
    }

    uint32_t resolve_ref(const std::string &ref, uint32_t depth) {
        if (depth > 128u) throw RequestError("$ref chain exceeds maximum depth (128)");
        if (auto it = ref_cache_.find(ref); it != ref_cache_.end()) return it->second;
        const Json &target = lookup_pointer(ref);
        const uint32_t placeholder = prog_.new_rule();
        ref_cache_[ref] = placeholder; // Pre-register for recursive $ref!
        const uint32_t compiled = compile(target, depth + 1u);
        prog_.add_alt(placeholder, Alt{{prog_.make_ref(compiled)}});
        return placeholder;
    }

    uint32_t compile_union(const Json &arr, const char *kw, uint32_t depth) {
        if (arr.type != Json::Type::array || arr.items.empty())
            throw RequestError(std::string(kw) + " must be a non-empty array");
        const uint32_t r = prog_.new_rule();
        for (const auto &sub : arr.items) {
            const uint32_t sr = compile(sub, depth + 1u);
            prog_.add_alt(r, Alt{{prog_.make_ref(sr)}});
        }
        return r;
    }

    uint32_t compile_all_of(const Json &arr, uint32_t depth) {
        if (arr.type != Json::Type::array || arr.items.empty()) throw RequestError("allOf must be a non-empty array");
        if (arr.items.size() == 1u) return compile(arr.items[0], depth + 1u);
        Json merged;
        merged.type = Json::Type::object;
        Json props; props.type = Json::Type::object;
        Json req; req.type = Json::Type::array;
        std::unordered_set<std::string> seen_props;
        bool has_add_false = false;
        for (const auto &item : arr.items) {
            const Json *s = &item;
            std::unordered_set<std::string> ref_vis;
            while (const Json *ref = s->find("$ref")) {
                if (ref->type != Json::Type::string) throw RequestError("$ref in allOf must be a string");
                if (!ref_vis.insert(ref->text).second) throw RequestError("cyclic $ref inside allOf");
                s = &lookup_pointer(ref->text);
            }
            check_unsupported(*s);
            if (s->find("anyOf") || s->find("oneOf") || s->find("allOf") || s->find("enum") || s->find("const") ||
                s->find("minimum") || s->find("maximum") || s->find("minLength") || s->find("pattern") || s->find("items"))
                throw RequestError("multi-branch allOf only supports merging object schemas");
            if (const Json *tp = s->find("type"); tp && (tp->type != Json::Type::string || tp->text != "object"))
                throw RequestError("multi-branch allOf only supports object schemas");
            if (const Json *p = s->find("properties")) {
                if (p->type != Json::Type::object) throw RequestError("properties inside allOf must be an object");
                for (const auto &kv : p->fields) {
                    if (!seen_props.insert(kv.first).second)
                        throw RequestError("duplicate property '" + kv.first + "' across allOf branches is unsupported");
                    props.fields.push_back(kv);
                }
            }
            if (const Json *rq = s->find("required")) {
                if (rq->type != Json::Type::array) throw RequestError("required inside allOf must be an array");
                for (const auto &it : rq->items) {
                    if (it.type != Json::Type::string) throw RequestError("required entries must be strings");
                    req.items.push_back(it);
                }
            }
            if (const Json *ap = s->find("additionalProperties")) {
                if (ap->type == Json::Type::boolean) { if (!ap->boolean) has_add_false = true; }
                else throw RequestError("schema-valued additionalProperties inside multi-branch allOf is unsupported");
            }
        }
        merged.fields.push_back({"type", Json{Json::Type::string, false, 0.0, "object", {}, {}}});
        merged.fields.push_back({"properties", std::move(props)});
        if (!req.items.empty()) merged.fields.push_back({"required", std::move(req)});
        if (has_add_false) merged.fields.push_back({"additionalProperties", Json{Json::Type::boolean, false, 0.0, "", {}, {}}});
        return compile_object(merged, depth + 1u);
    }

    uint32_t compile_const(const Json &v, uint32_t depth) {
        if (depth > 128u) throw RequestError("const schema exceeds maximum nesting depth");
        if (v.type == Json::Type::null) return r_null_;
        const uint32_t r = prog_.new_rule();
        if (v.type == Json::Type::boolean) { prog_.add_alt(r, Alt{{prog_.make_lit(v.boolean ? "true" : "false")}}); return r; }
        if (v.type == Json::Type::number) {
            std::string s = v.text.empty() ? python_float(v.number) : v.text;
            prog_.add_alt(r, Alt{{prog_.make_lit(s)}});
            return r;
        }
        if (v.type == Json::Type::string) {
            std::string s; append_json(s, v.text);
            prog_.add_alt(r, Alt{{prog_.make_lit(s)}});
            return r;
        }
        if (v.type == Json::Type::array) {
            if (v.items.size() > 512u) throw RequestError("const array exceeds 512 items");
            Alt a; a.elems.push_back(prog_.make_lit("[")); a.elems.push_back(prog_.make_ref(r_ws_));
            for (size_t i = 0u; i < v.items.size(); ++i) {
                if (i) { a.elems.push_back(prog_.make_ref(r_ws_)); a.elems.push_back(prog_.make_lit(",")); a.elems.push_back(prog_.make_ref(r_ws_)); }
                a.elems.push_back(prog_.make_ref(compile_const(v.items[i], depth + 1u)));
            }
            a.elems.push_back(prog_.make_ref(r_ws_)); a.elems.push_back(prog_.make_lit("]"));
            prog_.add_alt(r, std::move(a));
            return r;
        }
        if (v.fields.size() > 512u) throw RequestError("const object exceeds 512 keys");
        Alt a; a.elems.push_back(prog_.make_lit("{")); a.elems.push_back(prog_.make_ref(r_ws_));
        for (size_t i = 0u; i < v.fields.size(); ++i) {
            if (i) { a.elems.push_back(prog_.make_ref(r_ws_)); a.elems.push_back(prog_.make_lit(",")); a.elems.push_back(prog_.make_ref(r_ws_)); }
            std::string k; append_json(k, v.fields[i].first);
            a.elems.push_back(prog_.make_lit(k)); a.elems.push_back(prog_.make_ref(r_ws_));
            a.elems.push_back(prog_.make_lit(":")); a.elems.push_back(prog_.make_ref(r_ws_));
            a.elems.push_back(prog_.make_ref(compile_const(v.fields[i].second, depth + 1u)));
        }
        a.elems.push_back(prog_.make_ref(r_ws_)); a.elems.push_back(prog_.make_lit("}"));
        prog_.add_alt(r, std::move(a));
        return r;
    }

    uint32_t compile_typed(const Json &s, std::string_view t, uint32_t depth) {
        if (t == "null") return r_null_;
        if (t == "boolean") return r_bool_;
        if (t == "integer") return compile_number(s, true);
        if (t == "number") return compile_number(s, false);
        if (t == "string") return compile_string(s);
        if (t == "array") return compile_array(s, depth + 1u);
        if (t == "object") return compile_object(s, depth + 1u);
        throw RequestError("unknown JSON Schema type '" + std::string(t) + "'");
    }

    uint32_t compile_number(const Json &s, bool is_int) {
        const Json *mn = s.find("minimum"), *mx = s.find("maximum");
        const Json *emn = s.find("exclusiveMinimum"), *emx = s.find("exclusiveMaximum");
        if (!mn && !mx && !emn && !emx) return is_int ? r_int_ : r_num_;
        auto req_num = [](const Json *j, const char *kw) -> double {
            if (j->type != Json::Type::number || !std::isfinite(j->number))
                throw RequestError(std::string(kw) + " must be a finite number");
            return j->number;
        };
        double lo = -1e18, hi = 1e18;
        bool has_lo = false, has_hi = false, lo_excl = false, hi_excl = false;
        if (mn) { lo = req_num(mn, "minimum"); has_lo = true; }
        if (emn) {
            const double v = req_num(emn, "exclusiveMinimum");
            const double ev = is_int ? (std::floor(v) + 1.0) : v;
            if (!has_lo || ev > lo || (ev == lo && !is_int)) { lo = ev; lo_excl = !is_int; }
            has_lo = true;
        }
        if (mx) { hi = req_num(mx, "maximum"); has_hi = true; }
        if (emx) {
            const double v = req_num(emx, "exclusiveMaximum");
            const double ev = is_int ? (std::ceil(v) - 1.0) : v;
            if (!has_hi || ev < hi || (ev == hi && !is_int)) { hi = ev; hi_excl = !is_int; }
            has_hi = true;
        }
        if (has_lo && has_hi && (lo > hi || (lo == hi && (lo_excl || hi_excl))))
            throw RequestError("numeric schema has empty valid interval");
        if (is_int) {
            const int64_t ilo = has_lo ? int64_t(std::ceil(std::max(lo, -1e12))) : -1000000000000LL;
            const int64_t ihi = has_hi ? int64_t(std::floor(std::min(hi, 1e12))) : 1000000000000LL;
            if (ilo > ihi) throw RequestError("integer schema has no valid integer in range");
            const uint32_t r = prog_.new_rule();
            const std::string rx = build_int_range_regex(ilo, ihi);
            prog_.add_alt(r, Alt{{prog_.make_dfa(RegexCompiler::compile(rx), false)}});
            return r;
        }
        if (has_lo && lo >= 0.0) {
            const uint32_t r = prog_.new_rule();
            const char *rx = (lo == 0.0 && lo_excl)
                                 ? "^(([1-9][0-9]*(\\.[0-9]+)?)|(0\\.[0-9]*[1-9][0-9]*))([eE][+-]?[0-9]+)?$"
                                 : "^(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?$";
            prog_.add_alt(r, Alt{{prog_.make_dfa(RegexCompiler::compile(rx), false)}});
            return r;
        }
        return r_num_;
    }

    uint32_t compile_string(const Json &s) {
        const uint32_t min_l = s.find("minLength") ? parse_bound(s.find("minLength"), "minLength", 4096u) : 0u;
        const uint32_t max_l = s.find("maxLength") ? parse_bound(s.find("maxLength"), "maxLength", 65535u) : 0xFFFFFFFFu;
        if (min_l > max_l) throw RequestError("string schema minLength > maxLength");
        std::string pat;
        if (const Json *p = s.find("pattern")) {
            if (p->type != Json::Type::string) throw RequestError("pattern must be a string");
            pat = p->text;
        } else if (const Json *f = s.find("format")) {
            if (f->type != Json::Type::string) throw RequestError("format must be a string");
            pat = std::string(RegexCompiler::format_to_pattern(f->text));
        }
        if (pat.empty() && min_l == 0u && max_l == 0xFFFFFFFFu) return r_str_;
        const uint32_t r = prog_.new_rule();
        if (!pat.empty()) {
            ByteDfa dfa = RegexCompiler::compile(pat);
            if (!dfa_has_len_in_range(dfa, min_l, max_l))
                throw RequestError("string schema pattern/format is unsatisfiable for given minLength/maxLength");
            prog_.add_alt(r, Alt{{prog_.make_lit("\""), prog_.make_dfa(std::move(dfa), true, min_l, max_l)}});
        } else {
            prog_.add_alt(r, Alt{{prog_.make_lit("\""), Elem{ElemKind::JsonString, 0u, 0u, min_l, max_l}}});
        }
        return r;
    }

    uint32_t compile_array(const Json &s, uint32_t depth) {
        const uint32_t min_i = s.find("minItems") ? parse_bound(s.find("minItems"), "minItems", 64u) : 0u;
        const uint32_t max_i = s.find("maxItems") ? parse_bound(s.find("maxItems"), "maxItems", 64u) : 0xFFFFFFFFu;
        if (min_i > max_i) throw RequestError("array schema minItems > maxItems");

        std::vector<uint32_t> pfx;
        if (const Json *pi = s.find("prefixItems")) {
            if (pi->type != Json::Type::array) throw RequestError("prefixItems must be an array");
            if (pi->items.size() > 64u) throw RequestError("prefixItems exceeds limit 64");
            for (const auto &it : pi->items) pfx.push_back(compile(it, depth + 1u));
        }
        bool allow_tail = true;
        uint32_t item_r = r_any_;
        if (const Json *it = s.find("items")) {
            if (it->type == Json::Type::boolean) allow_tail = it->boolean;
            else item_r = compile(*it, depth + 1u);
        }
        if (!allow_tail && min_i > pfx.size()) throw RequestError("array minItems exceeds tuple length");

        const uint32_t r = prog_.new_rule();
        // Audit C1 fix: Always unroll >= 1 element slot when unbounded tail is allowed so [item0, ...] has NO leading ','!
        const uint32_t max_fixed =
            (max_i == 0xFFFFFFFFu) ? std::max({allow_tail ? 1u : 0u, min_i, uint32_t(pfx.size())}) : max_i;
        auto get_elem_r = [&](uint32_t i) { return (i < pfx.size()) ? pfx[i] : item_r; };
        const uint32_t inf_tail = prog_.new_rule();
        prog_.add_alt(inf_tail, Alt{{prog_.make_ref(r_ws_), prog_.make_lit("]")}});
        if (allow_tail && max_i == 0xFFFFFFFFu) {
            prog_.add_alt(inf_tail, Alt{{prog_.make_ref(r_ws_), prog_.make_lit(","), prog_.make_ref(r_ws_),
                                         prog_.make_ref(item_r), prog_.make_ref(inf_tail)}});
        }
        uint32_t next_r = inf_tail;
        for (int i = int(max_fixed) - 1; i >= 0; --i) {
            const uint32_t cur = prog_.new_rule();
            if (uint32_t(i) >= min_i) prog_.add_alt(cur, Alt{{prog_.make_ref(r_ws_), prog_.make_lit("]")}});
            if (uint32_t(i) < pfx.size() || allow_tail) {
                Alt a;
                if (i > 0) { a.elems.push_back(prog_.make_ref(r_ws_)); a.elems.push_back(prog_.make_lit(",")); a.elems.push_back(prog_.make_ref(r_ws_)); }
                a.elems.push_back(prog_.make_ref(get_elem_r(uint32_t(i))));
                a.elems.push_back(prog_.make_ref(next_r));
                prog_.add_alt(cur, std::move(a));
            }
            next_r = cur;
        }
        prog_.add_alt(r, Alt{{prog_.make_lit("["), prog_.make_ref(r_ws_), prog_.make_ref(next_r)}});
        return r;
    }

    uint32_t compile_object(const Json &s, uint32_t depth) {
        const Json *props = s.find("properties");
        const Json *req_j = s.find("required");
        const Json *ap = s.find("additionalProperties");
        bool allow_extra = true;
        uint32_t extra_val_r = r_any_;
        if (ap) {
            if (ap->type == Json::Type::boolean) allow_extra = ap->boolean;
            else if (ap->type == Json::Type::object) extra_val_r = compile(*ap, depth + 1u);
            else throw RequestError("additionalProperties must be a boolean or schema object");
        }
        std::unordered_set<std::string> req_set;
        std::vector<std::string> req_order;
        if (req_j) {
            if (req_j->type != Json::Type::array) throw RequestError("required must be an array");
            for (const auto &it : req_j->items) {
                if (it.type != Json::Type::string) throw RequestError("required entries must be strings");
                if (req_set.insert(it.text).second) req_order.push_back(it.text);
            }
        }
        struct PropItem { std::string name; uint32_t val_r; bool req; };
        std::vector<PropItem> plist;
        std::unordered_map<std::string, size_t> seen_p;
        if (props) {
            if (props->type != Json::Type::object) throw RequestError("properties must be an object");
            if (props->fields.size() > 512u) throw RequestError("object schema exceeds 512 properties");
            for (const auto &kv : props->fields) {
                const uint32_t vr = compile(kv.second, depth + 1u);
                if (auto it = seen_p.find(kv.first); it != seen_p.end()) {
                    plist[it->second].val_r = vr; // Deduplicate duplicate JSON keys cleanly (last wins per Json::find)!
                } else {
                    seen_p[kv.first] = plist.size();
                    plist.push_back({kv.first, vr, req_set.count(kv.first) > 0u});
                }
            }
        }
        for (const auto &rk : req_order) {
            if (!seen_p.count(rk)) {
                if (!allow_extra) throw RequestError("required property '" + rk + "' missing from properties");
                plist.push_back({rk, extra_val_r, true});
            }
        }
        if (plist.empty() && allow_extra && extra_val_r == r_any_) return r_any_obj_;

        const uint32_t end_no = prog_.new_rule(), end_yes = prog_.new_rule();
        prog_.add_alt(end_no, Alt{{prog_.make_ref(r_ws_), prog_.make_lit("}")}});
        prog_.add_alt(end_yes, Alt{{prog_.make_ref(r_ws_), prog_.make_lit("}")}});
        if (allow_extra) {
            const uint32_t ep = prog_.new_rule();
            prog_.add_alt(ep, Alt{{prog_.make_ref(r_str_), prog_.make_ref(r_ws_), prog_.make_lit(":"),
                                   prog_.make_ref(r_ws_), prog_.make_ref(extra_val_r)}});
            prog_.add_alt(end_no, Alt{{prog_.make_ref(ep), prog_.make_ref(end_yes)}});
            prog_.add_alt(end_yes, Alt{{prog_.make_ref(r_ws_), prog_.make_lit(","), prog_.make_ref(r_ws_),
                                        prog_.make_ref(ep), prog_.make_ref(end_yes)}});
        }
        uint32_t next_no = end_no, next_yes = end_yes;
        for (int i = int(plist.size()) - 1; i >= 0; --i) {
            const auto &pi = plist[size_t(i)];
            std::string klit; append_json(klit, pi.name);
            const uint32_t cur_no = prog_.new_rule(), cur_yes = prog_.new_rule();
            prog_.add_alt(cur_no, Alt{{prog_.make_lit(klit), prog_.make_ref(r_ws_), prog_.make_lit(":"),
                                       prog_.make_ref(r_ws_), prog_.make_ref(pi.val_r), prog_.make_ref(next_yes)}});
            prog_.add_alt(cur_yes, Alt{{prog_.make_ref(r_ws_), prog_.make_lit(","), prog_.make_ref(r_ws_),
                                        prog_.make_lit(klit), prog_.make_ref(r_ws_), prog_.make_lit(":"),
                                        prog_.make_ref(r_ws_), prog_.make_ref(pi.val_r), prog_.make_ref(next_yes)}});
            if (!pi.req) {
                prog_.add_alt(cur_no, Alt{{prog_.make_ref(next_no)}});
                prog_.add_alt(cur_yes, Alt{{prog_.make_ref(next_yes)}});
            }
            next_no = cur_no;
            next_yes = cur_yes;
        }
        const uint32_t r = prog_.new_rule();
        prog_.add_alt(r, Alt{{prog_.make_lit("{"), prog_.make_ref(r_ws_), prog_.make_ref(next_no)}});
        return r;
    }
};

inline std::shared_ptr<GrammarProgram> compile_json_schema(const Json &schema, bool allow_think, uint32_t think_budget = 0u) {
    auto prog = std::make_shared<GrammarProgram>();
    prog->allow_think = allow_think;
    prog->think_budget = think_budget;
    JsonSchemaCompiler comp(*prog, schema);
    const uint32_t body = comp.compile(schema);
    const uint32_t root = prog->new_rule();
    ByteSet nl_end; nl_end.set('\n'); nl_end.set(' ');
    prog->rules[root].alts.push_back(Alt{{prog->make_ref(body), prog->make_cs(nl_end, 0u, 2u)}});
    prog->root_rule = root;
    prog->validate_productive();
    return prog;
}

} // namespace q38gram
