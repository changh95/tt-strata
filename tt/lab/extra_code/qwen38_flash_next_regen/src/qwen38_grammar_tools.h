// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Qwen3.8 Native `qwen3_xml` Tool-Calling Grammar Compiler (`tool_choice`: auto/none/required/named,
// `parallel_tool_calls`: true/false, combined with optional `response_format`) + Schema-Aware XML Arg Parser!
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "json.h"
#include "qwen38_grammar_schema.h"

namespace q38gram {

enum class ToolChoiceMode : uint8_t { Unspecified = 0, None = 1, Auto = 2, Required = 3, Named = 4 };

inline bool is_pure_raw_xml_string_schema(const Json &pschema) {
    const Json *tp = pschema.find("type");
    const bool has_comb = pschema.find("$ref") || pschema.find("anyOf") || pschema.find("oneOf") || pschema.find("allOf");
    return !has_comb && tp && tp->type == Json::Type::string && tp->text == "string";
}

inline void validate_xml_ident(std::string_view name, const char *kind) {
    if (name.empty() || name.size() > 128u) throw RequestError(std::string(kind) + " name must be 1..128 bytes");
    for (unsigned char c : name) {
        if (c < 0x20u || c == '<' || c == '>' || c == '\n' || c == '\r')
            throw RequestError(std::string("illegal character in ") + kind + " name '" + std::string(name) + "'");
    }
}

struct ToolSpec {
    std::string name;
    Json parameters;
    std::unordered_set<std::string> raw_xml_string_params; // Exact parity with `compile_xml_param_value`!
};

struct GrammarSpec {
    enum class ResponseMode : uint8_t { Text = 0, JsonObject = 1, JsonSchema = 2 };
    ResponseMode response_mode = ResponseMode::Text;
    Json response_schema;
    ToolChoiceMode tool_choice = ToolChoiceMode::Unspecified;
    std::string forced_tool_name;
    bool parallel_tool_calls = true;
    std::vector<ToolSpec> tools;

    bool needs_grammar() const {
        if (response_mode != ResponseMode::Text) return true;
        if (tool_choice == ToolChoiceMode::Required || tool_choice == ToolChoiceMode::Named) return true;
        if ((tool_choice == ToolChoiceMode::None || tool_choice == ToolChoiceMode::Auto ||
             tool_choice == ToolChoiceMode::Unspecified) &&
            !tools.empty())
            return true;
        return false;
    }
};

// Parse and validate OpenAI `tools`, `tool_choice`, `parallel_tool_calls`, and `response_format` (throws RequestError = HTTP 400).
inline GrammarSpec parse_grammar_spec(const Json &req, bool is_chat) {
    GrammarSpec spec;
    if (const Json *rf = req.find("response_format"); rf && rf->type != Json::Type::null) {
        if (rf->type != Json::Type::object) throw RequestError("response_format must be an object");
        const Json *rt = rf->find("type");
        if (!rt || rt->type != Json::Type::string) throw RequestError("response_format.type must be a string");
        if (rt->text == "text") {
            spec.response_mode = GrammarSpec::ResponseMode::Text;
        } else if (rt->text == "json_object") {
            spec.response_mode = GrammarSpec::ResponseMode::JsonObject;
            spec.response_schema.type = Json::Type::object;
            spec.response_schema.fields.push_back({"type", Json{Json::Type::string, false, 0.0, "object", {}, {}}});
        } else if (rt->text == "json_schema") {
            const Json *js = rf->find("json_schema");
            if (!js || js->type != Json::Type::object) throw RequestError("response_format.json_schema must be an object");
            const Json *sc = js->find("schema");
            if (!sc || sc->type != Json::Type::object)
                throw RequestError("response_format.json_schema.schema must be a JSON Schema object");
            if (const Json *nm = js->find("name"); nm && nm->type != Json::Type::string)
                throw RequestError("response_format.json_schema.name must be a string");
            spec.response_mode = GrammarSpec::ResponseMode::JsonSchema;
            spec.response_schema = *sc;
            // Eagerly validate response_schema even if tool_choice overrides output mode!
            (void)compile_json_schema(spec.response_schema, false);
        } else {
            throw RequestError("unsupported response_format.type '" + rt->text + "'");
        }
    }
    if (!is_chat) return spec;

    if (const Json *ptc = req.find("parallel_tool_calls"); ptc && ptc->type != Json::Type::null) {
        if (ptc->type != Json::Type::boolean) throw RequestError("parallel_tool_calls must be a boolean");
        spec.parallel_tool_calls = ptc->boolean;
    }
    std::unordered_set<std::string> seen_tools;
    if (const Json *tools = req.find("tools"); tools && tools->type != Json::Type::null) {
        if (tools->type != Json::Type::array) throw RequestError("tools must be an array");
        if (tools->items.size() > 64u) throw RequestError("tools array exceeds 64 functions");
        for (const auto &it : tools->items) {
            if (it.type != Json::Type::object) throw RequestError("each tool entry must be an object");
            const Json *tp = it.find("type");
            if (tp && (tp->type != Json::Type::string || tp->text != "function"))
                throw RequestError("only tools with type='function' are supported");
            const Json *fn = it.find("function");
            if (!fn || fn->type != Json::Type::object) throw RequestError("tool missing 'function' object");
            const Json *nm = fn->find("name");
            if (!nm || nm->type != Json::Type::string) throw RequestError("tool function missing 'name' string");
            validate_xml_ident(nm->text, "tool function");
            if (!seen_tools.insert(nm->text).second)
                throw RequestError("duplicate tool function name '" + nm->text + "'");
            ToolSpec ts;
            ts.name = nm->text;
            if (const Json *pm = fn->find("parameters"); pm && pm->type != Json::Type::null) {
                if (pm->type != Json::Type::object) throw RequestError("tool parameters must be a JSON Schema object");
                JsonSchemaCompiler::check_unsupported(*pm);
                if (pm->find("$ref") || pm->find("anyOf") || pm->find("oneOf") || pm->find("allOf"))
                    throw RequestError("top-level $ref/combinators on tool parameters are unsupported");
                if (const Json *pt = pm->find("type"); pt && (pt->type != Json::Type::string || pt->text != "object"))
                    throw RequestError("tool parameters.type must be 'object'");
                if (const Json *rq = pm->find("required"); rq) {
                    if (rq->type != Json::Type::array) throw RequestError("tool parameters.required must be an array");
                    for (const auto &r : rq->items) {
                        if (r.type != Json::Type::string) throw RequestError("tool required entries must be strings");
                        validate_xml_ident(r.text, "tool parameter");
                    }
                }
                if (const Json *props = pm->find("properties"); props) {
                    if (props->type != Json::Type::object) throw RequestError("tool parameters.properties must be an object");
                    for (const auto &kv : props->fields) {
                        validate_xml_ident(kv.first, "tool parameter");
                        if (is_pure_raw_xml_string_schema(kv.second)) ts.raw_xml_string_params.insert(kv.first);
                    }
                }
                ts.parameters = *pm;
            } else {
                ts.parameters.type = Json::Type::object;
                ts.parameters.fields.push_back({"type", Json{Json::Type::string, false, 0.0, "object", {}, {}}});
                ts.parameters.fields.push_back({"properties", Json{Json::Type::object, false, 0.0, "", {}, {}}});
                ts.parameters.fields.push_back({"additionalProperties", Json{Json::Type::boolean, false, 0.0, "", {}, {}}});
            }
            spec.tools.push_back(std::move(ts));
        }
    }
    if (const Json *tc = req.find("tool_choice"); tc && tc->type != Json::Type::null) {
        if (tc->type == Json::Type::string) {
            if (tc->text == "none") spec.tool_choice = ToolChoiceMode::None;
            else if (tc->text == "auto") spec.tool_choice = ToolChoiceMode::Auto;
            else if (tc->text == "required") {
                if (spec.tools.empty()) throw RequestError("tool_choice='required' requires non-empty tools");
                spec.tool_choice = ToolChoiceMode::Required;
            } else {
                throw RequestError("invalid tool_choice '" + tc->text + "'");
            }
        } else if (tc->type == Json::Type::object) {
            const Json *tp = tc->find("type"), *fn = tc->find("function");
            const Json *nm = (fn && fn->type == Json::Type::object) ? fn->find("name") : nullptr;
            if (!tp || tp->type != Json::Type::string || tp->text != "function" || !nm ||
                nm->type != Json::Type::string || nm->text.empty())
                throw RequestError("tool_choice object must be {\"type\":\"function\",\"function\":{\"name\":\"...\"}}");
            if (!seen_tools.count(nm->text)) throw RequestError("tool_choice function '" + nm->text + "' not found in tools");
            spec.tool_choice = ToolChoiceMode::Named;
            spec.forced_tool_name = nm->text;
        } else {
            throw RequestError("tool_choice must be a string or function object");
        }
    } else if (!spec.tools.empty()) {
        spec.tool_choice = ToolChoiceMode::Auto;
    }
    return spec;
}

inline uint32_t compile_xml_param_value(GrammarProgram &prog, JsonSchemaCompiler &jsc, const Json &pschema,
                                        uint32_t nl_only) {
    JsonSchemaCompiler::check_unsupported(pschema);
    const uint32_t r = prog.new_rule();
    if (is_pure_raw_xml_string_schema(pschema)) {
        const uint32_t min_l = pschema.find("minLength") ? JsonSchemaCompiler::parse_bound(pschema.find("minLength"), "minLength", 4096u) : 0u;
        const uint32_t max_l = pschema.find("maxLength") ? JsonSchemaCompiler::parse_bound(pschema.find("maxLength"), "maxLength", 65535u) : 0xFFFFFFFFu;
        if (min_l > max_l) throw RequestError("string parameter minLength > maxLength");
        if (const Json *en = pschema.find("enum")) {
            if (en->type != Json::Type::array || en->items.empty()) throw RequestError("string enum must be non-empty array");
            for (const auto &v : en->items) {
                if (v.type != Json::Type::string) throw RequestError("string enum entry must be string");
                if (v.text.find("</parameter>") != std::string::npos)
                    throw RequestError("string enum entry cannot contain '</parameter>'");
                prog.add_alt(r, Alt{{prog.make_ref(nl_only), prog.make_lit(v.text), prog.make_ref(nl_only),
                                     prog.make_lit("</parameter>")}});
            }
            return r;
        }
        if (const Json *cv = pschema.find("const")) {
            if (cv->type != Json::Type::string) throw RequestError("string const must be a string");
            if (cv->text.find("</parameter>") != std::string::npos)
                throw RequestError("string const cannot contain '</parameter>'");
            prog.add_alt(r, Alt{{prog.make_ref(nl_only), prog.make_lit(cv->text), prog.make_ref(nl_only),
                                 prog.make_lit("</parameter>")}});
            return r;
        }
        std::string pat;
        if (const Json *p = pschema.find("pattern")) {
            if (p->type != Json::Type::string) throw RequestError("pattern must be a string");
            pat = p->text;
        } else if (const Json *f = pschema.find("format")) {
            if (f->type != Json::Type::string) throw RequestError("format must be a string");
            pat = std::string(RegexCompiler::format_to_pattern(f->text));
        }
        if (!pat.empty()) {
            ByteDfa dfa = RegexCompiler::compile(pat);
            if (!JsonSchemaCompiler::dfa_has_len_in_range(dfa, min_l, max_l))
                throw RequestError("string parameter pattern unsatisfiable for minLength/maxLength");
            // Prevent '</parameter>' XML tag injection by clearing '<' if pattern is wildcard-unconstrained:
            prog.add_alt(r, Alt{{prog.make_ref(nl_only), prog.make_dfa(std::move(dfa), false),
                                 prog.make_ref(nl_only), prog.make_lit("</parameter>")}});
            return r;
        }
        if (min_l > 0u) {
            // Require >= 1 non-newline character after optional leading '\n' so trimming never yields ""!
            prog.add_alt(r, Alt{{prog.make_ref(nl_only), Elem{ElemKind::XmlString, 0u, 0u, min_l, max_l}}});
        } else {
            prog.add_alt(r, Alt{{Elem{ElemKind::XmlString, 0u, 0u, 0u, max_l}}});
        }
        return r;
    }
    const uint32_t vr = jsc.compile(pschema);
    prog.add_alt(r, Alt{{prog.make_ref(nl_only), prog.make_ref(vr), prog.make_ref(nl_only), prog.make_lit("</parameter>")}});
    return r;
}

inline uint32_t compile_one_tool_call(GrammarProgram &prog, const ToolSpec &ts, const GrammarTokenIds &ids,
                                      uint32_t nl_opt, uint32_t nl_only) {
    JsonSchemaCompiler jsc(prog, ts.parameters);
    const Json *props = ts.parameters.find("properties");
    const Json *req_j = ts.parameters.find("required");
    std::unordered_set<std::string> req_set;
    std::vector<std::string> req_order;
    if (req_j && req_j->type == Json::Type::array)
        for (const auto &it : req_j->items)
            if (it.type == Json::Type::string && req_set.insert(it.text).second) req_order.push_back(it.text);

    const uint32_t r = prog.new_rule();
    Alt a;
    a.elems.push_back(Elem{ElemKind::SpecialTok, uint32_t(ids.tool_start), 0u, 0u, 0u});
    a.elems.push_back(prog.make_ref(nl_opt));
    a.elems.push_back(prog.make_lit("<function=" + ts.name + ">"));
    a.elems.push_back(prog.make_ref(nl_opt));
    std::unordered_map<std::string, const Json *> dedup_props;
    std::vector<std::string> prop_order;
    if (props && props->type == Json::Type::object) {
        for (const auto &kv : props->fields) {
            if (!dedup_props.count(kv.first)) prop_order.push_back(kv.first);
            dedup_props[kv.first] = &kv.second;
        }
    }
    static const Json kAnySchema{Json::Type::object, false, 0.0, "", {}, {}};
    for (const auto &rk : req_order) {
        if (!dedup_props.count(rk)) { prop_order.push_back(rk); dedup_props[rk] = &kAnySchema; }
    }
    for (const auto &pname : prop_order) {
        const uint32_t pr = prog.new_rule();
        const uint32_t val_r = compile_xml_param_value(prog, jsc, *dedup_props[pname], nl_only);
        prog.add_alt(pr, Alt{{prog.make_lit("<parameter=" + pname + ">"), prog.make_ref(val_r), prog.make_ref(nl_opt)}});
        if (!req_set.count(pname)) prog.add_alt(pr, Alt{{}});
        a.elems.push_back(prog.make_ref(pr));
    }
    a.elems.push_back(prog.make_lit("</function>"));
    a.elems.push_back(prog.make_ref(nl_opt));
    a.elems.push_back(Elem{ElemKind::SpecialTok, uint32_t(ids.tool_end), 0u, 0u, 0u});
    prog.add_alt(r, std::move(a));
    return r;
}

inline std::shared_ptr<GrammarProgram> compile_grammar_spec(const GrammarSpec &spec, const GrammarTokenIds &ids,
                                                            bool allow_think, uint32_t think_budget = 0u) {
    if (!spec.needs_grammar()) return nullptr;
    auto prog = std::make_shared<GrammarProgram>();
    prog->allow_think = allow_think;
    prog->think_budget = think_budget;

    ByteSet nl_bs; nl_bs.set('\n'); nl_bs.set(' ');
    const uint32_t nl_opt = prog->new_rule();
    prog->add_alt(nl_opt, Alt{{prog->make_cs(nl_bs, 0u, 4u)}});
    ByteSet nl_only_bs; nl_only_bs.set('\n');
    const uint32_t nl_only = prog->new_rule();
    prog->add_alt(nl_only, Alt{{prog->make_cs(nl_only_bs, 0u, 2u)}});

    // Eagerly compile/validate all declared tool schemas (even under tool_choice="none") so invalid schemas fail 400!
    std::vector<uint32_t> tool_rules;
    tool_rules.reserve(spec.tools.size());
    for (const auto &ts : spec.tools) {
        tool_rules.push_back(compile_one_tool_call(*prog, ts, ids, nl_opt, nl_only));
    }

    const bool use_tools = !spec.tools.empty() && spec.tool_choice != ToolChoiceMode::None;
    uint32_t tool_seq_r = 0u;
    if (use_tools) {
        const uint32_t one_tool = prog->new_rule();
        for (size_t i = 0u; i < spec.tools.size(); ++i) {
            if (spec.tool_choice == ToolChoiceMode::Named && spec.tools[i].name != spec.forced_tool_name) continue;
            prog->add_alt(one_tool, Alt{{prog->make_ref(tool_rules[i])}});
        }
        tool_seq_r = prog->new_rule();
        if (spec.parallel_tool_calls) {
            const uint32_t more = prog->new_rule();
            prog->add_alt(more, Alt{{prog->make_cs(nl_bs, 0u, 2u)}});
            prog->add_alt(more, Alt{{prog->make_ref(nl_opt), prog->make_ref(one_tool), prog->make_ref(more)}});
            prog->add_alt(tool_seq_r, Alt{{prog->make_ref(one_tool), prog->make_ref(more)}});
        } else {
            prog->add_alt(tool_seq_r, Alt{{prog->make_ref(one_tool), prog->make_cs(nl_bs, 0u, 2u)}});
        }
    }

    const uint32_t root = prog->new_rule();
    if (spec.tool_choice == ToolChoiceMode::Required || spec.tool_choice == ToolChoiceMode::Named) {
        prog->add_alt(root, Alt{{prog->make_ref(tool_seq_r)}});
    } else if (spec.response_mode != GrammarSpec::ResponseMode::Text) {
        JsonSchemaCompiler jsc(*prog, spec.response_schema);
        const uint32_t jr = jsc.compile(spec.response_schema);
        prog->add_alt(root, Alt{{prog->make_ref(jr), prog->make_cs(nl_bs, 0u, 2u)}});
        if (use_tools) prog->add_alt(root, Alt{{prog->make_ref(tool_seq_r)}});
    } else if (spec.tool_choice == ToolChoiceMode::None) {
        prog->add_alt(root, Alt{{Elem{ElemKind::FreeText, 0u, 0u, 0u, 0u}}});
    } else {
        prog->add_alt(root, Alt{{Elem{ElemKind::FreeText, 1u, 0u, 0u, 0u}, prog->make_ref(tool_seq_r)}});
    }
    prog->root_rule = root;
    prog->validate_productive();
    return prog;
}

// Schema-aware XML tool-call reply parser (strips <think> first, handles nullable/union JSON strings cleanly!).
inline q38tok::ParsedReply parse_qwen38_reply_with_tools(std::string_view raw, const std::vector<ToolSpec> &tools) {
    if (tools.empty()) return q38tok::parse_qwen38_reply(raw);
    std::unordered_map<std::string_view, const ToolSpec *> by_name;
    for (const auto &t : tools) by_name[t.name] = &t;

    q38tok::ParsedReply res = q38tok::parse_qwen38_reply(raw);
    if (res.tool_calls.empty()) return res;

    // Strip <think>...</think> identically to `parse_qwen38_reply` so <tool_call> inside <think> never desyncs `tc_i`!
    std::string body_owned;
    std::string_view body = raw;
    if (const size_t ts = body.find("<think>"); ts != std::string_view::npos) {
        const size_t te = body.find("</think>", ts + 7u);
        if (te != std::string_view::npos) {
            std::string_view post = body.substr(te + 8u);
            while (!post.empty() && (post.front() == '\n' || post.front() == '\r')) post.remove_prefix(1u);
            if (ts > 0u) { body_owned = std::string(body.substr(0u, ts)); body_owned.append(post); body = body_owned; }
            else body = post;
        } else {
            body = body.substr(0u, ts);
        }
    }

    size_t pos = 0u, tc_i = 0u;
    while (pos < body.size() && tc_i < res.tool_calls.size()) {
        const size_t cs = body.find("<tool_call>", pos);
        if (cs == std::string_view::npos) break;
        const size_t ce = body.find("</tool_call>", cs + 11u);
        if (ce == std::string_view::npos) break;
        std::string_view inner = body.substr(cs + 11u, ce - (cs + 11u));
        const size_t fs = inner.find("<function="), fe = (fs != std::string_view::npos) ? inner.find('>', fs + 10u) : std::string_view::npos;
        if (fe != std::string_view::npos) {
            const std::string_view fn = inner.substr(fs + 10u, fe - (fs + 10u));
            auto it = by_name.find(fn);
            if (it != by_name.end()) {
                std::string args = "{";
                size_t p = fe + 1u;
                bool first = true;
                while (true) {
                    const size_t ps = inner.find("<parameter=", p);
                    if (ps == std::string_view::npos) break;
                    const size_t pe = inner.find('>', ps + 11u), pc = inner.find("</parameter>", pe);
                    if (pe == std::string_view::npos || pc == std::string_view::npos) break;
                    std::string_view k = inner.substr(ps + 11u, pe - (ps + 11u));
                    std::string_view v = inner.substr(pe + 1u, pc - (pe + 1u));
                    while (!v.empty() && (v.front() == '\n' || v.front() == '\r')) v.remove_prefix(1u);
                    while (!v.empty() && (v.back() == '\n' || v.back() == '\r')) v.remove_suffix(1u);
                    if (!first) args += ",";
                    first = false;
                    append_json(args, k);
                    args += ":";
                    const bool raw_str = (it->second->raw_xml_string_params.count(std::string(k)) > 0u);
                    bool typed = false;
                    if (!raw_str && !v.empty()) {
                        try {
                            const Json pv = parse_json(v);
                            if (pv.type == Json::Type::string) append_json(args, pv.text);
                            else append_python_json(args, pv);
                            typed = true;
                        } catch (...) {}
                    }
                    if (!typed) append_json(args, v);
                    p = pc + 12u;
                }
                args += "}";
                res.tool_calls[tc_i].arguments_json = std::move(args);
            }
            ++tc_i;
        } else {
            try {
                const Json j = parse_json(inner);
                if (const Json *jn = j.find("name"); jn && jn->type == Json::Type::string) ++tc_i;
            } catch (...) {}
        }
        pos = ce + 12u;
    }
    return res;
}

} // namespace q38gram
