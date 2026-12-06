// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "chat.h"

#include <algorithm>
#include <cstdio>
#include <initializer_list>

namespace {

// The text of `content`: a string, text parts joined by `separator`, or null.
std::string message_content(const Json *content, std::string_view separator) {
    if (!content || content->type == Json::Type::null) {
        return "";
    }
    if (content->type == Json::Type::string) {
        return content->text;
    }
    if (content->type != Json::Type::array) {
        throw RequestError("message content must be a string or an array of text parts");
    }
    std::string out;
    for (const Json &part : content->items) {
        const Json *type = part.type == Json::Type::object ? part.find("type") : nullptr;
        const Json *text = type && type->text == "text" ? field(part, "text", Json::Type::string, "a string") : nullptr;
        if (!text) {
            throw RequestError("only text content parts are supported");
        }
        out += (&part == &content->items[0] ? "" : std::string(separator)) + text->text;
    }
    return out;
}

// An assistant tool call's arguments, from the JSON string the API carries to the object the template renders.
// Like vLLM, arguments that are not a JSON object render as an empty one.
std::vector<std::pair<std::string, std::string>> call_arguments(const Json &function, std::string_view name) {
    const Json *arguments = function.find("arguments");
    Json parsed;
    if (arguments && arguments->type == Json::Type::string && !arguments->text.empty()) {
        try {
            parsed = parse_json(arguments->text);
        } catch (const RequestError &) {
            std::fprintf(stderr, "serve: tool call %.*s has arguments that are not JSON; rendering them as {}\n",
                         int(name.size()), name.data());
        }
    } else if (arguments && arguments->type == Json::Type::object) {
        parsed = *arguments;
    }
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto &[key, value] : parsed.fields) {
        std::string text;
        if (value.type == Json::Type::string) {
            text = value.text;
        } else {
            append_python_json(text, value);
        }
        const auto same = [&](const auto &entry) { return entry.first == key; };
        const auto earlier = std::find_if(out.begin(), out.end(), same);
        if (earlier == out.end()) {
            out.emplace_back(key, std::move(text));
        } else {
            earlier->second = std::move(text);
        }
    }
    return out;
}

std::vector<ChatToolCall> tool_calls(const Json &message) {
    const Json *calls = field(message, "tool_calls", Json::Type::array, "an array");
    std::vector<ChatToolCall> out;
    for (const Json &call : calls ? calls->items : std::vector<Json>()) {
        const Json *type =
            call.type == Json::Type::object ? field(call, "type", Json::Type::string, "a string") : nullptr;
        const Json *function = call.type == Json::Type::object ? call.find("function") : nullptr;
        if ((type && type->text != "function") || !function || function->type != Json::Type::object) {
            throw RequestError("assistant tool_calls must be function calls");
        }
        const Json *id = field(call, "id", Json::Type::string, "a string");
        const Json *name = field(*function, "name", Json::Type::string, "a string");
        if (!id || !name) {
            throw RequestError("each assistant tool call needs an id and a function name");
        }
        out.push_back({.id = id->text, .name = name->text, .arguments = call_arguments(*function, name->text)});
    }
    return out;
}

// vLLM's handling of developer messages for a template without that role: they become system messages, and all
// system messages merge into the first message, their text parts joined by newlines and messages by blank lines.
std::vector<ChatMessage> merge_system(const std::vector<ChatMessage> &messages,
                                      const std::vector<const Json *> &contents) {
    std::vector<ChatMessage> out(1);
    out[0].role = "system";
    size_t systems = 0;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role != "system") {
            out.push_back(messages[i]);
            continue;
        }
        const std::string text = message_content(contents[i], "\n");
        if (!text.empty()) {
            out[0].content += (systems++ ? "\n\n" : "") + text;
        }
    }
    return out;
}

ChatMessage chat_message(const Json &message) {
    if (message.type != Json::Type::object) {
        throw RequestError("each message must be an object");
    }
    const Json *role = field(message, "role", Json::Type::string, "a string");
    const std::initializer_list<std::string_view> roles = {"system", "developer", "user", "assistant", "tool"};
    if (!role || std::find(roles.begin(), roles.end(), role->text) == roles.end()) {
        throw RequestError("each message needs a role of system, developer, user, assistant or tool");
    }
    // vLLM joins a tool result's text parts with newlines; the template concatenates other parts.
    ChatMessage out;
    out.role = role->text == "developer" ? "system" : role->text;
    out.content = message_content(message.find("content"), role->text == "tool" ? "\n" : "");
    const Json *reasoning = field(message, "reasoning", Json::Type::string, "a string");
    if (!reasoning) {
        reasoning = field(message, "reasoning_content", Json::Type::string, "a string");
    }
    if (reasoning && role->text == "assistant") {
        out.reasoning = reasoning->text;
        out.has_reasoning = true;
    }
    if (const Json *id =
            role->text == "tool" ? field(message, "tool_call_id", Json::Type::string, "a string") : nullptr) {
        out.tool_call_id = id->text;
    }
    if (role->text == "assistant") {
        out.tool_calls = tool_calls(message);
    }
    return out;
}

std::vector<ChatMessage> chat_messages(const Json &body) {
    const Json *messages = field(body, "messages", Json::Type::array, "an array");
    if (!messages || messages->items.empty()) {
        throw RequestError("messages must be a nonempty array");
    }
    std::vector<ChatMessage> out;
    std::vector<const Json *> contents;
    bool developer = false;
    for (const Json &message : messages->items) {
        out.push_back(chat_message(message));
        contents.push_back(message.find("content"));
        developer = developer || message.find("role")->text == "developer";
    }
    const auto later_system =
        std::find_if(out.begin() + 1, out.end(), [](const ChatMessage &m) { return m.role == "system"; });
    return developer && later_system != out.end() ? merge_system(out, contents) : out;
}

// Throws unless `tool` is a function with a name.
void check_tool(const Json &tool) {
    const Json *type = tool.type == Json::Type::object ? field(tool, "type", Json::Type::string, "a string") : nullptr;
    const Json *function = tool.type == Json::Type::object ? tool.find("function") : nullptr;
    if ((type && type->text != "function") || !function || function->type != Json::Type::object ||
        !field(*function, "name", Json::Type::string, "a string")) {
        throw RequestError("each tool must be a function with a name");
    }
}

} // namespace

ChatRequest chat_request(const Json &body) {
    ChatRequest out;
    out.messages = chat_messages(body);
    if (const Json *tools = field(body, "tools", Json::Type::array, "an array")) {
        if (tools->items.empty()) {
            throw RequestError("`tools` must not be an empty array. Either provide at least one tool or omit the "
                               "field entirely.");
        }
        for (const Json &tool : tools->items) {
            check_tool(tool);
        }
        out.tools = *tools;
    }
    const Json *choice = body.find("tool_choice");
    const bool unset = !choice || choice->type == Json::Type::null;
    const bool none = !unset && choice->type == Json::Type::string && choice->text == "none";
    if (!unset && !none && !(choice->type == Json::Type::string && choice->text == "auto")) {
        throw RequestError("tool_choice must be auto or none; serve has no constrained decoding for required or named "
                           "tool calls");
    }
    if (!unset && !none && out.tools.type == Json::Type::null) {
        throw RequestError("When using `tool_choice`, `tools` must be set.");
    }
    out.tool_choice_none = none && out.tools.type != Json::Type::null;
    if (const Json *parallel = field(body, "parallel_tool_calls", Json::Type::boolean, "a boolean")) {
        out.parallel_tool_calls = parallel->boolean;
    }
    return out;
}
