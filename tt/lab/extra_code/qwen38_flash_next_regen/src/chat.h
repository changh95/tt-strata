// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "json.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// An assistant message's tool call.
struct ChatToolCall {
    std::string id, name;
    std::vector<std::pair<std::string, std::string>> arguments; // Each value as the template writes it.
};

struct ChatMessage {
    std::string role, content, reasoning, tool_call_id;
    bool has_reasoning = false; // An assistant message carried reasoning or reasoning_content.
    std::vector<ChatToolCall> tool_calls;
};

// A chat completion request's conversation and tool-call handling. The template reads its own variables from the
// request body.
struct ChatRequest {
    std::vector<ChatMessage> messages;
    Json tools;                    // The request's tools, each a function with a name; null without them.
    bool tool_choice_none = false; // Tools are offered but calls are not parsed.
    bool parallel_tool_calls = true;
};

// Reads `body`'s messages, tools and tool_choice as vLLM passes them to a chat template: developer messages become
// system messages, and with a developer message, all system messages merge into the first. Throws RequestError for
// what serve cannot honor.
ChatRequest chat_request(const Json &body);

// A tool call that a reply makes.
struct ToolCall {
    std::string name, arguments; // arguments: a JSON object
};

// A chat reply's parse, read token by token as it is generated.
class ChatReply {
  public:
    virtual ~ChatReply() = default;
    // Reads generated `token`, whose text is `text`.
    virtual void read(int32_t token, std::string_view text) = 0;
    // Ends the reply, closing what is still open.
    virtual void end() = 0;
    // The reasoning, a prefix of the final reasoning while the reply runs.
    virtual std::string_view reasoning() const = 0;
    // The content: when `final`, whole; before, the part a stream can send, a prefix of the final content.
    virtual std::string content(bool final) const = 0;
    // The reply's tool calls, in order.
    virtual const std::vector<ToolCall> &calls() const = 0;
};

// A chat request's prompt text, ending in the assistant's generation prompt, and the parser of its reply.
struct ChatPrompt {
    std::string text;
    std::unique_ptr<ChatReply> reply;
};

// A model's chat template and reply parser.
class ChatTemplate {
  public:
    virtual ~ChatTemplate() = default;
    // The prompt of `request`, with the template's variables read from `body` (chat_template_kwargs and
    // reasoning_effort). Throws RequestError for what the template cannot honor.
    virtual ChatPrompt render(const ChatRequest &request, const Json &body) const = 0;
    // Where the reply of a rendered prompt's tokens starts: a later request continuing the chat repeats the tokens
    // before it, but not the reply as generated.
    virtual size_t checkpoint(const std::vector<int32_t> &prompt) const = 0;
};
