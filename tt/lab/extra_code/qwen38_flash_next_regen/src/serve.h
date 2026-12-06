// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "chat.h"
#include "engine.h"
#include "gguf.h"
#include "sampling.h"
#include "tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <string_view>

struct ServeConfig {
    uint16_t port = 0;
    size_t max_tokens = 0; // Per request: the default and the largest accepted max_tokens.
    size_t users = 0;      // Requests served at once, or zero for one context.
    size_t context = 0;    // Positions of a request's prompt and generated tokens.
    // The /v1/models id, and the model of a response whose request names none.
    std::string_view model;
};

// vLLM's default sampling parameters over `vocabulary` logits: its neutral ones, which sample at temperature 1, with
// the model's generation_config.json over them as llama.cpp writes it to the GGUF's general.sampling keys. Throws for a
// key that vLLM does not take from generation_config.
SamplingParams serve_sampling(const GgufFile &file, size_t vocabulary);

// Serves OpenAI-style POST /v1/chat/completions and /v1/completions and GET /v1/models on 127.0.0.1 with `engine`,
// once it has loaded. Without `users`, requests run one at a time over one context that a request extends when its
// prompt starts with the context and replaces otherwise; with chunked prefill, a chat request always replaces it. With
// `users`, up to that many requests run at once, each from position 0, and a client that stalls a send for 2 s counts
// as gone. Requests sample with serve_sampling(file) for the fields they leave out and may ask for logprobs of every
// generated token; completions without stream may echo the prompt, with its logprobs where the engine returns prompt
// logits; prompt_logprobs are refused. `chat_template` renders chat requests and parses their replies' reasoning and
// tool calls. Further connections wait in the listen backlog; a turn ends early once its client disconnects, and a
// request whose client left while it waited is skipped. Connections are refused until the engine loads; after that
// GET /health and /v1/models are answered between decode steps and prefill ticks.
void run_serve(const GgufFile &file, const Tokenizer &tokenizer, const ChatTemplate &chat_template, Engine &engine,
               ServeConfig config);
