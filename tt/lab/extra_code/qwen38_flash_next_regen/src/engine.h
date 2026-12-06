// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sampling.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

// What a request's picks read beside the greedy token: nothing, the likeliest logits with or without the vocabulary's
// log-sum-exp, or the full logits.
enum class LogitsNeed {
    greedy,
    top,
    top_sum,
    full,
};

// A chat turn generates up to `limit` tokens; zero ends the session. With `restart`, the turn replaced the context
// instead of extending it. A nonzero `checkpoint` marks where the turn's prompt starts its reply (see
// ChatTemplate::checkpoint), where chunked prefill may stop and save the state. With `ignore_eos`, the
// end-of-sequence tokens do not end the turn. With `prompt_logits`, the turn restarts and each context position but
// the last returns its likeliest logits, their log-sum-exp and the logit of the next context token.
struct ChatTurn {
    size_t limit = 0;
    bool restart = false;
    size_t checkpoint = 0;
    LogitsNeed logits = LogitsNeed::greedy;
    bool ignore_eos = false;
    bool prompt_logits = false;
};

// A generated token, whose greedy token is `greedy`, from what its turn's LogitsNeed names: the BF16 logits of its
// position over the vocabulary or its likeliest logits, the other null; both are null for LogitsNeed::greedy.
using Pick = std::function<int32_t(const uint16_t *logits, const TopLogits *top, int32_t greedy)>;

// One context's I/O: `next_turn` adds a turn's tokens to the context, `pick` chooses each generated token, `prompt`
// receives what each prompt position of a prompt_logits turn returns, in order, `emit` receives a token and returns
// false to end the turn after it, `end_turn` follows a turn's last token, and `poll` runs between the prefill steps
// and handoffs that emit nothing.
struct ChatIo {
    std::function<ChatTurn(std::vector<int32_t> &context)> next_turn;
    Pick pick;
    std::function<void(size_t position, const TopLogits &top)> prompt;
    std::function<bool(int32_t token)> emit;
    std::function<void()> end_turn, poll;
};

// A request that multi-user serve admits: user `user` runs `count` prompt tokens from position 0, then generates up to
// `limit`, picking each from what `logits` names. `checkpoint`, `ignore_eos` and `prompt_logits` are as in ChatTurn.
struct ServeAdmission {
    uint32_t user;
    const int32_t *tokens;
    size_t count, limit, checkpoint;
    LogitsNeed logits;
    bool ignore_eos;
    bool prompt_logits;
};

// Multi-user I/O: `admit` appends up to `most` waiting requests and, with `block`, waits until there is one. `pick`
// chooses a user's generated token as Pick does, `prompt` receives what each prompt position of a prompt_logits
// admission returns, in order, `emit` receives a token and returns false to end its request after it, `end` follows a
// request's last token, after which its user is free, and `poll` runs between prefill ticks and handoffs.
struct ServeIo {
    std::function<void(std::vector<ServeAdmission> &admissions, size_t most, bool block)> admit;
    std::function<int32_t(uint32_t user, const uint16_t *logits, const TopLogits *top, int32_t greedy)> pick;
    std::function<void(uint32_t user, size_t position, const TopLogits &top)> prompt;
    std::function<bool(uint32_t user, int32_t token)> emit;
    std::function<void(uint32_t user)> end;
    std::function<void()> poll;
};

// A model's generation, which serve drives. It loads once, then runs one context or many requests at once, and stops
// a turn or request at its end-of-sequence tokens unless they are ignored.
class Engine {
  public:
    virtual ~Engine() = default;
    // Logits per position, a nonzero multiple of 8.
    virtual size_t vocabulary() const = 0;
    // The most positions of one context.
    virtual size_t positions() const = 0;
    // Whether a chat turn with a checkpoint replaces the context instead of extending it, as chunked prefill does so
    // that its reply does not depend on what ran before.
    virtual bool chunked_prefill() const = 0;
    // Whether turns, or with `users` admissions, may ask for prompt logits.
    virtual bool prompt_logits(size_t users) const = 0;
    // Loads the model for one context when `users` is zero, else for up to `users` requests of `context` positions.
    virtual void load(size_t users, size_t context) = 0;
    // Runs the turns of io.next_turn over one context until one has a zero limit.
    virtual void run_chat(const ChatIo &io) = 0;
    // Runs the requests of io.admit, up to the loaded users at once.
    virtual void run_serve(const ServeIo &io) = 0;
};
