// SPDX-License-Identifier: Apache-2.0
// strata_lab_stream.h: how strata_lab_decode hands a slot's generated tokens on (tt/lab/capi/strata_lab.cpp). Plain C++, no tt-lab
// header, so tt/tests/test_engine_lab.py compiles it on its own and drives it with MTP rounds.
//
// tt-lab appends a round's tokens to the slot at once: one token for a plain step, the matched drafts and the verify's token for an
// MTP round. pass_tokens hands every new token to on_token in order. A token in stops ends the request: it is returned in stop_token,
// not handed on, and the tokens the round made after it are never handed on. max_new handed-on tokens end it too.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata_lab_stream {

enum class End { more, stop, length };

struct State {
    size_t passed = 0u;      // tokens of the slot already looked at
    uint32_t generated = 0u; // tokens handed to on_token
};

template <class OnToken>
End pass_tokens(const std::vector<int32_t> &gen, State &st, const std::vector<int32_t> &stops, uint32_t max_new,
                int32_t &stop_token, OnToken &&on_token) {
    while (st.passed < gen.size()) {
        const int32_t tok = gen[st.passed++];
        if (std::find(stops.begin(), stops.end(), tok) != stops.end()) {
            stop_token = tok;
            return End::stop;
        }
        on_token(tok);
        if (++st.generated >= max_new) return End::length;
    }
    return End::more;
}

} // namespace strata_lab_stream
