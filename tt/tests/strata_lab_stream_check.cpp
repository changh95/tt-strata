// The decode's token hand-on (tt/lab/capi/strata_lab_stream.h) driven with MTP rounds, as tt-lab appends them to a slot.
// Built and run by tt/tests/test_engine_lab.py; exit 0 = every case passed.
#include "strata_lab_stream.h"

#include <cstdio>
#include <vector>

namespace {

int failures = 0;

void expect(bool ok, const char *what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

// Rounds appended one at a time (the first is the prefill's token); returns what was handed on and how it ended.
strata_lab_stream::End run(const std::vector<std::vector<int32_t>> &rounds, const std::vector<int32_t> &stops, uint32_t max_new,
                           std::vector<int32_t> &out, int32_t &stop_token) {
    std::vector<int32_t> gen;
    strata_lab_stream::State st{};
    stop_token = -1;
    for (const auto &round : rounds) {
        gen.insert(gen.end(), round.begin(), round.end());
        const auto end = strata_lab_stream::pass_tokens(gen, st, stops, max_new, stop_token, [&](int32_t t) { out.push_back(t); });
        if (end != strata_lab_stream::End::more) return end;
    }
    return strata_lab_stream::End::more;
}

} // namespace

int main() {
    const int32_t EOS = 248046, EOT = 248044;
    const std::vector<int32_t> stops{EOS, EOT};
    {   // a stop inside an MTP round's accepted run: the tokens before it go out, the stop is returned, nothing after it
        std::vector<int32_t> out;
        int32_t stop = -1;
        const auto end = run({{10}, {11, 12, EOS, 13, 14}, {15}}, stops, 100, out, stop);
        expect(end == strata_lab_stream::End::stop, "stop in a round: ends with stop");
        expect(out == std::vector<int32_t>({10, 11, 12}), "stop in a round: the tokens before it, in order");
        expect(stop == EOS, "stop in a round: the stop token returned");
    }
    {   // the other stop id, as the round's last (the verify's) token
        std::vector<int32_t> out;
        int32_t stop = -1;
        const auto end = run({{10}, {11, 12, 13, 14, EOT}}, stops, 100, out, stop);
        expect(end == strata_lab_stream::End::stop && stop == EOT && out.size() == 5u, "stop as a round's last token");
    }
    {   // the prefill's token is a stop
        std::vector<int32_t> out;
        int32_t stop = -1;
        const auto end = run({{EOS}, {1, 2}}, stops, 100, out, stop);
        expect(end == strata_lab_stream::End::stop && stop == EOS && out.empty(), "stop as the first token");
    }
    {   // max_new inside a round: exactly max_new tokens go out
        std::vector<int32_t> out;
        int32_t stop = -1;
        const auto end = run({{10}, {11, 12, 13, 14}}, stops, 3, out, stop);
        expect(end == strata_lab_stream::End::length && out == std::vector<int32_t>({10, 11, 12}) && stop == -1, "max_new in a round");
    }
    {   // stops off (the start-up replay): an EOS is a token like the others
        std::vector<int32_t> out;
        int32_t stop = -1;
        const auto end = run({{10}, {EOS, 12}}, {}, 3, out, stop);
        expect(end == strata_lab_stream::End::length && out == std::vector<int32_t>({10, EOS, 12}) && stop == -1, "stops off");
    }
    {   // a round that ends below max_new asks for more
        std::vector<int32_t> out;
        int32_t stop = -1;
        const auto end = run({{10}, {11, 12}}, stops, 10, out, stop);
        expect(end == strata_lab_stream::End::more && out.size() == 3u, "more");
    }
    if (failures == 0) std::printf("PASS strata_lab_stream\n");
    return failures == 0 ? 0 : 1;
}
