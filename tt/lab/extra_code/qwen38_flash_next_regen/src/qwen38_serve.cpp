// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Single-Threaded Non-Blocking `poll()` Continuous-Batching OpenAI HTTP/1.1 + SSE Server
// for Unified 480-Core Qwen3.8-Flash-Next (`tt-lab serve`, B = 1..8, MTP-3/4, CoW Prefix Cache, Vision).
#include "qwen38_serve.h"
#include "qwen38_engine.h"
#include "qwen38_serve_http.h"

#include <arpa/inet.h>
#include <csignal>
#include <cstdio>
#include <deque>
#include <netinet/in.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace q38srv {
namespace {

static const uint8_t kSrvPfBrisc[] = {
#include "brisc_qwen38_prefill.inc"
};
static const uint8_t kSrvPfTr0[] = {
#include "trisc0_pf.inc"
};
static const uint8_t kSrvPfTr1[] = {
#include "trisc1_pf.inc"
};
static const uint8_t kSrvPfTr2[] = {
#include "trisc2_pf.inc"
};
static const uint8_t kSrvDecBrisc[] = {
#include "brisc_qwen38_decode.inc"
};
static const uint8_t kSrvBmBrisc[] = {
#include "brisc_qwen38_batch_mtp.inc"
};
static const uint8_t kSrvSwitchStub[] = {
#include "brisc_switch_stub.inc"
};

q38uni::FirmwareBlobs get_serve_blobs() {
    return {kSrvPfBrisc, sizeof(kSrvPfBrisc), kSrvPfTr0, sizeof(kSrvPfTr0), kSrvPfTr1, sizeof(kSrvPfTr1),
            kSrvPfTr2,   sizeof(kSrvPfTr2),   kSrvDecBrisc, sizeof(kSrvDecBrisc), kSrvBmBrisc, sizeof(kSrvBmBrisc),
            kSrvSwitchStub, sizeof(kSrvSwitchStub)};
}

volatile sig_atomic_t g_stop = 0;

void on_sig(int) { g_stop = 1; }

struct PendingReq {
    ParsedRequest parsed;
    Json req_json; // Kept only for chat multimodal encoding at admission!
    bool is_chat = true;
    std::string raw_prompt;
    size_t raw_body_bytes = 0u;
};

} // namespace

bool run_qwen38_serve(const ServeOpts &opts) {
    struct sigaction sa{};
    sa.sa_handler = on_sig;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);
    g_stop = 0;

    UnifiedEngine eng;
    eng.load(opts, get_serve_blobs());

    const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        std::perror("socket");
        eng.shutdown();
        return false;
    }
    int opt = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    set_nonblock_nodelay(srv);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(opts.port);
    if (::inet_pton(AF_INET, opts.host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || ::listen(srv, SOMAXCONN) != 0) {
        std::perror("bind/listen");
        ::close(srv);
        eng.shutdown();
        return false;
    }
    std::printf("[serve] Listening on http://%s:%u model=%s (continuous batch B<=%u, /v1/chat/completions, "
                "/v1/completions, /v1/models, /health)\n",
                opts.host.c_str(), unsigned(opts.port), opts.served_model_name.c_str(), opts.max_users);
    std::fflush(stdout);

    std::vector<ReadingConn> reading;
    std::vector<DrainingConn> draining;
    std::deque<PendingReq> pending;
    uint64_t next_req_id = 0u;
    struct ServeCleanup {
        int srv_fd;
        UnifiedEngine &e;
        std::vector<ReadingConn> &r;
        std::vector<DrainingConn> &d;
        std::deque<PendingReq> &p;
        ~ServeCleanup() {
            for (auto &rc : r) if (rc.fd >= 0) ::close(rc.fd);
            for (auto &dc : d) if (dc.fd >= 0) ::close(dc.fd);
            for (auto &pr : p) if (pr.parsed.fd >= 0) ::close(pr.parsed.fd);
            for (uint32_t u = 0u; u < e.max_users(); ++u) {
                if (e.slot(u).active && e.slot(u).req.fd >= 0) {
                    ::close(e.slot(u).req.fd);
                    e.slot(u).req.fd = -1;
                }
            }
            if (srv_fd >= 0) ::close(srv_fd);
            e.shutdown();
        }
    } cleanup{srv, eng, reading, draining, pending};

    auto queue_drain = [&](int fd, std::string &&bytes) {
        bool disc = false;
        flush_nonblock(fd, bytes, disc);
        if (bytes.empty() || disc) { ::close(fd); return; }
        draining.push_back(DrainingConn{fd, std::move(bytes), std::chrono::steady_clock::now()});
    };

    auto accept_and_read = [&](int poll_ms) {
        std::vector<pollfd> pfds;
        pfds.reserve(1u + reading.size() + draining.size() + opts.max_users);
        pfds.push_back(pollfd{srv, POLLIN, 0});
        for (const auto &rc : reading) pfds.push_back(pollfd{rc.fd, POLLIN, 0});
        for (const auto &dc : draining) pfds.push_back(pollfd{dc.fd, POLLOUT, 0});
        for (uint32_t u = 0u; u < opts.max_users; ++u) {
            const auto &s = eng.slot(u);
            if (s.active && s.req.fd >= 0) {
                short ev = POLLIN;
                if (!s.out_bytes.empty()) ev |= POLLOUT;
                pfds.push_back(pollfd{s.req.fd, ev, 0});
            }
        }
        if (::poll(pfds.data(), nfds_t(pfds.size()), poll_ms) < 0 && errno != EINTR) return;

        // 1. Accept all ready incoming connections.
        for (;;) {
            sockaddr_in caddr{};
            socklen_t clen = sizeof(caddr);
            const int cfd = ::accept(srv, reinterpret_cast<sockaddr *>(&caddr), &clen);
            if (cfd < 0) break;
            set_nonblock_nodelay(cfd);
            reading.push_back(ReadingConn{cfd, {}, std::string::npos, 0u, {}, {}, {}, 0, false,
                                          std::chrono::steady_clock::now()});
        }

        const auto now = std::chrono::steady_clock::now();

        // 2. Step all reading connections and immediately dispatch /health, /v1/models, errors, or enqueue inference!
        for (size_t i = 0u; i < reading.size();) {
            auto &rc = reading[i];
            rc.step_read();
            if (!rc.done && std::chrono::duration<double>(now - rc.created).count() > 15.0) {
                rc.err_code = -1;
                rc.done = true;
            }
            if (!rc.done) { ++i; continue; }
            const int fd = rc.fd;
            if (rc.err_code == -1) {
                ::close(fd);
            } else if (rc.err_code == 400) {
                queue_drain(fd, make_http_err(400, "Bad Request", "malformed HTTP request"));
            } else if (rc.err_code == 413) {
                queue_drain(fd, make_http_err(413, "Payload Too Large", "request exceeds 16 MiB limit"));
            } else if (rc.err_code == 501) {
                queue_drain(fd, make_http_err(501, "Not Implemented", "chunked transfer-encoding unsupported"));
            } else if (rc.method == "GET" && rc.path == "/health") {
                std::string hb = "{\"status\":\"ok\",\"model\":";
                append_json(hb, opts.served_model_name);
                hb += ",\"chips\":4,\"cores\":480,\"active_users\":" + std::to_string(eng.active_count()) +
                      ",\"max_users\":" + std::to_string(opts.max_users) +
                      ",\"queued\":" + std::to_string(pending.size()) +
                      ",\"prefix_cache_entries\":" + std::to_string(eng.prefix_cache().used_entries()) +
                      ",\"decode_waves\":" + std::to_string(eng.total_waves()) + "}";
                queue_drain(fd, make_http_json(200, "OK", hb));
            } else if (rc.method == "GET" && rc.path == "/v1/models") {
                std::string mb = "{\"object\":\"list\",\"data\":[{\"id\":";
                append_json(mb, opts.served_model_name);
                mb += ",\"object\":\"model\"}]}";
                queue_drain(fd, make_http_json(200, "OK", mb));
            } else if (rc.method == "POST" && (rc.path == "/v1/chat/completions" || rc.path == "/v1/completions")) {
                try {
                    if (!is_valid_utf8(rc.body)) throw std::runtime_error("invalid UTF-8 in request body");
                    const Json req = parse_json(rc.body);
                    if (req.type != Json::Type::object) throw std::runtime_error("JSON object required");
                    PendingReq pr{};
                    pr.is_chat = (rc.path == "/v1/chat/completions");
                    pr.raw_body_bytes = rc.body.size();
                    pr.parsed.req_id = ++next_req_id;
                    pr.parsed.fd = fd;
                    pr.parsed.arrive_time = now;
                    parse_common_fields(req, opts.max_seq_len, pr.is_chat, pr.parsed);
                    if (pr.is_chat) {
                        const Json *msgs = req.find("messages");
                        if (!msgs || msgs->type != Json::Type::array || msgs->items.empty())
                            throw std::runtime_error("non-empty messages array required");
                        pr.req_json = req;
                    } else {
                        const Json *p = req.find("prompt");
                        if (p && p->type == Json::Type::string) pr.raw_prompt = p->text;
                        else if (p && p->type == Json::Type::array && p->items.size() == 1u &&
                                 p->items[0].type == Json::Type::string)
                            pr.raw_prompt = p->items[0].text;
                        else
                            throw std::runtime_error("prompt string required");
                    }
                    pending.push_back(std::move(pr));
                } catch (const std::exception &e) {
                    queue_drain(fd, make_http_err(400, "Bad Request", e.what()));
                }
            } else {
                queue_drain(fd, make_http_err(404, "Not Found", "not found"));
            }
            reading.erase(reading.begin() + ptrdiff_t(i));
        }

        // 3. Flush draining sockets.
        for (size_t i = 0u; i < draining.size();) {
            bool disc = false;
            flush_nonblock(draining[i].fd, draining[i].out_bytes, disc);
            if (draining[i].out_bytes.empty() || disc ||
                std::chrono::duration<double>(now - draining[i].created).count() > 30.0) {
                ::close(draining[i].fd);
                draining.erase(draining.begin() + ptrdiff_t(i));
            } else {
                ++i;
            }
        }
    };

    auto flush_active_io = [&]() {
        for (uint32_t u = 0u; u < opts.max_users; ++u) {
            auto &s = eng.slot(u);
            if (!s.active) continue;
            if (s.req.fd >= 0 && !s.out_bytes.empty()) {
                flush_nonblock(s.req.fd, s.out_bytes, s.client_disconnected);
            }
            if (!s.finished && !s.client_disconnected && s.req.fd >= 0 &&
                is_peer_closed(s.req.fd, !s.req.stream)) {
                s.client_disconnected = true;
            }
            if (s.client_disconnected) {
                const int fd = s.req.fd;
                s.req.fd = -1;
                if (fd >= 0) ::close(fd);
                eng.release_slot(u, false);
            } else if (s.finished) {
                const int fd = s.req.fd;
                std::string rem = std::move(s.out_bytes);
                s.req.fd = -1;
                eng.release_slot(u, true);
                if (fd >= 0) queue_drain(fd, std::move(rem));
            }
        }
    };

    while (!g_stop) {
        const bool busy = (eng.active_count() > 0u) || (!pending.empty() && eng.find_free_slot() >= 0);
        accept_and_read(busy ? 0 : 50);
        flush_active_io();

        // Admit pending requests into free slots as a batch (1 ms peek for solo B=1; up to 15 ms wall-clock coalescing
        // once >= 2 concurrent clients or active incoming bytes are detected, immune to slowloris/POLLOUT spin!).
        if (!g_stop && !pending.empty() && eng.find_free_slot() >= 0) {
            if (eng.active_count() == 0u && pending.size() < opts.max_users) {
                auto reading_bytes = [&]() {
                    size_t n = 0u;
                    for (const auto &rc : reading) n += rc.raw.size();
                    return n;
                };
                size_t prev_rb = reading_bytes();
                const bool huge_solo =
                    (pending.size() == 1u && reading.empty() && pending.front().raw_body_bytes > 12000u);
                if (!huge_solo) accept_and_read(1);
                const size_t cur_rb = reading_bytes();
                if (pending.size() >= 2u || cur_rb > prev_rb) {
                    using Clock = std::chrono::steady_clock;
                    const auto hard_end = Clock::now() + std::chrono::milliseconds(15);
                    auto quiet_end = Clock::now() + std::chrono::milliseconds(4);
                    prev_rb = cur_rb;
                    while (!g_stop && pending.size() < opts.max_users) {
                        const auto now_c = Clock::now();
                        if (now_c >= hard_end || now_c >= quiet_end) break;
                        const size_t bp = pending.size(), br = reading.size();
                        accept_and_read(1);
                        const size_t rb = reading_bytes();
                        if (pending.size() > bp || reading.size() > br || rb > prev_rb) {
                            quiet_end = Clock::now() + std::chrono::milliseconds(4);
                        }
                        prev_rb = rb;
                    }
                }
            }
            std::vector<std::pair<uint32_t, ParsedRequest>> batch;
            std::vector<int> batch_fds;
            uint32_t used_mask = 0u;
            while (!g_stop && !pending.empty()) {
                int free_u = -1;
                for (uint32_t u = 0u; u < opts.max_users; ++u) {
                    if (!eng.slot(u).active && !(used_mask & (1u << u))) { free_u = int(u); break; }
                }
                if (free_u < 0) break;
                PendingReq pr = std::move(pending.front());
                pending.pop_front();
                const int fd = pr.parsed.fd;
                if (is_peer_closed(fd, !pr.parsed.stream)) { ::close(fd); continue; }
                try {
                    if (pr.is_chat) {
                        const Json *msgs = pr.req_json.find("messages");
                        const Json *tools = pr.req_json.find("tools");
                        eng.prepare_multimodal_prompt(*msgs, tools, pr.parsed);
                    } else {
                        pr.parsed.prompt_tokens = eng.tokenizer.encode(pr.raw_prompt);
                    }
                    if (pr.parsed.prompt_tokens.empty()) throw std::runtime_error("empty prompt after tokenization");
                    if (pr.parsed.prompt_tokens.size() >= size_t(opts.max_seq_len)) {
                        throw std::runtime_error("prompt length (" + std::to_string(pr.parsed.prompt_tokens.size()) +
                                                 ") exceeds --context (" + std::to_string(opts.max_seq_len) + ")");
                    }
                    used_mask |= (1u << uint32_t(free_u));
                    batch_fds.push_back(fd);
                    batch.emplace_back(uint32_t(free_u), std::move(pr.parsed));
                } catch (const std::exception &e) {
                    queue_drain(fd, make_http_err(400, "Bad Request", e.what()));
                }
            }
            if (!batch.empty()) {
                if (g_stop) {
                    for (int fd : batch_fds) if (fd >= 0) ::close(fd);
                    break;
                }
                try {
                    eng.admit_batch(batch);
                } catch (const std::exception &e) {
                    for (size_t i = 0; i < batch.size(); ++i) {
                        const uint32_t u = batch[i].first;
                        const int fd = batch_fds[i];
                        bool hdr_sent = false;
                        std::string pending_out;
                        if (eng.slot(u).active) {
                            hdr_sent = eng.slot(u).sse_hdr_sent;
                            pending_out = std::move(eng.slot(u).out_bytes);
                            eng.slot(u).req.fd = -1;
                            eng.release_slot(u, false);
                        }
                        if (hdr_sent) {
                            if (!pending_out.empty()) queue_drain(fd, std::move(pending_out));
                            else ::close(fd);
                        } else {
                            queue_drain(fd, make_http_err(500, "Internal Server Error", e.what()));
                        }
                    }
                }
                flush_active_io();
                accept_and_read(0);
            }
        }

        if (!g_stop && eng.active_count() > 0u) {
            try {
                eng.step_active();
            } catch (const std::exception &e) {
                std::fprintf(stderr, "[serve] step_active error: %s\n", e.what());
                for (uint32_t u = 0u; u < opts.max_users; ++u) {
                    auto &s = eng.slot(u);
                    if (!s.active) continue;
                    const int sfd = s.req.fd;
                    const bool hs = s.sse_hdr_sent;
                    s.req.fd = -1;
                    eng.release_slot(u, false);
                    if (sfd >= 0) {
                        if (hs) ::close(sfd);
                        else queue_drain(sfd, make_http_err(500, "Internal Server Error", e.what()));
                    }
                }
            }
            flush_active_io();
        }
    }

    std::printf("[serve] Signal received, shutting down cleanly...\n");
    std::fflush(stdout);
    return true;
}

} // namespace q38srv
