// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Non-blocking HTTP/1.1 connection reader/writer and peer disconnect detector for continuous-batching `tt-lab serve`.
#pragma once

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

namespace q38srv {

inline void set_nonblock_nodelay(int fd) {
    const int fdfl = ::fcntl(fd, F_GETFD, 0);
    if (fdfl >= 0) ::fcntl(fd, F_SETFD, fdfl | FD_CLOEXEC);
    const int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

inline bool flush_nonblock(int fd, std::string &buf, bool &disconnected) {
#ifdef MSG_NOSIGNAL
    constexpr int kSendFlags = MSG_NOSIGNAL | MSG_DONTWAIT;
#else
    constexpr int kSendFlags = MSG_DONTWAIT;
#endif
    while (!buf.empty()) {
        const ssize_t n = ::send(fd, buf.data(), buf.size(), kSendFlags);
        if (n > 0) {
            buf.erase(0u, size_t(n));
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            return false;
        } else {
            disconnected = true;
            buf.clear();
            return false;
        }
    }
    return true;
}

inline bool is_peer_closed(int fd, bool allow_half_close = false) {
    char b = 0;
    const ssize_t r = ::recv(fd, &b, 1u, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) return !allow_half_close;
    if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
}

inline std::string make_http_json(int status, const char *status_text, const std::string &body) {
    return "HTTP/1.1 " + std::to_string(status) + " " + status_text +
           "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
           "\r\nConnection: close\r\n\r\n" + body;
}

inline std::string make_http_err(int status, const char *status_text, const std::string &msg) {
    std::string body = "{\"error\":{\"message\":";
    append_json(body, msg);
    body += "}}";
    return make_http_json(status, status_text, body);
}

struct ReadingConn {
    int fd = -1;
    std::string raw;
    size_t hdr_end = std::string::npos;
    size_t content_len = 0u;
    std::string method, path, body;
    int err_code = 0; // 0=ok/reading, 400/413/501=http error, -1=eof/closed
    bool done = false;
    std::chrono::steady_clock::time_point created{};

    // Non-blocking incremental read; sets `done=true` when request complete or errored.
    void step_read() {
        constexpr size_t kMaxHdr = 64u * 1024u;
        constexpr size_t kMaxBody = 16u * 1024u * 1024u;
        char buf[8192];
        for (;;) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
            if (n > 0) {
                raw.append(buf, size_t(n));
                if (hdr_end == std::string::npos) {
                    hdr_end = raw.find("\r\n\r\n");
                    if (hdr_end == std::string::npos) {
                        if (raw.size() > kMaxHdr) { err_code = 413; done = true; return; }
                        continue;
                    }
                    const size_t line_end = raw.find("\r\n");
                    if (line_end == std::string::npos || line_end > hdr_end) { err_code = 400; done = true; return; }
                    const size_t sp1 = raw.find(' ');
                    const size_t sp2 = (sp1 != std::string::npos) ? raw.find(' ', sp1 + 1u) : std::string::npos;
                    if (sp1 == std::string::npos || sp2 == std::string::npos || sp2 >= line_end) {
                        err_code = 400; done = true; return;
                    }
                    method = raw.substr(0u, sp1);
                    path = raw.substr(sp1 + 1u, sp2 - sp1 - 1u);
                    if (const size_t qm = path.find('?'); qm != std::string::npos) path.resize(qm);

                    bool has_cl = false;
                    size_t pos = line_end + 2u;
                    while (pos < hdr_end) {
                        const size_t nl = raw.find("\r\n", pos);
                        const size_t lend = (nl == std::string::npos || nl > hdr_end) ? hdr_end : nl;
                        const size_t colon = raw.find(':', pos);
                        if (colon != std::string::npos && colon < lend) {
                            std::string k = raw.substr(pos, colon - pos);
                            for (char &ch : k) ch = char(std::tolower(static_cast<unsigned char>(ch)));
                            std::string v = raw.substr(colon + 1u, lend - colon - 1u);
                            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
                            while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.pop_back();
                            if (k == "transfer-encoding") {
                                for (char &ch : v) ch = char(std::tolower(static_cast<unsigned char>(ch)));
                                if (v.find("chunked") != std::string::npos) { err_code = 501; done = true; return; }
                            } else if (k == "content-length") {
                                if (v.empty() || !std::isdigit(static_cast<unsigned char>(v[0]))) {
                                    err_code = 400; done = true; return;
                                }
                                errno = 0;
                                char *endp = nullptr;
                                const unsigned long long cl = std::strtoull(v.c_str(), &endp, 10);
                                if (errno == ERANGE || !endp || *endp != '\0') {
                                    err_code = 400; done = true; return;
                                }
                                if (cl > kMaxBody) { err_code = 413; done = true; return; }
                                if (has_cl && content_len != size_t(cl)) { err_code = 400; done = true; return; }
                                content_len = size_t(cl);
                                has_cl = true;
                            }
                        }
                        pos = (nl == std::string::npos) ? hdr_end : (nl + 2u);
                    }
                }
                if (hdr_end != std::string::npos) {
                    if (raw.size() > hdr_end + 4u + kMaxBody) { err_code = 413; done = true; return; }
                    if (raw.size() - (hdr_end + 4u) >= content_len) {
                        body = raw.substr(hdr_end + 4u, content_len);
                        err_code = 0;
                        done = true;
                        return;
                    }
                }
            } else if (n == 0) {
                err_code = (hdr_end != std::string::npos && raw.size() - (hdr_end + 4u) >= content_len) ? 0 : -1;
                if (err_code == 0) body = raw.substr(hdr_end + 4u, content_len);
                done = true;
                return;
            } else if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
                return;
            } else {
                err_code = -1;
                done = true;
                return;
            }
        }
    }
};

struct DrainingConn {
    int fd = -1;
    std::string out_bytes;
    std::chrono::steady_clock::time_point created{};
};

} // namespace q38srv
