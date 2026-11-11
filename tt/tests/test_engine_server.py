"""Our engine behind Strata's real, unmodified `serve/server.py` (docs/tt/protocol.md section 8, pattern of serve/test_quiet_cancel.py).

The server is imported from the repo and started in-process with its Popen redirected to our exe shim and the fake backend; requests go
through its HTTP API. No device, no model: this shows that the line protocol our engine speaks is the one the server accepts.
Needs jinja2 and psutil in the test interpreter (installed in .venv-tt).
"""
import json
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "tt" / "engine" / "strata-tt-engine"
sys.path.insert(0, str(ROOT))
server = pytest.importorskip("serve.server", reason="the Strata server needs jinja2 (and psutil)")

BYTE_IM_END = 257                                  # ByteTokenizer: specials start at 256, "<|im_end|>" is the second


@pytest.fixture
def serving():
    made = []

    def make(*engine_args):
        real_popen = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real_popen([sys.executable, str(ENGINE), *cmd[1:]], **kw)):
            engine = server.StrataEngine("strata", ["--backend", "fake", "--fake-ascii", "--fake-eos-id", str(BYTE_IM_END), *engine_args])
        service = server.Service(engine, server.ByteTokenizer(), server.ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        http = server.serve(service, port=0)
        made.append((engine, http))
        return engine, service, http.server_address[1]

    yield make
    for engine, http in made:
        try:
            engine._send("STOP")
        except Exception:                           # noqa: BLE001
            pass
        http.shutdown()
        http.server_close()
        engine.close()


def post(port, body, timeout=20):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


CHAT = {"model": "m", "messages": [{"role": "user", "content": "hello"}], "reasoning_effort": "none"}


def test_the_server_accepts_our_handshake_and_a_full_request(serving):
    engine, service, port = serving()
    assert engine.alive() and engine.info.get("backend") == "fake" and engine.info.get("version") == "0.1.59"
    status, reply = post(port, {**CHAT, "max_tokens": 5, "temperature": 0})
    assert status == 200
    assert reply["usage"]["completion_tokens"] == 5 and reply["choices"][0]["finish_reason"] == "length"
    content = reply["choices"][0]["message"]["content"]
    assert len(content) == 5 and content.isalpha() and content.islower()
    assert service.history[-1]["engine_generated"] == 5            # the server parsed our DONE (generated field)
    assert engine.last["finish"] == "length" and engine.last["reused"] == 0
    status2, reply2 = post(port, {**CHAT, "max_tokens": 5, "temperature": 0})
    assert reply2["choices"][0]["message"]["content"] == content    # greedy and deterministic


def test_our_stop_token_line_makes_the_server_report_stop(serving):
    engine, service, port = serving("--fake-eos-after", "4")
    status, reply = post(port, {**CHAT, "max_tokens": 50})
    assert status == 200
    assert reply["choices"][0]["finish_reason"] == "stop"
    assert engine.last["finish"] == "stop" and engine.last["generated"] == 5     # 4 letters and the stop token


def test_sampling_keys_the_server_sends_are_accepted(serving):
    engine, service, port = serving()
    status, reply = post(port, {**CHAT, "max_tokens": 3, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5, "seed": 7})
    assert status == 200 and reply["usage"]["completion_tokens"] == 3


def test_logprobs_request_is_a_400_and_the_engine_stays_up(serving):
    engine, service, port = serving()
    status, reply = post(port, {**CHAT, "max_tokens": 3, "logprobs": True, "top_logprobs": 3})
    assert status == 400 and "logprobs" in json.dumps(reply)
    assert engine.alive()
    assert post(port, {**CHAT, "max_tokens": 2})[0] == 200


def test_client_disconnect_sends_stop_and_the_next_request_works(serving):
    engine, service, port = serving("--fake-token-ms", "20")
    body = json.dumps({**CHAT, "max_tokens": 2000, "stream": True}).encode()
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    sock.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
    got = b""
    t_end = time.monotonic() + 10
    while b"data:" not in got and time.monotonic() < t_end:
        got += sock.recv(4096)
    assert b"data:" in got
    sock.close()
    status, reply = post(port, {**CHAT, "max_tokens": 4, "temperature": 0})
    assert status == 200 and reply["usage"]["completion_tokens"] == 4
    assert engine.alive()
    assert service.history[-1]["engine_generated"] == 4              # the next request recorded its own DONE, not the cancelled one's


def test_a_fatal_error_line_ends_the_request_with_503_and_exit_code_3(serving):
    engine, service, port = serving("--fake-fail-at", "1")
    status, reply = post(port, {**CHAT, "max_tokens": 10})
    assert status == 503
    t_end = time.monotonic() + 10
    while engine.proc.poll() is None and time.monotonic() < t_end:
        time.sleep(0.05)
    assert engine.proc.poll() == 3
