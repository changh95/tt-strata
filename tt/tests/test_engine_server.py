"""Our engine behind Strata's real, unmodified `serve/server.py` (docs/tt/protocol.md section 8, pattern of serve/test_quiet_cancel.py).

The server is imported from the repo and started in-process with its Popen redirected to our exe shim and the fake backend; requests go
through its HTTP API. No device, no model: this shows that the line protocol our engine speaks is the one the server accepts.
Needs jinja2 and psutil in the test interpreter (installed in .venv-tt).
"""
import json
import os
import shutil
import socket
import subprocess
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


# ---- unmodified serve/server.py in front of --backend lab (fake libstrata_lab.so) ---------------------------------------------------
QWEN_IM_END = 248046
QWEN_ENDOFTEXT = 248044


class QwenByteTokenizer(server.ByteTokenizer):
    """ByteTokenizer with Qwen's real EOS ids (engine_lab.EOS_IDS) so serve/server.py is exercised unmodified with --backend lab."""
    _OVERRIDE = {"<|im_end|>": QWEN_IM_END, "<|endoftext|>": QWEN_ENDOFTEXT}
    _REV = {QWEN_IM_END: b"<|im_end|>", QWEN_ENDOFTEXT: b"<|endoftext|>"}

    def encode_marked(self, text, parse_special=False, plain=()):
        out, marks, i = [], [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if (parse_special or s in self.ALWAYS) and text.startswith(s, i) and not any(
                        a <= i < b for a, b in plain):
                    out.append(self._OVERRIDE.get(s, 256 + k))
                    i += len(s)
                    marks.append((i, len(out)))
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out, marks

    def decode(self, ids, errors="replace"):
        out = bytearray()
        for t in ids:
            if t in self._REV:
                out.extend(self._REV[t])
            elif t >= 256:
                out.extend(self.SPECIALS[t - 256].encode("utf-8"))
            else:
                out.append(t)
        return out.decode("utf-8", errors=errors)


@pytest.fixture(scope="module")
def fake_lab_lib(tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler for the fake lab library")
    out = tmp_path_factory.mktemp("lab-srv") / "libfake_strata_lab.so"
    subprocess.run([cc, "-std=c11", "-O1", "-Wall", "-Werror", "-shared", "-fPIC", f"-I{ROOT / 'tt' / 'lab' / 'capi'}",
                    str(ROOT / "tt" / "tests" / "fake_strata_lab.c"), "-o", str(out)], check=True)
    return out


@pytest.fixture
def serving_lab(fake_lab_lib, tmp_path):
    made = []

    def make(*engine_args, env=None):
        real_popen = server.subprocess.Popen
        merged_env = {"FAKE_LAB_ASCII": "1", "STRATA_ENGINE_NICE": "0", **(env or {})}

        def spawn(cmd, **kw):
            e = dict(kw.get("env") or os.environ)
            e.update(merged_env)
            kw["env"] = e
            return real_popen([sys.executable, str(ENGINE), *cmd[1:]], **kw)

        args = ["--backend", "lab", "--lab-lib", str(fake_lab_lib), "--lab-model", str(tmp_path), "--context", "8192",
                "--lab-mtp", "4", "--lab-router-fmt", "bf16", "--lab-shexp-fmt", "bfp8", "--lab-decode-hifi2", *engine_args]
        with mock.patch.object(server.subprocess, "Popen", spawn):
            engine = server.StrataEngine("strata", args)
        service = server.Service(engine, QwenByteTokenizer(), server.ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        service.model_arch = "qwen4exp"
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


LAB_GREEDY = {**CHAT, "temperature": 0, "presence_penalty": 0, "frequency_penalty": 0}


def test_lab_handshake_greedy_and_draft_counts(serving_lab):
    engine, service, port = serving_lab()
    assert engine.alive() and engine.info.get("backend") == "lab" and engine.info.get("decode") == "bm-mtp4"
    assert (engine.info.get("lab_router_fmt"), engine.info.get("lab_shexp_fmt"), engine.info.get("lab_decode_fidelity")) == (
        "bf16", "bfp8", "hifi2")
    status, reply = post(port, {**LAB_GREEDY, "max_tokens": 5})
    assert status == 200 and reply["usage"]["completion_tokens"] == 5 and reply["choices"][0]["finish_reason"] == "length"
    content = reply["choices"][0]["message"]["content"]
    assert len(content) == 5 and content.isalpha() and content.islower()
    assert engine.last["drafts_accepted"] > 0 and engine.last["drafts_offered"] == 2 * engine.last["drafts_accepted"]
    status2, reply2 = post(port, {**LAB_GREEDY, "max_tokens": 5})
    assert status2 == 200 and reply2["choices"][0]["message"]["content"] == content


def test_lab_accepts_qwen4exp_instruct_default_sampling_with_presence_penalty(serving_lab):
    """Gate G9 (server_e2e.py greedy=False): serve/server.py injects presence_penalty=1.5 for qwen4exp instruct defaults."""
    engine, _, port = serving_lab()
    status, reply = post(port, {**CHAT, "max_tokens": 6})
    assert status == 200 and reply["usage"]["completion_tokens"] == 6
    content = reply["choices"][0]["message"]["content"]
    assert len(content) == 6 and content.isalpha() and content.islower()
    assert engine.alive()


def test_lab_accepts_top_k_zero_and_explicit_penalties(serving_lab):
    engine, _, port = serving_lab()
    status, reply = post(port, {**CHAT, "max_tokens": 4, "temperature": 0.8, "top_k": 0, "presence_penalty": 1.5,
                                "frequency_penalty": 0.2, "repetition_penalty": 1.1, "seed": 7})
    assert status == 200 and reply["usage"]["completion_tokens"] == 4 and engine.alive()


def test_lab_eos_stop_token_and_streaming_sse(serving_lab):
    engine, _, port = serving_lab(env={"FAKE_LAB_EOS_AFTER": "4"})
    status, reply = post(port, {**LAB_GREEDY, "max_tokens": 50})
    assert status == 200 and reply["choices"][0]["finish_reason"] == "stop"
    assert engine.last["finish"] == "stop" and engine.last["generated"] == 5
    body = json.dumps({**LAB_GREEDY, "max_tokens": 50, "stream": True}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        raw = r.read().decode("utf-8", errors="replace")
    assert "data: [DONE]" in raw and raw.count("data: {") >= 2


def test_lab_client_disconnect_sends_stop_and_recovers(serving_lab):
    engine, service, port = serving_lab(env={"FAKE_LAB_ROUND_MS": "20"})
    body = json.dumps({**CHAT, "max_tokens": 2000, "stream": True}).encode()
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    sock.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
    got = b""
    t_end = time.monotonic() + 10
    while b"data:" not in got and time.monotonic() < t_end:
        got += sock.recv(4096)
    assert b"data:" in got
    sock.close()
    status, reply = post(port, {**LAB_GREEDY, "max_tokens": 4})
    assert status == 200 and reply["usage"]["completion_tokens"] == 4 and engine.alive()
    assert service.history[-1]["engine_generated"] == 4


def test_lab_logprobs_400_and_fatal_error_503_exit_3(serving_lab):
    engine, _, port = serving_lab(env={"FAKE_LAB_FAIL_AT": "1"})
    status, reply = post(port, {**CHAT, "max_tokens": 3, "logprobs": True, "top_logprobs": 3})
    assert status == 400 and "logprobs" in json.dumps(reply) and engine.alive()
    status2, _ = post(port, {**LAB_GREEDY, "max_tokens": 10})
    assert status2 == 503
    t_end = time.monotonic() + 10
    while engine.proc.poll() is None and time.monotonic() < t_end:
        time.sleep(0.05)
    assert engine.proc.poll() == 3
