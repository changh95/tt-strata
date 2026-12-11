"""tt/tools/multi_e2e.py (Q-L C1, gates C1-5 / C1-6): its pure parts, then the whole tool against Strata's real, unmodified server
in process, in front of our engine with the fake backend's user slots (`--backend fake --batch 3`). No device."""
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "tt" / "engine" / "strata-tt-engine"
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import multi_e2e as E  # noqa: E402


# ---- pure parts --------------------------------------------------------------------------------------------------------------------
def test_each_client_has_its_own_prompt_and_the_same_one_every_run():
    a, b = E.filler(0, 5), E.filler(1, 5)
    assert a != b and a.splitlines()[0] != b.splitlines()[0]                    # no shared cached prefix between clients
    assert E.filler(0, 5) == a and E.filler(0, 5, seed=1) != a
    assert len(a.splitlines()) == 7 and a.endswith(E.TASK)


def test_fit_notes_finds_the_largest_count_under_the_target():
    count = lambda k: 40 + 23 * k                                                 # noqa: E731
    k = E.fit_notes(count, 1024)
    assert count(k) <= 1024 < count(k + 1)
    assert E.fit_notes(count, 10) == 1


def test_the_sse_reader_takes_data_lines_and_stops_at_done():
    raw = [b": keep-alive\n", b"\n", b'data: {"choices": [{"delta": {"content": "a"}}]}\n', b"data: [DONE]\n", b'data: {"x": 1}\n']
    assert list(E.sse_events(raw)) == [{"choices": [{"delta": {"content": "a"}}]}, None]


def chunk(content=None, reasoning=None, finish=None, usage=None, timings=None):
    delta = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    c = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage:
        c["usage"] = usage
    if timings:
        c["timings"] = timings
    return c


def test_a_stream_gives_ttft_tokens_and_its_own_rate():
    times = iter([1.0, 1.5, 1.7, 2.1, 2.5, 2.5])
    events = [chunk(content=""), chunk(reasoning="r"), chunk(content="a"), chunk(content="b"),
              chunk(finish="length", usage={"prompt_tokens": 9, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 4}},
                    timings={"predicted_per_second": 12.5}), None]
    r = E.stream_result(iter(events), 0.5, clock=lambda: next(times))
    assert r["ttft_s"] == 1.0 and r["chunks"] == 3 and r["finish"] == "length" and r["done_marker"] and r["text"] == "ab"
    r.update(status=200, t_send=0.5, t_end=2.6)
    f = E.request_figures(r)
    assert f["output_tokens"] == 5 and f["cached_tokens"] == 4 and f["prompt_tokens"] == 9 and f["server_tok_s"] == 12.5
    assert f["output_tok_s"] == round(4 / (2.1 - 1.5), 2) and f["wall_s"] == 2.1 and E.answered(r)


def test_a_client_that_hangs_up_stops_reading_and_is_not_an_answer():
    events = iter([chunk(content="a"), chunk(content="b"), chunk(content="c"), chunk(finish="stop")])
    r = E.stream_result(events, 0.0, stop_after=2)
    assert r["chunks"] == 2 and r["stopped_early"] and r["finish"] is None
    r.update(status=200)
    assert not E.answered(r)
    assert not E.answered({"status": 500, "error": "x"})


def test_the_summary_counts_tokens_over_the_wall_time_from_first_send_to_last_end():
    def req(t_send, t_end, out, ttft):
        return {"status": 200, "t_send": t_send, "t_end": t_end, "ttft_s": ttft, "t_first": t_send + ttft, "t_last": t_end,
                "finish": "length", "usage": {"completion_tokens": out}}
    s = E.summarize([req(0.0, 4.0, 100, 0.5), req(1.0, 5.0, 60, 1.5)])
    assert s["output_tokens"] == 160 and s["wall_s"] == 5.0 and s["total_output_tok_s"] == 32.0
    assert s["ttft_s"] == {"min": 0.5, "median": 1.0, "max": 1.5, "mean": 1.0} and s["requests"] == 2
    assert E.summarize([])["total_output_tok_s"] is None


def test_the_chat_body_is_greedy_without_the_servers_penalties():
    b = E.chat_body("hi", 16)
    assert b["temperature"] == 0 and b["presence_penalty"] == 0 and b["stream"] is True and b["max_tokens"] == 16


# ---- the whole tool against the real server and our engine (fake backend, 3 users) ---------------------------------------------------
@pytest.fixture
def multi_server():
    sys.path.insert(0, str(ROOT))
    server = pytest.importorskip("serve.server", reason="the Strata server needs jinja2 (and psutil)")
    real = server.subprocess.Popen
    with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(ENGINE), *cmd[1:]], **kw)):
        engine = server.StrataEngine("strata", ["--backend", "fake", "--fake-ascii", "--fake-eos-id", "257", "--fake-token-ms", "15",
                                                "--batch", "3"])
    service = server.Service(engine, server.ByteTokenizer(), server.ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
    http = server.serve(service, port=0)
    yield engine, http.server_address[1]
    http.shutdown()
    http.server_close()
    engine.close()


@pytest.mark.slow
def test_the_tool_measures_cancels_one_client_alone_and_queues_beyond_the_slots(multi_server, tmp_path):
    engine, port = multi_server
    assert engine.multi == 3
    out = tmp_path / "report.json"
    rc = E.main(["--port", str(port), "--out", str(out), "--clients", "3", "--prompt-tokens", "300", "--max-tokens", "30",
                 "--queue-requests", "5", "--cancel-after", "3", "--timeout", "60"])
    rep = json.loads(out.read_text())
    assert rc == 0 and rep["ok"], json.dumps(rep, indent=1)[:2000]
    assert rep["server"]["concurrency"]["serving"] == 3
    thr = rep["phases"]["throughput"]
    assert [r["output_tokens"] for r in thr["requests"]] == [30, 30, 30]
    assert all(150 <= r["prompt_tokens"] <= 450 for r in thr["requests"])          # sized with the server's count_tokens (bytes here)
    assert thr["summary"]["total_output_tok_s"] > 0 and thr["summary"]["ttft_s"]["max"] is not None
    assert all(r["output_tok_s"] for r in thr["requests"])
    cancel = rep["phases"]["cancel"]
    assert cancel["left_after_chunks"] == 3 and cancel["others_ok"] and cancel["after"]["output_tokens"] == 8
    q = rep["phases"]["queue"]
    assert q["sent"] == 5 and q["answered"] == 5
    assert engine.alive() and engine.rid_q == {}


def test_parse_sweep():
    assert E.parse_sweep("1:1024, 8:4096") == [(1, 1024), (8, 4096)]
    assert E.parse_sweep("") == []
    for bad in ("x:1", "1:", "0:100", "4"):
        with pytest.raises(ValueError):
            E.parse_sweep(bad)


def test_the_sweep_phase_needs_pairs(tmp_path):
    with pytest.raises(SystemExit):
        E.main(["--port", "1", "--out", str(tmp_path / "r.json"), "--phases", "sweep"])


@pytest.mark.slow
def test_the_sweep_runs_every_pair_on_one_server(multi_server, tmp_path):
    engine, port = multi_server
    out = tmp_path / "report.json"
    rc = E.main(["--port", str(port), "--out", str(out), "--phases", "sweep", "--sweep", "1:200,3:200", "--max-tokens", "12",
                 "--timeout", "60"])
    rep = json.loads(out.read_text())
    assert rc == 0 and rep["ok"], json.dumps(rep, indent=1)[:2000]
    runs = rep["phases"]["sweep"]["runs"]
    assert [(r["clients"], len(r["requests"])) for r in runs] == [(1, 1), (3, 3)]
    assert all(q["output_tokens"] == 12 for r in runs for q in r["requests"])
