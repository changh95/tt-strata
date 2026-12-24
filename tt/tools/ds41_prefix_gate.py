#!/usr/bin/env python3
"""Q-D D4c DeepSeek-V4.1-Flash Prefix Tier + SSD Spill + SAVE/RESTORE Session File Silicon Gate.

Phases (driven directly over the strata-tt-engine stdin/stdout protocol):
  cold    --config CFG_OFF --prompts PROMPTS13 --out cold.json
          Cold reference for L=2048 and L=4096 (suffix=256, gen=64, DSpark ON).
  warm    --config CFG_ON  --prompts PROMPTS13 --cold cold.json --ssd-dir SSD_DIR --session-file SESS --out warm.json
          RAM cap = 40 MiB, SSD cap = 256 MiB (with keep.q38pfx sentinel in SSD_DIR):
            1. R1(2048) -> caches 2048 & 2112 in RAM
            2. R2(2048+256) -> RAM hit (RESUME==2048, reused==2048, 64/64 bit-exact vs cold!)
            3. R1(4096) -> caches 4096 & 4160 in RAM, evicts 2048 entries to SSD (*.ds41pfx)
            4. SAVE SESS -> atomic 2-entry DS41PFX1 session file
            5. R2(4096+256) -> RAM hit (RESUME==4096, reused==4096, 64/64 bit-exact vs cold!)
            6. R3(4096+reply1+256) -> conversation hit (reused >= 4096)
            7. R2(2048+256) again -> SSD hit (RESUME==2048, reused==2048, ssd_loaded >= 1, 64/64 bit-exact vs cold!)
            8. Verifies keep.q38pfx sentinel untouched and SSD stats in engine stderr on QUIT.
  restore --config CFG_RESTORE --prompts PROMPTS13 --warm warm.json --cold cold.json --session-file SESS --out restore.json
          Fresh engine (RAM cap = 512 MiB): RESTORE SESS -> R2(4096+256) (64/64 bit-exact vs cold) and
          R3(4096+reply1+256) (64/64 bit-exact vs warm), verifying RESTORED == SAVED and fast TTFT.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import prefix_check as PC  # noqa: E402


def load_prompts13(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        ids = doc.get("prompt_ids") or doc.get("prompt_token_ids")
        name = doc.get("name") or doc.get("prompt")
        out.append({"prompt": str(name), "prompt_token_ids": [int(x) for x in ids]})
    if len(out) < 2:
        raise SystemExit(f"{path}: need at least 2 prompts")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("phase", choices=("cold", "warm", "restore"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cold", help="warm/restore: cold.json path")
    ap.add_argument("--warm", help="restore: warm.json path")
    ap.add_argument("--ssd-dir", help="warm: SSD tier directory (pre-populated with keep.q38pfx sentinel)")
    ap.add_argument("--session-file", help="warm/restore: DS41PFX1 session file path")
    ap.add_argument("--suffix", type=int, default=256)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--gen-timeout", type=float, default=900.0)
    ns = ap.parse_args(argv)

    cfg = json.loads(Path(ns.config).read_text())
    out = Path(ns.out)
    prompts = load_prompts13(Path(ns.prompts))
    p2k, s256 = PC.build_case(prompts, 2048, ns.suffix)
    p4k, _ = PC.build_case(prompts, 4096, ns.suffix)

    if ns.phase == "cold":
        def work_cold(eng) -> dict:
            r2_2k = PC.one(eng, p2k + s256, ns.gen, ns.gen_timeout)
            print(f"cold L=2048+256: ttft={r2_2k['ttft_s']:.3f}s gen={len(r2_2k['tokens'])}", flush=True)
            r2_4k = PC.one(eng, p4k + s256, ns.gen, ns.gen_timeout)
            print(f"cold L=4096+256: ttft={r2_4k['ttft_s']:.3f}s gen={len(r2_4k['tokens'])}", flush=True)
            return {"phase": "cold", "r2_2k": r2_2k, "r2_4k": r2_4k}

        doc, errors = PC.run(cfg, out, work_cold)
        doc["errors"] = errors
        doc["pass"] = not errors and len(doc.get("r2_2k", {}).get("tokens", [])) == ns.gen and len(doc.get("r2_4k", {}).get("tokens", [])) == ns.gen
        out.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"ds41_prefix_gate cold: {'PASS' if doc['pass'] else 'FAIL'}", flush=True)
        return 0 if doc["pass"] else 1

    if ns.phase == "warm":
        if not ns.cold or not ns.ssd_dir or not ns.session_file:
            raise SystemExit("warm needs --cold, --ssd-dir and --session-file")
        cold = json.loads(Path(ns.cold).read_text())
        ssd_dir = Path(ns.ssd_dir)
        ssd_dir.mkdir(parents=True, exist_ok=True)
        sentinel = ssd_dir / "keep.q38pfx"
        sentinel.write_bytes(b"QWEN_SENTINEL_UNTOUCHED")
        sess_path = Path(ns.session_file)
        sess_path.parent.mkdir(parents=True, exist_ok=True)
        sess_path.unlink(missing_ok=True)

        def work_warm(eng) -> dict:
            # Odd prompt lengths (L+1) snapshot cleanly at exact prefill_chunk boundary L before step(L),
            # making R2(L+256) bit-identical to cold prefill while turn-end commits cleanly to even L+1+gen+1.
            r1_2k = PC.one(eng, p2k + [42], ns.gen, ns.gen_timeout)
            print(f"warm R1(2049->snap 2048): ttft={r1_2k['ttft_s']:.3f}s reused={r1_2k['reused']}", flush=True)
            r2_2k_ram = PC.one(eng, p2k + s256, ns.gen, ns.gen_timeout)
            print(f"warm R2(2048+256) RAM: ttft={r2_2k_ram['ttft_s']:.3f}s resume={r2_2k_ram['resume']} reused={r2_2k_ram['reused']}", flush=True)
            r1_4k = PC.one(eng, p4k + [42], ns.gen, ns.gen_timeout)
            print(f"warm R1(4097->snap 4096): ttft={r1_4k['ttft_s']:.3f}s reused={r1_4k['reused']}", flush=True)
            saved = PC.session_cmd(eng, "SAVE", str(sess_path))
            print(f"warm SAVE(4096): {saved['line']}", flush=True)
            r2_4k_ram = PC.one(eng, p4k + s256, ns.gen, ns.gen_timeout)
            print(f"warm R2(4096+256) RAM: ttft={r2_4k_ram['ttft_s']:.3f}s resume={r2_4k_ram['resume']} reused={r2_4k_ram['reused']}", flush=True)
            r3_4k = PC.one(eng, p4k + [42] + r1_4k["tokens"] + s256, ns.gen, ns.gen_timeout)
            print(f"warm R3(4097+reply+256): ttft={r3_4k['ttft_s']:.3f}s resume={r3_4k['resume']} reused={r3_4k['reused']}", flush=True)
            r2_2k_ssd = PC.one(eng, p2k + s256, ns.gen, ns.gen_timeout)
            print(f"warm R2(2048+256) SSD: ttft={r2_2k_ssd['ttft_s']:.3f}s resume={r2_2k_ssd['resume']} reused={r2_2k_ssd['reused']}", flush=True)
            return {"phase": "warm", "r1_2k": r1_2k, "r2_2k_ram": r2_2k_ram, "r1_4k": r1_4k,
                    "saved": saved, "r2_4k_ram": r2_4k_ram, "r3_4k": r3_4k, "r2_2k_ssd": r2_2k_ssd}

        doc, errors = PC.run(cfg, out, work_warm)
        err_text = out.with_suffix(".engine.err").read_text(encoding="utf-8", errors="replace") if out.with_suffix(".engine.err").is_file() else ""
        m = re.search(r"SSD \d+ entries .*?, (\d+) stored .*?, (\d+) read back .*?, (\d+) dropped, (\d+) failed", err_text)
        ssd_stats = {"stored": int(m.group(1)), "loaded": int(m.group(2)), "dropped": int(m.group(3)), "failed": int(m.group(4))} if m else None
        sentinel_ok = sentinel.is_file() and sentinel.read_bytes() == b"QWEN_SENTINEL_UNTOUCHED"
        checks = {
            "r2_2k_ram_exact": doc.get("r2_2k_ram", {}).get("tokens") == cold["r2_2k"]["tokens"],
            "r2_2k_ram_reused": doc.get("r2_2k_ram", {}).get("reused") == 2048 and doc.get("r2_2k_ram", {}).get("resume") == 2048,
            "r2_4k_ram_exact": doc.get("r2_4k_ram", {}).get("tokens") == cold["r2_4k"]["tokens"],
            "r2_4k_ram_reused": doc.get("r2_4k_ram", {}).get("reused") == 4096 and doc.get("r2_4k_ram", {}).get("resume") == 4096,
            "r2_2k_ssd_exact": doc.get("r2_2k_ssd", {}).get("tokens") == cold["r2_2k"]["tokens"],
            "r2_2k_ssd_reused": doc.get("r2_2k_ssd", {}).get("reused") == 2048 and doc.get("r2_2k_ssd", {}).get("resume") == 2048,
            "r3_4k_reused": (doc.get("r3_4k", {}).get("reused") or 0) >= 4096,
            "save_ok": bool(doc.get("saved", {}).get("ok")) and sess_path.is_file() and sess_path.stat().st_size == doc.get("saved", {}).get("bytes"),
            "ssd_stats_ok": bool(ssd_stats and ssd_stats["stored"] >= 1 and ssd_stats["loaded"] >= 1 and ssd_stats["failed"] == 0),
            "sentinel_q38pfx_untouched": sentinel_ok,
        }
        doc["ssd_stats"] = ssd_stats
        doc["checks"] = checks
        doc["errors"] = errors
        doc["pass"] = not errors and all(checks.values())
        out.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"ds41_prefix_gate warm checks={checks} ssd_stats={ssd_stats}", flush=True)
        print(f"ds41_prefix_gate warm: {'PASS' if doc['pass'] else 'FAIL'}", flush=True)
        return 0 if doc["pass"] else 1

    # phase == "restore"
    if not ns.warm or not ns.cold or not ns.session_file:
        raise SystemExit("restore needs --warm, --cold and --session-file")
    warm = json.loads(Path(ns.warm).read_text())
    cold = json.loads(Path(ns.cold).read_text())

    def work_restore(eng) -> dict:
        restored = PC.session_cmd(eng, "RESTORE", str(Path(ns.session_file).resolve()))
        print(f"restore RESTORE: {restored['line']}", flush=True)
        r2_4k = PC.one(eng, p4k + s256, ns.gen, ns.gen_timeout)
        print(f"restore R2(4096+256): ttft={r2_4k['ttft_s']:.3f}s resume={r2_4k['resume']} reused={r2_4k['reused']}", flush=True)
        r3_4k = PC.one(eng, p4k + [42] + warm["r1_4k"]["tokens"] + s256, ns.gen, ns.gen_timeout)
        print(f"restore R3(4097+reply+256): ttft={r3_4k['ttft_s']:.3f}s resume={r3_4k['resume']} reused={r3_4k['reused']}", flush=True)
        return {"phase": "restore", "restored": restored, "r2_4k": r2_4k, "r3_4k": r3_4k}

    doc, errors = PC.run(cfg, out, work_restore)
    checks = {
        "restore_ok": bool(doc.get("restored", {}).get("ok")) and doc.get("restored", {}).get("tokens") == warm["saved"]["tokens"],
        "r2_4k_exact_vs_cold": doc.get("r2_4k", {}).get("tokens") == cold["r2_4k"]["tokens"],
        "r2_4k_reused": doc.get("r2_4k", {}).get("reused") == 4096 and doc.get("r2_4k", {}).get("resume") == 4096,
        "r3_4k_exact_vs_warm": doc.get("r3_4k", {}).get("tokens") == warm["r3_4k"]["tokens"],
        "r3_4k_reused_eq_warm": doc.get("r3_4k", {}).get("reused") == warm["r3_4k"]["reused"] and (doc.get("r3_4k", {}).get("reused") or 0) > 4096,
    }
    doc["checks"] = checks
    doc["errors"] = errors
    doc["pass"] = not errors and all(checks.values())
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"ds41_prefix_gate restore checks={checks}", flush=True)
    print(f"ds41_prefix_gate restore: {'PASS' if doc['pass'] else 'FAIL'}", flush=True)
    return 0 if doc["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
