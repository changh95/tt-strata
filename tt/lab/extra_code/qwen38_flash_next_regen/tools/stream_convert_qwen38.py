#!/usr/bin/env python3
"""Streaming shard-by-shard HuggingFace -> TTQ + PLE weight converter for Qwen3.8-Flash-Next.

Streaming conversion guarantees:
  - Streams 1 shard at a time (optional 1-shard prefetch -> max ~5.6 GB temp disk)
  - Deletes every raw safetensors shard immediately after C++ quantization
  - Checks disk free >= 25 GB before every shard (hard abort if low)
  - Resumable via done_shards.txt; verifies config.json SHA-256 and writes SHA256SUMS at finish
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = "Qwen/Qwen3.8-Flash-Next"
REV = "de4b8e4d43b917e7706784d8bb445c9af86a3540"
CONFIG_SHA256 = "889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b"
META_FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def free_gb(path: Path) -> float:
    st = shutil.disk_usage(path)
    return st.free / (1024**3)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_file(rel: str, dst: Path) -> None:
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{rel}"
    tmp = dst.with_suffix(dst.suffix + ".part")
    cmd = ["curl", "-fSL", "--retry", "5", "--retry-delay", "3", "-o", str(tmp), url]
    subprocess.run(cmd, check=True)
    os.replace(tmp, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tt-lab", default="_out/tt-lab")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/weights/qwen38-flash-next"))
    ap.add_argument("--min-free-gb", type=float, default=25.0)
    ap.add_argument("--max-shards", type=int, default=0, help="0 = all 131 shards")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_shards"
    tmp_dir.mkdir(exist_ok=True)

    # Clean any stale partial downloads from an interrupted run.
    for stale in tmp_dir.glob("*"):
        stale.unlink()

    if free_gb(out_dir) < args.min_free_gb:
        sys.exit(f"ERROR: only {free_gb(out_dir):.1f} GB free (< {args.min_free_gb} GB)")

    for mf in META_FILES:
        dst = out_dir / mf
        if not dst.exists():
            print(f"[meta] downloading {mf}...", flush=True)
            download_file(mf, dst)

    cfg_sha = sha256_file(out_dir / "config.json")
    if cfg_sha != CONFIG_SHA256:
        sys.exit(f"ERROR: config.json SHA-256 mismatch: got {cfg_sha}, want {CONFIG_SHA256}")
    print(f"[meta] config.json SHA-256 verified ({cfg_sha[:16]}...)", flush=True)

    idx = json.loads((out_dir / "model.safetensors.index.json").read_text())
    shards = sorted(set(idx["weight_map"].values()))
    if args.max_shards > 0:
        shards = shards[: args.max_shards]

    done_file = out_dir / "done_shards.txt"
    done = set(done_file.read_text().splitlines()) if done_file.exists() else set()
    todo = [s for s in shards if s not in done]
    print(
        f"[stream] total={len(shards)} already_done={len(done)} remaining={len(todo)} free={free_gb(out_dir):.1f} GB",
        flush=True,
    )

    t_start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as dl_pool:
        next_fut = None
        if todo:
            if free_gb(out_dir) < args.min_free_gb:
                sys.exit(f"ERROR: disk free {free_gb(out_dir):.1f} GB < {args.min_free_gb} GB")
            next_fut = dl_pool.submit(download_file, todo[0], tmp_dir / todo[0])

        for i, shard in enumerate(todo):
            t0 = time.monotonic()
            assert next_fut is not None
            next_fut.result()
            shard_path = tmp_dir / shard
            dl_s = time.monotonic() - t0

            # Start prefetching next shard while C++ quantizes current shard (max 2 shards on disk).
            if i + 1 < len(todo):
                fg = free_gb(out_dir)
                if fg < args.min_free_gb:
                    shard_path.unlink(missing_ok=True)
                    sys.exit(f"ERROR: disk free {fg:.1f} GB < {args.min_free_gb} GB before prefetch")
                next_fut = dl_pool.submit(download_file, todo[i + 1], tmp_dir / todo[i + 1])
            else:
                next_fut = None

            t1 = time.monotonic()
            subprocess.run([*shlex.split(args.tt_lab), "convert-shard", str(shard_path), str(out_dir)], check=True)
            conv_s = time.monotonic() - t1

            # Delete raw shard IMMEDIATELY after quantization!
            shard_path.unlink()

            with open(done_file, "a") as df:
                df.write(shard + "\n")

            elapsed = time.monotonic() - t_start
            done_cnt = len(done) + i + 1
            print(
                f"[stream] {done_cnt}/{len(shards)} {shard} | dl={dl_s:.1f}s conv={conv_s:.1f}s | "
                f"free={free_gb(out_dir):.1f} GB | elapsed={elapsed/60:.1f}m",
                flush=True,
            )

    if len(done) + len(todo) == len(sorted(set(idx["weight_map"].values()))):
        print("[finalize] writing TTQ headers & directories...", flush=True)
        subprocess.run([*shlex.split(args.tt_lab), "finalize-ttq", str(out_dir)], check=True)
        print("[finalize] computing SHA-256 digests...", flush=True)
        sums_path = out_dir / "SHA256SUMS"
        with open(sums_path, "w") as sf:
            for fname in ["config.json", "tokenizer.json", "vision-bfp8.ttq", "ple-table.bin", "model-bfp4e-bfp8d-mtp.ttq"]:
                p = out_dir / fname
                if p.exists():
                    digest = sha256_file(p)
                    sf.write(f"{digest}  {fname}\n")
                    print(f"  {digest}  {fname} ({p.stat().st_size / 1e9:.2f} GB)", flush=True)
        print(f"[done] streaming conversion complete! free={free_gb(out_dir):.1f} GB", flush=True)


if __name__ == "__main__":
    main()
