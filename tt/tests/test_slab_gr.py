"""P1 RP2a-1: the slab gated-residual kernels (tt/slab/kernels/gr_*, tt/slab/gr.py) on the host. Device-free.

The real reader, compute and writer kernels of each mode compile on the host (tt/tests/gr_host/ stands in for tt-metal's dataflow and
compute APIs; the compute's stand-in does the API's float32 arithmetic and enforces the kernel's rules: the DEST cycle, 4 tiles, every
SFPU op after its own init, fp32 CBs only unpacked straight to DEST, no FPU copy onto a tile the SFPU touched, packs into reserved
slots) and run on their own threads through ring CBs of tt/slab/gr.py's sizes (tt/tests/slab_gr_harness.cpp: no hang, no CB overrun,
every CB drained, every output page written exactly once, nothing past a buffer). On small slabs (2 and 3 row tiles), split over 1, 3
and 5 cores:
- each mode's outputs against a float32 mirror of its arithmetic (norm and write bit for bit; mid and gate to the last BF16 bit, their
  exp differs from numpy's in the last float32 bit), the same bytes whatever the split (each output tile's terms on one core, in a
  fixed order: the chips 0..3, the branches 0..3);
- what must never reach an output does not: NaN in the statistics' columns 1..31, in 1 / rms's columns 1..31, in the partial's
  columns 324..383 (the 60 pad columns; tile 11 is never read) and in the injection's other columns;
- the four modes chained with the two projections in torch equal tt/slab/gr_stats.ours_read / ours_write (our arithmetic's model);
- a CB too small for a reserve is caught (negative controls).
Also: gr_cbs.hpp and gr.py agree; every mode's units cover the slab once, in contiguous runs, for the slab forms and core counts."""
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
from slab import gr as GR            # noqa: E402
from slab import gr_stats as G       # noqa: E402

TESTS = TT / "tests"
FLAGS = ["-std=c++17", "-O1", "-g", "-Wall", "-Werror", "-Wno-unused-variable", "-Wno-unused-function",
         "-fsanitize=address,undefined", "-fno-sanitize-recover=all", f"-I{TESTS / 'gr_host'}"]
B, HL, H, PW = 4, 640, 2560, 384


# ---- TILE layout and BF16, as the device holds them -------------------------------------------------------------------------------
def bf16_bits(x):
    """float32 -> BF16 bits, round to nearest even (the packer's, gr_host_compute.h host_f32_to_bf16)."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def bf16(x):
    return (bf16_bits(x).astype(np.uint32) << 16).view(np.float32)


def tilize(x, fp32: bool) -> bytes:
    """[..., R, W] -> TILE-layout bytes: tiles row-major over (..., R / 32, W / 32), each 4 faces of 16 x 16."""
    x = np.asarray(x, dtype=np.float32)
    R, W = x.shape[-2:]
    t = x.reshape(-1, R // 32, 2, 16, W // 32, 2, 16).transpose(0, 1, 4, 2, 5, 3, 6)
    t = np.ascontiguousarray(t)
    return t.tobytes() if fp32 else bf16_bits(t).tobytes()


def untilize(data: bytes, shape, fp32: bool):
    *lead, R, W = shape
    a = np.frombuffer(data, dtype=np.float32) if fp32 else (np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    t = a.reshape(-1, R // 32, W // 32, 2, 2, 16, 16).transpose(0, 1, 3, 5, 2, 4, 6)
    return np.ascontiguousarray(t).reshape(*lead, R, W)


# ---- the harness ------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("no g++ on this host")
    root = tmp_path_factory.mktemp("gr_harness")
    built: dict = {}

    def get(mode: str, rt: int, probe: int = 0, layout: int = 0, summed: int = 0) -> Path:
        key = (mode, rt, probe, layout, summed)
        if key not in built:
            out = root / f"{mode}-{rt}-{probe}-{layout}-{summed}"
            out.mkdir()
            defs = [f"-DGR_MODE={GR.MODES[mode]}", f"-DGR_RT={rt}", f"-DGR_INV_H={GR.f32_bits(1.0 / H)}u",
                    f"-DGR_EPS={GR.f32_bits(GR.EPS)}u", f"-DGR_PROBE={probe}", f"-DGR_LAYOUT={layout}",
                    f"-DGR_DEST_TILES={8 if GR.full_sync(mode, layout) else 4}", f"-DGR_SUMMED={summed}"]
            objs = []
            for i, (src, extra) in enumerate([("slab_gr_harness.cpp", []), ("slab_gr_reader.cpp", ["-DGR_NOC_INDEX=1"]),
                                              ("slab_gr_writer.cpp", ["-DGR_NOC_INDEX=0"]), ("slab_gr_compute.cpp", [])]):
                obj = out / f"u{i}.o"
                r = subprocess.run([gxx, *FLAGS, *defs, *extra, "-c", str(TESTS / src), "-o", str(obj)], capture_output=True, text=True)
                assert r.returncode == 0, r.stderr[-3000:]
                objs.append(str(obj))
            exe = out / "run"
            r = subprocess.run([gxx, *FLAGS, *objs, "-pthread", "-o", str(exe)], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-3000:]
            built[key] = exe
        return built[key]
    get.root = root
    return get


RUNS = [0]


def run(harness, mode: str, rt: int, inputs: list, outputs: list, cores: int, cbs: dict | None = None, probe: int = 0,
        layout: int = 0, summed: int = 0):
    """inputs: (array, fp32) in the kernels' order, or ("raw", bytes) (layout 1's compact 1 / rms); outputs: (shape, fp32), or ("raw",
    bytes, page bytes). Returns (arrays; a raw output as bytes, stdout) or raises with the error line."""
    exe = harness(mode, rt, probe, layout, summed)
    RUNS[0] += 1
    d = harness.root / f"run{RUNS[0]}"
    d.mkdir()
    cbs = cbs or GR.cb_pages(mode, layout)
    lines = [f"cbs {len(cbs)}"]
    for i, (page, pages, fp32) in sorted(cbs.items()):
        lines.append(f"{i} {page} {pages} {int(fp32)} {int(i in GR.UNPACK_TO_DEST[mode])}")
    lines.append(f"inputs {len(inputs)}")
    for k, (x, fp32) in enumerate(inputs):
        data = fp32 if isinstance(x, str) else tilize(x, fp32)
        (d / f"in{k}.bin").write_bytes(data)
        lines.append(str(len(data)))
    lines.append(f"outputs {len(outputs)}")
    for o in outputs:
        lines.append(f"{o[1]} {o[2]}" if isinstance(o[0], str) else f"{int(np.prod(o[0])) * (4 if o[1] else 2)} {4096 if o[1] else 2048}")
    runs = GR.split(GR.units_of(mode, rt, layout), cores)
    lines.append(f"cores {len(runs)}")
    lines += [" ".join(str(v) for v in [len(r), *r]) for r in runs]
    (d / "spec.txt").write_text("\n".join(lines) + "\n")
    p = subprocess.run([str(exe), str(d)], capture_output=True, text=True, timeout=300)
    if p.returncode != 0 or not p.stdout.strip().endswith("ok"):
        raise RuntimeError((p.stdout + p.stderr)[-2000:])
    outs = [(d / f"out{k}.bin").read_bytes() if isinstance(o[0], str) else untilize((d / f"out{k}.bin").read_bytes(), o[0], o[1])
            for k, o in enumerate(outputs)]
    return outs, p.stdout


def compact_inv(inv) -> bytes:
    """[1, 4, R, 32] 1 / rms tiles (column 0) -> layout 1's compact [1, 4, R / 32, 32] fp32 row-major bytes."""
    return np.ascontiguousarray(np.asarray(inv, np.float32)[0, :, :, 0]).tobytes()


def from_compact(data: bytes, R: int):
    """Layout 1's compact 1 / rms bytes -> [1, 4, R] fp32."""
    return np.frombuffer(data, dtype=np.float32).reshape(1, B, R)


def norm_outputs(R: int, layout: int) -> list:
    return [((1, 1, R, H), False), ((1, B, R, 32), True) if layout == 0 else ("raw", B * R * 4, GR.INV_PAGE)]


def gate_inputs(up, r, inv, gamma, layout: int) -> list:
    return [(up, False), (r, False), (inv, True) if layout == 0 else ("raw", compact_inv(inv)), (gamma, True)]


def inv_col0(out, R: int, layout: int):
    return out[..., 0] if layout == 0 else from_compact(out, R)


# ---- per-mode inputs and float32 mirrors ------------------------------------------------------------------------------------------
F32 = np.float32
INV_H, EPS = F32(1.0 / H), F32(GR.EPS)


def sigmoid(x):
    return F32(1) / (F32(1) + np.exp(-x))


def norm_case(rng, R):
    r = [bf16(rng.standard_normal((1, B, R, HL)).astype(F32) * 3) for _ in range(4)]          # the 4 chips' residuals; chip 0 is ours
    stats = rng.standard_normal((1, B, R, 128)).astype(F32) * 100                              # junk in the columns the kernel ignores
    for c in range(4):
        stats[..., 32 * c] = (r[c].astype(np.float64) ** 2).sum(-1).astype(F32)
    s = (rng.standard_normal((1, B, 1, HL)) * 0.1 + 0.25).astype(F32)
    gamma = np.repeat(s, 32, axis=2)
    return r[0], stats, gamma


def norm_mirror(r, stats, gamma):
    total = ((stats[..., 0] + stats[..., 32]) + stats[..., 64]) + stats[..., 96]               # [1, 4, R], chip order
    inv = F32(1) / np.sqrt(total * INV_H + EPS)
    n = (r * inv[..., None]) * gamma[:, :, :1, :]
    R = r.shape[2]
    return bf16(n).transpose(0, 2, 1, 3).reshape(1, 1, R, B * HL), inv, n


def mid_case(rng, R):
    parts = (rng.standard_normal((4, 1, R, PW)) * 2).astype(F32)
    parts[..., 324:] = 0.0
    return parts


def mid_mirror(parts):
    p = ((parts[0] + parts[1]) + parts[2]) + parts[3]                                            # [1, R, 384]
    low = np.zeros_like(p)
    low[..., :320] = bf16(p[..., :320] * sigmoid(p[..., :320]))
    inj = F32(2) * sigmoid(p[..., 320:352])
    return low[None], inj[None]


def gate_case(rng, R):
    up = bf16(rng.standard_normal((1, 1, R, B * HL)).astype(F32) * 2)
    r = bf16(rng.standard_normal((1, B, R, HL)).astype(F32) * 3)
    inv = (rng.standard_normal((1, B, R, 32)) * 50).astype(F32)                                 # junk, then the real column 0
    inv[..., 0] = (rng.random((1, B, R)) * 0.5 + 0.1).astype(F32)
    s = (rng.standard_normal((1, B, 1, HL)) * 0.1 + 0.25).astype(F32)
    return up, r, inv, np.repeat(s, 32, axis=2)


def gate_mirror(up, r, inv, gamma):
    upb = up[0, 0].reshape(-1, B, HL).transpose(1, 0, 2)                                         # [4, R, 640]
    n = (r[0] * inv[0, :, :, :1]) * gamma[0, :, :1, :]
    acc = sigmoid(upb[0]) * n[0]
    for b in range(1, B):
        acc = acc + sigmoid(upb[b]) * n[b]
    return bf16(acc)[None, None]


def write_case(rng, R):
    r = bf16(rng.standard_normal((1, B, R, HL)).astype(F32) * 3)
    y = bf16(rng.standard_normal((1, 1, R, HL)).astype(F32))
    inj = (rng.standard_normal((1, 1, R, 32)) * 9).astype(F32)                                  # junk, then the 4 coefficients
    inj[..., :4] = (rng.random((1, 1, R, 4)) * 2).astype(F32)
    return r, y, inj


def write_mirror(r, y, inj):
    coef = inj[0, 0, :, :4].T[:, :, None]                                                         # [4, R, 1]
    return bf16(r[0] + y[0, 0][None] * coef)[None]


def close_bf16(got, want, frac=0.999, rel=None):
    """BF16 outputs: equal but for a few last-bit flips (exp differs from numpy's in the last float32 bit); with `rel`, a flip may also
    have moved an input (a chain): then the whole is within rel (norm-wise) instead of each element within a BF16 step."""
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    assert np.isfinite(got).all()
    assert (got == want).mean() >= frac
    if rel is None:
        assert (np.abs(got - want) <= np.abs(want) * 2.0 ** -7 + 1e-30).all()
    else:
        assert np.linalg.norm((got - want).ravel()) <= rel * np.linalg.norm(want.ravel())


@pytest.mark.parametrize("layout", GR.LAYOUTS)
@pytest.mark.parametrize("rt", [2, 3])
def test_norm(harness, rt, layout):
    rng = np.random.default_rng(10 + rt)
    R = rt * 32
    r, stats, gamma = norm_case(rng, R)
    outs = {}
    for cores in (1, 3, 5):
        (n, inv), log = run(harness, "norm", rt, [(r, False), (stats, True), (gamma, True)], norm_outputs(R, layout), cores, layout=layout)
        outs[cores] = (n, inv_col0(inv, R, layout))
    want_n, want_inv, _ = norm_mirror(r, stats, gamma)
    n, inv = outs[1]
    assert np.array_equal(n, want_n) and np.array_equal(inv, want_inv)
    assert all(np.array_equal(a, outs[1][0]) and np.array_equal(b, outs[1][1]) for a, b in outs.values())


@pytest.mark.parametrize("layout", GR.LAYOUTS)
@pytest.mark.parametrize("rt", [2, 3])
def test_mid(harness, rt, layout):
    rng = np.random.default_rng(20 + rt)
    R = rt * 32
    parts = mid_case(rng, R)
    outs = {c: run(harness, "mid", rt, [(parts, True)], [((1, 1, R, PW), False), ((1, 1, R, 32), True)], c, layout=layout)[0]
            for c in (1, 3, 5)}
    low, inj = outs[1]
    want_low, want_inj = mid_mirror(parts)
    close_bf16(low, want_low)
    assert np.array_equal(low[..., 320:], np.zeros_like(low[..., 320:]))                         # the writer's zero tiles
    assert np.allclose(inj[..., :4], want_inj[..., :4], rtol=1e-6, atol=0)
    assert all(np.array_equal(a, low) and np.array_equal(b, inj) for a, b in outs.values())


@pytest.mark.parametrize("layout", GR.LAYOUTS)
@pytest.mark.parametrize("rt", [2, 3])
def test_gate(harness, rt, layout):
    rng = np.random.default_rng(30 + rt)
    R = rt * 32
    up, r, inv, gamma = gate_case(rng, R)
    outs = {c: run(harness, "gate", rt, gate_inputs(up, r, inv, gamma, layout), [((1, 1, R, HL), False)], c, layout=layout)[0][0]
            for c in (1, 3, 5)}
    close_bf16(outs[1], gate_mirror(up, r, inv, gamma))
    assert all(np.array_equal(a, outs[1]) for a in outs.values())


@pytest.mark.parametrize("layout", GR.LAYOUTS)
@pytest.mark.parametrize("rt", [2, 3])
def test_write(harness, rt, layout):
    rng = np.random.default_rng(40 + rt)
    R = rt * 32
    r, y, inj = write_case(rng, R)
    outs = {c: run(harness, "write", rt, [(r, False), (y, False), (inj, True)], [((1, B, R, HL), False)], c, layout=layout)[0][0]
            for c in (1, 3, 5)}
    assert np.array_equal(outs[1], write_mirror(r, y, inj))
    assert all(np.array_equal(a, outs[1]) for a in outs.values())


@pytest.mark.parametrize("pair", [(0, 1), (1, 2)])
@pytest.mark.parametrize("rt", [2, 3])
def test_the_layouts_give_the_same_bits(harness, rt, pair):
    """Each layout against the one before it on the same inputs (RP2a-2's layout 1 against RP2a-1's 0; RP2a-4's 2, the write by row
    tile and hidden group, against 1), every output bit for bit: n and 1 / rms (column 0 of layout 0's tiles, the compact pages), low
    and the whole injection tile, the block, the written residual. They run other units, batches and DEST tiles, the same float32
    operations in the same order for every element."""
    la, lb = pair
    rng = np.random.default_rng(90 + rt)
    R = rt * 32
    r, stats, gamma = norm_case(rng, R)
    (n0, inv0), _ = run(harness, "norm", rt, [(r, False), (stats, True), (gamma, True)], norm_outputs(R, la), 3, layout=la)
    (n1, inv1), _ = run(harness, "norm", rt, [(r, False), (stats, True), (gamma, True)], norm_outputs(R, lb), 5, layout=lb)
    assert np.array_equal(n0, n1) and np.array_equal(inv_col0(inv0, R, la), inv_col0(inv1, R, lb))
    parts = mid_case(rng, R)
    m0 = run(harness, "mid", rt, [(parts, True)], [((1, 1, R, PW), False), ((1, 1, R, 32), True)], 3, layout=la)[0]
    m1 = run(harness, "mid", rt, [(parts, True)], [((1, 1, R, PW), False), ((1, 1, R, 32), True)], 5, layout=lb)[0]
    assert all(a.tobytes() == b.tobytes() for a, b in zip(m0, m1))
    up, rg, inv, gamma = gate_case(rng, R)
    g0 = run(harness, "gate", rt, gate_inputs(up, rg, inv, gamma, la), [((1, 1, R, HL), False)], 3, layout=la)[0][0]
    g1 = run(harness, "gate", rt, gate_inputs(up, rg, inv, gamma, lb), [((1, 1, R, HL), False)], 5, layout=lb)[0][0]
    assert g0.tobytes() == g1.tobytes()
    rw, y, inj = write_case(rng, R)
    w0 = run(harness, "write", rt, [(rw, False), (y, False), (inj, True)], [((1, B, R, HL), False)], 3, layout=la)[0][0]
    w1 = run(harness, "write", rt, [(rw, False), (y, False), (inj, True)], [((1, B, R, HL), False)], 5, layout=lb)[0][0]
    assert w0.tobytes() == w1.tobytes()


@pytest.mark.parametrize("layout", [1, 2])
def test_the_switches(harness, layout):
    """RP2a-4c's switch that moves bits, on the host (its arithmetic is checked on the device against the oracle): mid on the
    partials' sum (PARTIALS "allreduce") gives the gather path's bytes when the sum is made in the same chip order."""
    rng = np.random.default_rng(95 + layout)
    rt, R = 3, 96
    parts = mid_case(rng, R)
    summed = (((parts[0] + parts[1]) + parts[2]) + parts[3])[None]                  # [1, 1, R, 384], chip order as sum4
    gathered = run(harness, "mid", rt, [(parts, True)], [((1, 1, R, PW), False), ((1, 1, R, 32), True)], 3, layout=layout)[0]
    direct = run(harness, "mid", rt, [(summed, True)], [((1, 1, R, PW), False), ((1, 1, R, 32), True)], 5, layout=layout, summed=1)[0]
    assert all(a.tobytes() == b.tobytes() for a, b in zip(gathered, direct))


def test_what_must_not_reach_an_output_does_not(harness):
    """NaN where the kernels must not look: the statistics' columns 1..31 (norm), 1 / rms's columns 1..31 (gate), the partial's 60
    pad columns 324..383 (mid: tile 11 never read; columns 324..351 only reach the injection tile's columns 4..31) and the injection
    tile's columns 4..31 (write). The outputs are those of the clean inputs."""
    rng = np.random.default_rng(50)
    rt, R = 2, 64
    r, stats, gamma = norm_case(rng, R)
    clean = run(harness, "norm", rt, [(r, False), (stats, True), (gamma, True)], [((1, 1, R, H), False), ((1, B, R, 32), True)], 3)[0]
    bad = stats.copy()
    for c in range(4):
        bad[..., 32 * c + 1:32 * (c + 1)] = np.nan
    dirty = run(harness, "norm", rt, [(r, False), (bad, True), (gamma, True)], [((1, 1, R, H), False), ((1, B, R, 32), True)], 3)[0]
    assert np.array_equal(clean[0], dirty[0]) and np.array_equal(clean[1][..., 0], dirty[1][..., 0])

    parts = mid_case(rng, R)
    clean = run(harness, "mid", rt, [(parts, True)], [((1, 1, R, PW), False), ((1, 1, R, 32), True)], 3)[0]
    bad = parts.copy()
    bad[..., 324:] = np.nan
    dirty = run(harness, "mid", rt, [(bad, True)], [((1, 1, R, PW), False), ((1, 1, R, 32), True)], 3)[0]
    assert np.array_equal(clean[0], dirty[0]) and np.array_equal(clean[1][..., :4], dirty[1][..., :4])
    assert np.isnan(dirty[1][..., 4:]).all() and np.isfinite(dirty[0]).all()                  # only the injection's unused columns

    up, rg, inv, gamma = gate_case(rng, R)
    clean = run(harness, "gate", rt, [(up, False), (rg, False), (inv, True), (gamma, True)], [((1, 1, R, HL), False)], 3)[0][0]
    bad = inv.copy()
    bad[..., 1:] = np.nan
    dirty = run(harness, "gate", rt, [(up, False), (rg, False), (bad, True), (gamma, True)], [((1, 1, R, HL), False)], 3)[0][0]
    assert np.array_equal(clean, dirty)

    rw, y, inj = write_case(rng, R)
    clean = run(harness, "write", rt, [(rw, False), (y, False), (inj, True)], [((1, B, R, HL), False)], 3)[0][0]
    bad = inj.copy()
    bad[..., 4:] = np.nan
    dirty = run(harness, "write", rt, [(rw, False), (y, False), (bad, True)], [((1, B, R, HL), False)], 3)[0][0]
    assert np.array_equal(clean, dirty)


def test_the_chain_is_our_model(harness):
    """norm -> the down projection (torch, fp32 out) -> mid -> the up projection (torch, BF16 out) -> gate, then write, per chip on
    one 64-row slab of 4 chips, against tt/slab/gr_stats.ours_read / ours_write on the same inputs and weights."""
    rng = np.random.default_rng(60)
    g = torch.Generator().manual_seed(61)
    rt, R = 2, 64
    norm_w = torch.randn(B * H, generator=g, dtype=torch.float64) * 0.1
    down = torch.randn(320, B * H, generator=g, dtype=torch.float64) * 0.02
    upw = torch.randn(B * H, 320, generator=g, dtype=torch.float64) * 0.02
    inject = torch.randn(B, B * H, generator=g, dtype=torch.float64) * 0.02
    w = G.prepare(norm_w, down, upw, inject)
    for c in w:                                                       # the device's dtypes: norm_scale fp32, the projections BF16
        c["s"] = c["s"].float().double()
        c["down_inject"] = c["down_inject"].to(torch.bfloat16).double()
        c["up"] = c["up"].to(torch.bfloat16).double()
    r = [bf16(rng.standard_normal((1, B, R, HL)).astype(F32) * 3) for _ in range(4)]
    stats = np.zeros((1, B, R, 128), F32)
    for c in range(4):
        stats[..., 32 * c] = (r[c].astype(np.float64) ** 2).sum(-1).astype(F32)
    parts, ns, invs = [], [], []
    for c in range(4):
        gamma = np.repeat(w[c]["s"].numpy().astype(F32).reshape(1, B, 1, HL), 32, axis=2)
        (n, inv), _ = run(harness, "norm", rt, [(r[c], False), (stats, True), (gamma, True)],
                          [((1, 1, R, H), False), ((1, B, R, 32), True)], 3)
        ns.append(n)
        invs.append(inv)
        parts.append((torch.from_numpy(n[0, 0]).double() @ w[c]["down_inject"]).float().numpy()[None])
    (low, inj), _ = run(harness, "mid", rt, [(np.stack(parts), True)], [((1, 1, R, PW), False), ((1, 1, R, 32), True)], 3)
    model = G.ours_read([torch.from_numpy(x[0]).double() for x in r], w)
    assert G.stats(torch.from_numpy(inj[0, 0, :, :4]).double(), model["inj"])["rel"] < 1e-5          # float32 exp: libm vs torch
    y = [bf16(rng.standard_normal((1, 1, R, HL)).astype(F32)) for _ in range(4)]
    want_out = G.ours_write([torch.from_numpy(x[0]).double() for x in r], [torch.from_numpy(v[0, 0]).double() for v in y], model["inj"])
    for c in range(4):
        # (n: the same float32 operations; a rare BF16 flip from the float64 sums of squares' order, numpy's against torch's)
        close_bf16(ns[c][0, 0].reshape(R, B, HL).transpose(1, 0, 2), model["n"][c].numpy().astype(F32), frac=0.9999)
        up = bf16((torch.from_numpy(low[0, 0]).double() @ w[c]["up"]).float().numpy())[None, None]
        gamma = np.repeat(w[c]["s"].numpy().astype(F32).reshape(1, B, 1, HL), 32, axis=2)
        (blk,), _ = run(harness, "gate", rt, [(up, False), (r[c], False), (invs[c], True), (gamma, True)], [((1, 1, R, HL), False)], 3)
        close_bf16(blk[0, 0], model["block"][c].numpy().astype(F32), frac=0.99, rel=1e-3)
        (out,), _ = run(harness, "write", rt, [(r[c], False), (y[c], False), (inj, True)], [((1, B, R, HL), False)], 3)
        close_bf16(out[0], want_out[c].numpy().astype(F32), frac=0.999, rel=1e-4)


@pytest.mark.parametrize("layout", GR.LAYOUTS)
@pytest.mark.parametrize("probe", [p for p in GR.PROBES if p])
def test_the_timing_probes_keep_the_cb_traffic(harness, probe, layout):
    """The timing-only variants (slab_check gr --gr-programs; probe bits 1 no reads, 2 no arithmetic, 4 no writes) walk the same CB
    traffic as the serving kernels: no hang, no overrun, every CB drained, nothing past a buffer (their outputs are not checked; with
    bit 4 nothing is written)."""
    rng = np.random.default_rng(80 + probe)
    rt, R = 2, 64
    up, r, inv, gamma = gate_case(rng, R)
    rw, y, inj = write_case(rng, R)
    nc = norm_case(rng, R)
    cases = {"norm": ([(nc[0], False), (nc[1], True), (nc[2], True)], norm_outputs(R, layout)),
             "mid": ([(mid_case(rng, R), True)], [((1, 1, R, PW), False), ((1, 1, R, 32), True)]),
             "gate": (gate_inputs(up, r, inv, gamma, layout), [((1, 1, R, HL), False)]),
             "write": ([(rw, False), (y, False), (inj, True)], [((1, B, R, HL), False)])}
    for mode, (ins, outs) in cases.items():
        _, log = run(harness, mode, rt, ins, outs, 3, probe=probe, layout=layout)
        assert log.strip().endswith("ok")


def test_a_cb_too_small_is_caught(harness):
    rng = np.random.default_rng(70)
    up, r, inv, gamma = gate_case(rng, 64)
    cbs = dict(GR.cb_pages("gate", 0))
    page, pages, fp32 = cbs[GR.CB["c"]]
    cbs[GR.CB["c"]] = (page, 10, fp32)
    with pytest.raises(RuntimeError, match="(reserve|wait) larger than the cb"):
        run(harness, "gate", 2, [(up, False), (r, False), (inv, True), (gamma, True)], [((1, 1, 64, HL), False)], 1, cbs)
    cbs = dict(GR.cb_pages("mid", 0))
    page, pages, fp32 = cbs[GR.CB["a"]]
    cbs[GR.CB["a"]] = (page, 6, fp32)
    with pytest.raises(RuntimeError, match="straddles"):
        run(harness, "mid", 2, [(mid_case(rng, 64), True)], [((1, 1, 64, PW), False), ((1, 1, 64, 32), True)], 1, cbs)


# ---- host-only checks -------------------------------------------------------------------------------------------------------------
def test_the_header_and_gr_py_agree():
    src = (TT / "slab" / "kernels" / "gr_cbs.hpp").read_text()
    consts = {m.group(1): int(m.group(2)) for m in re.finditer(r"constexpr uint32_t (\w+) = (\d+);", src)}
    assert {k[3:]: v for k, v in consts.items() if k.startswith("cb_")} == GR.CB
    assert {"norm": consts["kNorm"], "mid": consts["kMid"], "gate": consts["kGate"], "write": consts["kWrite"]} == GR.MODES
    assert (consts["kGroups"], consts["kGroupT"]) == (GR.GROUPS, GR.GROUP_T) and GR.GROUPS * GR.GROUP_T == HL // 32
    assert consts["kB"] == B and consts["kHL"] * 32 == HL and consts["kPw"] * 32 == PW and consts["kRankT"] * 32 == 320
    assert consts["kInjT"] * 32 == 320 and "kBf16Tile = 2048, kFp32Tile = 4096" in src
    assert consts["kMidT"] == GR.MID_T and consts["kBatch"] == GR.WRITE_BATCH and consts["kInvPage"] == GR.INV_PAGE
    for mode in GR.MODES:
        for layout in GR.LAYOUTS:
            pages = GR.cb_pages(mode, layout)
            assert set(GR.UNPACK_TO_DEST[mode]) <= {i for i, (_, _, fp32) in pages.items() if fp32}
            stage = ({GR.CB["stage"]} if (mode in ("norm", "gate") and layout >= 1) or (mode == "write" and layout == 2)
                     else set())                                                        # the dataflow scratch page
            assert all(page == (4096 if fp32 else 2048) for i, (page, _, fp32) in pages.items() if i not in stage)
            assert all(pages[i][1] == 1 and pages[i][0] % GR.INV_PAGE == 0 for i in stage)
            assert sum(page * n for page, n, _ in pages.values()) <= 200 * 1024             # L1 beside the resident (KCB 40)
    assert [GR.full_sync(m, lay) for m in GR.MODES for lay in GR.LAYOUTS] == [m == "gate" and lay >= 1 for m in GR.MODES
                                                                              for lay in GR.LAYOUTS]
    assert GR.LAYOUT in GR.LAYOUTS and GR.REFERENCE_LAYOUT in GR.LAYOUTS and GR.REFERENCE_LAYOUT != GR.LAYOUT


@pytest.mark.parametrize("layout", GR.LAYOUTS)
@pytest.mark.parametrize("rows", [512, 1024, 2048])
def test_units_cover_the_slab_once(rows, layout):
    rt = rows // 32
    want = {"norm": B * rt, "mid": rt if layout == 0 else rt * GR.MID_T, "gate": (GR.GROUPS if layout == 0 else HL // 32) * rt,
            "write": B * rt}
    for mode, count in want.items():
        units = GR.units_of(mode, rt, layout)
        assert sorted(units) == list(range(count))
        for cores in (1, 7, 110, 130, 1000):
            runs = GR.split(units, cores)
            assert [u for run in runs for u in run] == units and len(runs) == min(cores, count) and all(runs)
            assert max(map(len, runs)) - min(map(len, runs)) <= 1


def test_the_direct_projection_configs(monkeypatch):
    """RP2a-3: the demo's prefill config for each projection with C1's K block (down 16, up 12 tiles): the same grid, per-core blocks
    and subblock, built once a (rows, K, N); a K block that does not divide K is refused."""
    import types as _types
    t = _types.SimpleNamespace(MatmulMultiCoreReuseMultiCastProgramConfig=lambda **k: _types.SimpleNamespace(**k))
    seen = []

    def base(m, k, n):
        seen.append((m, k, n))
        return _types.SimpleNamespace(compute_with_storage_grid_size=_types.SimpleNamespace(x=6, y=10), in0_block_w=8, out_subblock_h=1,
                                      out_subblock_w=2, per_core_M=7, per_core_N=2)
    module = _types.SimpleNamespace(prefill_dense=_types.SimpleNamespace(program_config=base))
    monkeypatch.setattr(GR, "_CONFIGS", {})
    c = GR.direct_config(t, module, 2048, B * HL, PW, "down")
    assert (c.compute_with_storage_grid_size, c.in0_block_w, c.out_subblock_h, c.out_subblock_w, c.per_core_M, c.per_core_N) == \
        ((6, 10), 16, 1, 2, 7, 2) and not c.transpose_mcast and not c.fuse_batch
    assert GR.direct_config(t, module, 2048, B * HL, PW, "down") is c and seen == [(2048, B * HL, PW)]
    assert GR.direct_config(t, module, 2048, PW, B * HL, "up").in0_block_w == 12
    assert (B * HL // 32) % GR.IN0_BLOCK_W["down"] == 0 and (PW // 32) % GR.IN0_BLOCK_W["up"] == 0
    monkeypatch.setitem(GR.IN0_BLOCK_W, "up", 7)
    with pytest.raises(ValueError, match="does not divide"):
        GR.direct_config(t, module, 1024, PW, B * HL, "up")


def test_f32_bits():
    assert GR.f32_bits(1.0) == 0x3F800000 and struct.unpack("<f", struct.pack("<I", GR.f32_bits(1.0 / H)))[0] == np.float32(1.0 / H)


# ---- tt/slab/gr.py read_rows / write_rows on a stand-in ttnn (no device) ----------------------------------------------------------
class FakeT:
    """A mesh tensor: per chip a float32 numpy array (BF16 values for a BF16 tensor)."""
    def __init__(self, chips, dtype, alive):
        self.chips, self.dtype, self.freed, self.topo = [np.asarray(c, np.float32) for c in chips], dtype, False, None
        self.shape = list(self.chips[0].shape)
        self.alive = alive
        alive.add(id(self))

    def c(self):
        assert not self.freed, "use after free"
        return self.chips

    def buffer_address(self):
        return id(self)

    def tensor_topology(self):
        return "topology"

    def update_tensor_topology(self, t):
        self.topo = t


class Rec:
    """Any ttnn descriptor: keeps its arguments."""
    def __init__(self, *a, **k):
        self.a, self.k, self.items = a, k, {}
        self.__dict__.update(k)

    def __getitem__(self, key):
        return self.items.setdefault(key, {}) if not isinstance(key, Rec) else self.items[key]

    def __setitem__(self, key, value):
        self.items[key] = value


def fake_ttnn(alive, programs):
    import types as _types
    t = _types.ModuleType("ttnn")
    t.DRAM_MEMORY_CONFIG, t.TILE_LAYOUT, t.ROW_MAJOR_LAYOUT, t.float32, t.bfloat16 = "DRAM", "TILE", "RM", "f32", "bf16"
    for name in ("CBFormatDescriptor", "CBDescriptor", "KernelDescriptor", "ProgramDescriptor", "MeshProgramDescriptor",
                 "DataMovementConfigDescriptor", "CoreRange", "CoreCoord", "CoreRangeSet", "MeshCoordinateRange", "MeshCoordinate",
                 "RuntimeArgs", "Shape", "MatmulMultiCoreReuseMultiCastProgramConfig"):
        setattr(t, name, type(name, (Rec,), {}))                  # one class each (a member set on one stays on it)

    class ComputeConfigDescriptor(Rec):                            # its unpack_to_dest_mode: a vector type of its own (a list here)
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.unpack_to_dest_mode = []
    t.ComputeConfigDescriptor = ComputeConfigDescriptor
    t.KernelDescriptor.SourceType = _types.SimpleNamespace(FILE_PATH="file")
    t.DataMovementProcessor = _types.SimpleNamespace(RISCV_0=0, RISCV_1=1)
    t.NOC = _types.SimpleNamespace(RISCV_0_default=0, RISCV_1_default=1)
    t.MathFidelity = _types.SimpleNamespace(HiFi4="HiFi4")
    t.UnpackToDestMode = _types.SimpleNamespace(Default=0, UnpackToDestFp32=1)

    def alloc(shape, dtype, layout, mesh, mem):
        assert layout in ("TILE", "RM") and mem == "DRAM"
        assert layout == "TILE" or dtype == "f32"                  # (layout 1's compact 1 / rms: the only row-major tensor)
        return FakeT([np.full(list(shape.a[0]), np.nan, np.float32) for _ in range(4)], dtype, alive)
    t.allocate_tensor_on_device = alloc

    def deallocate(x):
        assert not x.freed
        x.freed = True
        alive.discard(id(x))
    t.deallocate = deallocate

    def pre(x, dtype=None, memory_config=None, compute_kernel_config=None):
        assert dtype == "f32"
        out = []
        for c in x.c():
            s = np.zeros(c.shape[:-1] + (32,), np.float32)
            s[..., 0] = (c.astype(np.float64) ** 2).sum(-1).astype(np.float32)
            out.append(s)
        return FakeT(out, "f32", alive)
    t.rms_norm_pre_all_gather = pre
    t.all_gather = lambda x, dim, cluster_axis=None, memory_config=None: FakeT([np.concatenate(x.c(), axis=dim)] * 4, x.dtype, alive)

    def all_reduce(x, cluster_axis=None, memory_config=None):          # the 4 chips' sum, in chip order, on every chip
        c = x.c()
        programs.append(("all_reduce",))
        return FakeT([((c[0] + c[1]) + c[2]) + c[3]] * 4, x.dtype, alive)
    t.all_reduce = all_reduce

    def generic_op(tensors, pd):
        prog = next(iter(pd.items.values()))
        compute = prog.kernels[2]
        named = dict(compute.named_compile_time_args)
        mode = {v: k for k, v in GR.MODES.items()}[named["mode"]]
        layout = named["layout"]
        n_in = len(prog.kernels[0].common_runtime_args)
        ins, outs = tensors[:n_in], tensors[n_in:]
        assert [x.buffer_address() for x in ins] == list(prog.kernels[0].common_runtime_args)
        assert [x.buffer_address() for x in outs] == list(prog.kernels[1].common_runtime_args)
        programs.append((mode, named["RT"]))
        modes = compute.config.unpack_to_dest_mode                 # one entry per CB, fp32 straight to DEST where the mode says
        assert len(modes) == GR.NUM_CBS and {i for i, m in enumerate(modes) if m == 1} == set(GR.UNPACK_TO_DEST[mode])
        for chip in range(4):
            a = [x.c()[chip] for x in ins]
            if mode == "norm":
                n, inv, _ = norm_mirror(*a)
                res = [n, np.repeat(inv[..., None], 32, axis=-1) if layout == 0 else inv.reshape(1, B, -1, 32)]
            elif mode == "mid":
                res = list(mid_mirror(a[0] if not named.get("summed") else np.concatenate([a[0], np.zeros_like(a[0])[[0] * 3]])))
            elif mode == "gate":
                inv = a[2] if layout == 0 else np.repeat(a[2].reshape(1, B, -1, 1), 32, axis=-1)
                res = [gate_mirror(a[0], a[1], inv, a[3])]
            else:
                res = [write_mirror(*a)]
            for o, v in zip(outs, res):
                assert list(v.shape) == o.shape, (mode, v.shape, o.shape)
                o.chips[chip] = v.astype(np.float32)
        return outs[0]
    t.generic_op = generic_op

    def linear(x, w, memory_config=None, program_config=None, compute_kernel_config=None, dtype=None):     # the direct projections
        assert memory_config == "DRAM" and isinstance(program_config, t.MatmulMultiCoreReuseMultiCastProgramConfig)
        programs.append(("linear", program_config.in0_block_w, id(w)))
        out = [(torch.from_numpy(a[0, 0]).double() @ torch.from_numpy(b[0, 0]).double()).float().numpy()[None, None]
               for a, b in zip(x.c(), w.c())]
        return FakeT(out if dtype == "f32" else [bf16(o) for o in out], dtype or "bf16", alive)
    t.linear = linear
    return t


def stand_in_gr(monkeypatch):
    """The stand-in ttnn (fake_ttnn), the demo modules gr.read_rows imports, a layer's module with random weights on 4 chips, and a
    128-row residual: (t, module, mesh, residual, w, r_np, programs, alive, keep, rng)."""
    import types as _types
    rows, R = 128, 128
    alive: set = set()
    programs: list = []
    t = fake_ttnn(alive, programs)
    monkeypatch.setitem(sys.modules, "ttnn", t)
    pkg = "models.demos.blackhole.qwen38_flash_next.ttnn"
    dm = _types.ModuleType(pkg + ".decode_matmul")

    def prefill_linear(x, w, cfg, compute_kernel_config=None, dtype=None):
        programs.append(("prefill_linear", cfg.k, id(w)))
        out = [(torch.from_numpy(a[0, 0]).double() @ torch.from_numpy(b[0, 0]).double()).float().numpy()[None, None]
               for a, b in zip(x.c(), w.c())]
        return FakeT(out if dtype == "f32" else [bf16(o) for o in out], dtype or "bf16", alive)
    dm.prefill_linear = prefill_linear
    grm = _types.ModuleType(pkg + ".gr")

    class State:
        def __init__(self, residual, injection):
            self.residual, self.injection = residual, injection
    grm.Qwen38TTNNGatedResidualState = State
    for name, mod in ((pkg + ".decode_matmul", dm), (pkg + ".gr", grm)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(GR, "_PROGRAMS", {})
    monkeypatch.setattr(GR, "_CONFIGS", {})

    g = torch.Generator().manual_seed(81)
    w = G.prepare(torch.randn(B * H, generator=g, dtype=torch.float64) * 0.1,
                  torch.randn(320, B * H, generator=g, dtype=torch.float64) * 0.02,
                  torch.randn(B * H, 320, generator=g, dtype=torch.float64) * 0.02,
                  torch.randn(B, B * H, generator=g, dtype=torch.float64) * 0.02)
    for c in w:
        c["s"] = c["s"].float().double()
        c["down_inject"] = c["down_inject"].to(torch.bfloat16).double()
        c["up"] = c["up"].to(torch.bfloat16).double()
    keep: set = set()                                                # the weights and the inputs: not the read's own
    weights = _types.SimpleNamespace(
        norm_scale_rows=FakeT([np.repeat(c["s"].numpy().astype(F32).reshape(1, B, 1, HL), 32, axis=2) for c in w], "f32", keep),
        down_inject=FakeT([c["down_inject"].numpy().astype(F32)[None, None] for c in w], "bf16", keep),
        up=FakeT([c["up"].numpy().astype(F32)[None, None] for c in w], "bf16", keep))
    mesh = _types.SimpleNamespace(get_num_devices=lambda: 4, compute_with_storage_grid_size=lambda: _types.SimpleNamespace(x=11, y=10))
    def prefill_config(m, k, n):                                     # the demo's wide prefill config's fields (prefill_dense.py:170-180)
        return _types.SimpleNamespace(compute_with_storage_grid_size=_types.SimpleNamespace(x=6, y=10), in0_block_w=8, out_subblock_h=1,
                                      out_subblock_w=2, per_core_M=7, per_core_N=2, k=k)
    module = _types.SimpleNamespace(mesh_device=mesh, weights=weights, compute_config="cc",
                                    prefill_dense=_types.SimpleNamespace(program_config=prefill_config))
    rng = np.random.default_rng(82)
    r_np = [bf16(rng.standard_normal((1, B, R, HL)).astype(F32) * 3) for _ in range(4)]
    residual = FakeT(r_np, "bf16", keep)
    return t, module, mesh, residual, w, r_np, programs, alive, keep, rng


def test_slab_checks_gr_timing_runs_on_the_stand_in(monkeypatch):
    """slab_check's GR timing paths on the stand-in (time_trace replaced by one call): time_gr's four sides (ours, the copying
    projections, RP2a-1, the demo's), time_gr_programs' steps (both projections, both layouts' kernels, the probes, half and quarter
    grids) and run_ours_gr / warm_ours_gr in every layout and projection; nothing is left allocated."""
    import contextlib
    import types as _types
    import slab_check as S
    t, module, mesh, residual, w, r_np, programs, alive, keep, rng = stand_in_gr(monkeypatch)
    t.synchronize_device = lambda mesh: None
    t.clone = lambda x, memory_config=None: FakeT([c.copy() for c in x.c()], x.dtype, alive)
    t.get_device_tensors = lambda x: x.c()
    t.to_torch = lambda d: torch.from_numpy(np.asarray(d))
    y = FakeT([bf16(rng.standard_normal((1, 1, 128, HL)).astype(F32)) for _ in range(4)], "bf16", keep)
    entry = {"module": module, "res_in": residual, "blk_in": y}
    calls = []

    def one_call(ttnn, mesh, call, reps, keep_list, log=print, what="", guard=None):
        keep_list.append(call())
        calls.append(what)
        return 0.01
    monkeypatch.setattr(S, "time_trace", one_call)
    guard = _types.SimpleNamespace(allowed=contextlib.nullcontext)
    demo = {"read_rows": lambda m, r: GR.read_rows(m, r, layout=0, projections="copy"),
            "write_rows": lambda m, b, st: GR.write_rows(m, b, st, layout=0)}
    ms = S.time_gr(t, mesh, entry, 2, lambda m: None, guard, demo, "stand-in")
    assert set(ms) == {f"{side}_{op}" for side in ("ours", "copy", "old", "demo") for op in ("read", "write")}
    assert S.speed_gr({**ms, "ours_read": 0.011})["faster"] is False             # (all 0.01 but a slower read: not faster)
    assert S.speed_gr({**ms, "ours_read": 0.009})["faster"] is True
    out = S.time_gr_programs(t, mesh, entry, 2, lambda m: None, guard, "stand-in")
    assert out["layout"] == GR.LAYOUT and out["projections"] == GR.PROJECTION
    assert {"mm_down", "mm_up", "mm_down_copy", "mm_up_copy", "norm", "mid", "gate", "write", "norm_ref", "mid_ref", "gate_ref", "write_ref",
            "stats", "ag_stats", "ag_partial", "read_sum"} == set(out["ms"])
    assert set(out["probes"]) == {p for p in GR.PROBES if p} and len(out["cores"]) == 2
    for layout in GR.LAYOUTS:
        for projections in GR.PROJECTIONS:
            o = S.run_ours_gr(t, entry, layout=layout, projections=projections)
            assert {k: len(v) for k, v in o.items()} == {"blk_out": 4, "inj": 4, "res_out": 4}
    assert S.warm_ours_gr(t, entry, ("k", "attn")) == ("k", "attn")
    assert alive == set(), len(alive)                                        # every copy, intermediate and output freed


def test_read_and_write_rows_on_a_stand_in(monkeypatch):
    """gr.read_rows / write_rows with every ttnn call stood in for (the kernels by the float32 mirrors above, the projections and
    the collectives in numpy): the wiring is our model (gr_stats.ours_read / ours_write), the read leaves only the block and the
    injection [1, 1, rows, 32] fp32 alive (the state keeps the residual it was given), the write only its output, and each slab form
    builds its programs once."""
    rows, R = 128, 128
    t, module, mesh, residual, w, r_np, programs, alive, keep, rng = stand_in_gr(monkeypatch)
    weights = module.weights
    block, state = GR.read_rows(module, residual)
    assert state.residual is residual and block.shape == [1, 1, R, HL] and block.topo == "topology"
    assert state.injection.shape == [1, 1, R, 32] and state.injection.dtype == "f32"
    assert alive == {id(block), id(state.injection)}
    model = G.ours_read([torch.from_numpy(x[0]).double() for x in r_np], w)
    for c in range(4):
        close_bf16(block.c()[c][0, 0], model["block"][c].numpy().astype(F32), frac=0.99, rel=1e-3)
    assert G.stats(torch.from_numpy(state.injection.c()[0][0, 0, :, :4]).double(), model["inj"])["rel"] < 1e-5
    y = FakeT([bf16(rng.standard_normal((1, 1, R, HL)).astype(F32)) for _ in range(4)], "bf16", keep)
    out = GR.write_rows(module, y, state)
    assert out.shape == [1, B, R, HL] and out.topo == "topology" and alive == {id(block), id(state.injection), id(out)}
    want = G.ours_write([torch.from_numpy(x[0]).double() for x in r_np], [torch.from_numpy(v[0, 0]).double() for v in y.c()],
                        torch.from_numpy(state.injection.c()[0][0, 0, :, :4]).double())
    for c in range(4):
        close_bf16(out.c()[c][0], want[c].numpy().astype(F32), frac=0.999, rel=1e-4)
    assert programs == [("norm", 4), ("linear", 16, id(weights.down_inject)), ("mid", 4), ("linear", 12, id(weights.up)), ("gate", 4),
                        ("write", 4)]                                   # the direct projections on the module's own weights
    assert GR.programs(mesh, rows) is GR.programs(mesh, rows) and len(GR._PROGRAMS) == 1
    del programs[:]
    block0, state0 = GR.read_rows(module, residual, layout=0, projections="copy")  # RP2a-1 as it served: the same results
    out0 = GR.write_rows(module, y, state0, layout=0)
    assert [p for p in programs if p[0] in ("linear", "prefill_linear")] == [("prefill_linear", 2560, id(weights.down_inject)),
                                                                             ("prefill_linear", 384, id(weights.up))]
    with pytest.raises(ValueError, match="projections"):
        GR.read_rows(module, residual, projections="other")
    # the switch that moves bits (off by default): the same wiring, the partials summed by all_reduce
    assert GR.defaults() == {"partials": "gather"} and GR.PARTIALS == "gather" and set(GR.SWITCHES) == {"PARTIALS"}
    del programs[:]
    block2, state2 = GR.read_rows(module, residual, partials="allreduce")
    out2 = GR.write_rows(module, y, state2)
    assert ("all_reduce",) in programs and not any(p == ("all_gather",) for p in programs)
    assert all(np.array_equal(a, b) for x, z in ((block, block2), (state.injection, state2.injection), (out, out2))
               for a, b in zip(x.c(), z.c()))                                # (the stand-in's all_reduce sums in chip order)
    with pytest.raises(ValueError, match="partials"):
        GR.read_rows(module, residual, partials="other")
    with pytest.raises(ValueError, match="summed partial"):
        GR.programs(mesh, rows, 0).mid(residual, summed=True)
    assert all(np.array_equal(a, b) for x, z in ((block, block0), (state.injection, state0.injection), (out, out0))
               for a, b in zip(x.c(), z.c()))
    assert len(GR._PROGRAMS) == 2 and {k[2] for k in GR._PROGRAMS} == {0, GR.LAYOUT}
