#!/usr/bin/env python3
"""Calibrate --route-tail-share for a target mean KLD against the unmodified model.

Runs the engine once with --route-tail-share off through its teacher-forced `score=N`
path, then binary-searches a conservative threshold that stays at or below `--target-kld`
on the exact model, quant, and tier placement passed after `--`.

Usage:
  python3 tools/calibrate_route_share.py --model PACK.basalt --target-kld 0.01 \
      [--mode paired|uniform|disk-only] [--disk-ratio 2.0] [--steps 6] \
      [--tokens-file data/bench/deepseek41/prefill.ids] [-- --max-context 16384 ...]
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIN = ROOT / "bin" / "basalt"
DEFAULT_CONV = ROOT / "data" / "bench" / "conv.ids"
DROP_RE = re.compile(r"route-tail-share\s+[^\s:]+:\s+\d+\s+of\s+(\d+)\s+routed entries no GPU held dropped\s+\(([0-9.]+)%\)")


@dataclasses.dataclass
class Point:
    share: float
    flag_arg: str
    rows: int
    kld: float
    top1_pct: float
    dnll: float
    ppl: float
    ppl_ratio: float
    missed: int | None = None
    drop_pct: float | None = None


def read_ids(path: Path) -> list[int]:
    text = path.read_text(encoding="utf-8").strip()
    sep = "," if "," in text else None
    parts = text.replace("\n", ",").split(",") if sep else text.split()
    return [int(t) for t in parts if t.strip()]


def format_share_arg(val: float, mode: str, disk_ratio: float = 2.0) -> str:
    """Format a scalar search value in (0, 1) into a valid --route-tail-share argument."""
    s = max(0.001, min(0.95, round(val, 3)))
    if mode == "uniform":
        return f"{s:g}"
    if mode == "disk-only":
        return f"0,{s:g}"
    f = max(0.001, min(0.95, round(s * disk_ratio, 3)))
    return f"{s:g}" if s == f else f"{s:g},{f:g}"


def parse_drop_pct(stderr_text: str) -> tuple[int | None, float | None]:
    """Extract (missed_entries, dropped_pct) from the engine's TIER final route-tail-share line."""
    missed: int | None = None
    pct: float | None = None
    for m in DROP_RE.finditer(stderr_text):
        missed = int(m.group(1))
        pct = float(m.group(2))
    return missed, pct


def parse_score_tsv(path: Path) -> dict[int, tuple[float, int, dict[int, float]]]:
    """Parse --ppl-out lines written by `GEN 1 score=N score_top=K`."""
    rows: dict[int, tuple[float, int, dict[int, float]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 5:
            continue
        pos = int(parts[0])
        lp = float(parts[2])
        nll = -lp if lp <= 0.0 else lp
        topk: dict[int, float] = {}
        for item in parts[4:]:
            if ":" in item:
                tid, v = item.split(":", 1)
                topk[int(tid)] = float(v)
        top1 = max(topk.items(), key=lambda kv: kv[1])[0] if topk else -1
        rows[pos] = (nll, top1, topk)
    return rows


def compare_score_rows(
    ref: dict[int, tuple[float, int, dict[int, float]]],
    cand: dict[int, tuple[float, int, dict[int, float]]],
) -> tuple[int, float, float, float, float, float]:
    """Return (n, mean_kld, top1_pct, mean_abs_dnll, cand_ppl, ppl_ratio) vs exact reference."""
    n = 0
    same = 0
    kld_sum = 0.0
    dnll_sum = 0.0
    ref_nll = 0.0
    cand_nll = 0.0
    for pos, (rnll, rtop1, rtopk) in ref.items():
        if pos not in cand:
            continue
        cnll, ctop1, ctopk = cand[pos]
        n += 1
        ref_nll += rnll
        cand_nll += cnll
        dnll_sum += abs(cnll - rnll)
        same += int(rtop1 == ctop1)
        cmin = min(ctopk.values()) if ctopk else -30.0
        kl = 0.0
        psum = 0.0
        for tid, rlp in rtopk.items():
            p = math.exp(rlp)
            kl += p * (rlp - ctopk.get(tid, cmin))
            psum += p
        if psum > 0.0:
            kld_sum += max(0.0, kl / psum)
    if n == 0:
        raise RuntimeError("no overlapping scored rows")
    ref_ppl = math.exp(ref_nll / n)
    cand_ppl = math.exp(cand_nll / n)
    return n, kld_sum / n, 100.0 * same / n, dnll_sum / n, cand_ppl, cand_ppl / ref_ppl


def select_conservative(points: list[Point], target_kld: float, drop_tol_pp: float = 1.0) -> Point | None:
    """Pick the highest passing threshold (KLD <= target_kld), biasing toward ground truth when drops are close."""
    passing = [p for p in points if math.isfinite(p.kld) and p.kld <= target_kld]
    if not passing:
        return None
    passing.sort(key=lambda p: p.share)
    best = passing[-1]
    if best.drop_pct is not None:
        for cand in passing:
            if cand.drop_pct is not None and (best.drop_pct - cand.drop_pct) <= drop_tol_pp:
                return cand
    return best


def run_serve(engine: str, args: list[str], cmd_line: str) -> tuple[list[str], str]:
    proc = subprocess.Popen(
        [engine, "--serve", *args],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    out_lines: list[str] = []
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    try:
        for line in proc.stdout:
            if line.startswith("READY"):
                break
        else:
            err = proc.stderr.read()
            raise RuntimeError(f"engine exited before READY:\n{err[-800:]}")
        proc.stdin.write(cmd_line + "\n")
        proc.stdin.flush()
        for line in proc.stdout:
            line = line.rstrip("\n")
            out_lines.append(line)
            if line.startswith("DONE") or line.startswith("ERR"):
                break
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=60)
        stderr_text = proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if out_lines and out_lines[-1].startswith("ERR"):
        raise RuntimeError(f"engine error: {out_lines[-1]}")
    return out_lines, stderr_text


def score_stream(engine: str, base_args: list[str], extra: list[str], ids: list[int], score_from: int) -> tuple[dict, str]:
    with tempfile.NamedTemporaryFile(prefix="basalt_cal_", suffix=".tsv", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        _, stderr_text = run_serve(
            engine,
            [*base_args, *extra, "--ppl-out", str(out_path)],
            f"GEN 1 temperature=0 score={score_from} score_top=256 {','.join(map(str, ids))}",
        )
        return parse_score_tsv(out_path), stderr_text
    finally:
        if out_path.exists():
            os.unlink(out_path)


def build_stream(engine: str, base_args: list[str], tokens_file: Path | None, prompt_tokens: int, score_tokens: int) -> tuple[list[int], int]:
    if tokens_file is not None:
        ids = read_ids(tokens_file)[: prompt_tokens + score_tokens]
        if len(ids) <= prompt_tokens + 1:
            raise RuntimeError(f"{tokens_file}: need more than {prompt_tokens + 1} tokens, got {len(ids)}")
        return ids, prompt_tokens
    seed_ids = read_ids(DEFAULT_CONV)
    lines, _ = run_serve(engine, base_args, f"GEN {score_tokens} temperature=0 {','.join(map(str, seed_ids))}")
    gen = [int(ln.split()[1]) for ln in lines if ln.startswith("T ")]
    if len(gen) < 8:
        raise RuntimeError("failed to generate in-distribution calibration stream")
    return seed_ids + gen, len(seed_ids)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Calibrate --route-tail-share for a target mean KLD.")
    ap.add_argument("--model", required=True, help="Path to the .basalt model pack")
    ap.add_argument("--target-kld", type=float, default=0.01, help="Maximum allowed mean KLD vs exact (default 0.01)")
    ap.add_argument("--mode", choices=("paired", "uniform", "disk-only"), default="paired")
    ap.add_argument("--disk-ratio", type=float, default=2.0, help="F/S ratio in paired mode (default 2.0)")
    ap.add_argument("--tokens-file", type=Path, default=None, help="Optional token-id file; default generates from conv.ids")
    ap.add_argument("--prompt-tokens", type=int, default=256)
    ap.add_argument("--score-tokens", type=int, default=256)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--min-share", type=float, default=0.02)
    ap.add_argument("--max-share", type=float, default=0.45)
    ap.add_argument("--engine-bin", default=str(DEFAULT_BIN))
    a, extra = ap.parse_known_args(argv)
    engine_args = ["--model", a.model, *[x for x in extra if x != "--"]]
    if not (a.target_kld > 0.0 and 0.0 < a.min_share < a.max_share < 1.0):
        sys.exit("invalid --target-kld or share bounds")

    ids, score_from = build_stream(a.engine_bin, engine_args, a.tokens_file, a.prompt_tokens, a.score_tokens)
    ref_rows, _ = score_stream(a.engine_bin, engine_args, [], ids, score_from)
    ref_ppl = math.exp(sum(r[0] for r in ref_rows.values()) / len(ref_rows))
    print(f"Baseline (exact): {len(ref_rows)} scored rows, PPL {ref_ppl:.4f}, target KLD <= {a.target_kld:g}\n")

    lo, hi = a.min_share, a.max_share
    tested: dict[str, Point] = {}
    for step in range(a.steps):
        mid = 0.5 * (lo + hi) if step > 0 else min(hi, max(lo, 0.1))
        arg = format_share_arg(mid, a.mode, a.disk_ratio)
        if arg in tested:
            break
        cand_rows, err_text = score_stream(a.engine_bin, engine_args, ["--route-tail-share", arg], ids, score_from)
        n, kld, top1, dnll, ppl, ratio = compare_score_rows(ref_rows, cand_rows)
        missed, drop_pct = parse_drop_pct(err_text)
        pt = Point(mid, arg, n, kld, top1, dnll, ppl, ratio, missed, drop_pct)
        tested[arg] = pt
        if missed == 0:
            print("Every expert is held on GPU (0 misses); --route-tail-share has nothing to skip.")
            return 0
        if kld <= a.target_kld:
            lo = mid
        else:
            hi = mid

    pts = sorted(tested.values(), key=lambda p: p.share)
    print("| `--route-tail-share` | KLD | Top-1 | |dNLL| | PPL ratio | Misses dropped |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for p in pts:
        dp = f"{p.drop_pct:.1f}%" if p.drop_pct is not None else "n/a"
        print(f"| `{p.flag_arg}` | {p.kld:.5f} | {p.top1_pct:.2f}% | {p.dnll:.5f} | {p.ppl_ratio:.5f} | {dp} |")

    best = select_conservative(pts, a.target_kld)
    if best is None:
        print(f"\nNo tested threshold stayed <= target KLD {a.target_kld:g}; keep exact mode or lower --min-share.")
        return 1
    print(f"\nRecommended: --route-tail-share {best.flag_arg}  "
          f"(KLD {best.kld:.5f}, top-1 {best.top1_pct:.2f}%, PPL ratio {best.ppl_ratio:.5f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
