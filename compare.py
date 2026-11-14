#!/usr/bin/env python3
"""Compare several checkpoints fairly: P (levels 1-3) on many openings, with standard errors,
plus a head-to-head match against the base model.

    uv run compare.py base_model runs/rr/round0 runs/rr/round1 runs/rr/round2 runs/rr/round3

Uses the same seeds and openings for every model, and seeds different from the
ones used to pick rounds during training (101, 202), so the comparison is not biased.
"""

import argparse
import json
from pathlib import Path

import chess
import numpy as np

import train_distill as td
from chess_hw.match import (_engine_task, _pair_task, run_tasks, score_for,  # noqa: F401
                            select_openings, summarize_vs_engine)


def engine_scores(path, seeds, n_openings, workers):
    tasks = [("m", lvl, sd, oid, col) for sd in seeds for lvl in (1, 2, 3)
             for oid in select_openings(sd, n_openings) for col in ("white", "black")]
    recs = run_tasks(_engine_task, tasks, {"m": str(path)}, workers, progress=True)
    per = {1: [], 2: [], 3: []}
    for r in recs:
        col = chess.WHITE if r["meta"]["model_color"] == "white" else chess.BLACK
        per[r["meta"]["level"]].append(score_for(r["result"], col))
    s = summarize_vs_engine(recs)
    return per, s["random_move_rate"]


def h2h(path, base, seed, n_openings, workers):
    tasks = [("a", "b", oid, w) for oid in select_openings(seed, n_openings) for w in (True, False)]
    recs = run_tasks(_pair_task, tasks, {"a": str(path), "b": str(base)}, workers, progress=False)
    x = np.array([score_for(r["result"], chess.WHITE if r["meta"]["a_white"] else chess.BLACK) for r in recs])
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--base", default=str(td.ROOT / "base_model"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[303, 404, 505, 606])
    ap.add_argument("--n_openings", type=int, default=50)
    ap.add_argument("--h2h_openings", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="runs/compare.json")
    args = ap.parse_args()

    rows = {}
    for m in args.models:
        per, rnd = engine_scores(m, args.seeds, args.n_openings, args.workers)
        lv = {k: (np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v))) for k, v in per.items()}
        P = np.mean([lv[k][0] for k in lv])
        P_se = np.sqrt(sum(lv[k][1] ** 2 for k in lv)) / 3
        hb = (None, None) if Path(m).resolve() == Path(args.base).resolve() else \
            h2h(m, args.base, args.seeds[0] + 1, args.h2h_openings, args.workers)
        rows[m] = {"P": P, "P_se": P_se, **{f"L{k}": lv[k][0] for k in lv},
                   "random_moves": rnd, "vs_base": hb[0], "vs_base_se": hb[1]}
        Path(args.out).write_text(json.dumps(rows, indent=1, default=float))

    n = len(args.seeds) * args.n_openings * 2
    print(f"\n{n} games per level per model (seeds {args.seeds})")
    print(f"{'model':32s} {'P (L1-3)':>15s} {'L1':>6s} {'L2':>6s} {'L3':>6s} {'random':>7s} {'vs base':>15s}")
    for m, r in rows.items():
        vb = f"{r['vs_base']:.3f} ± {r['vs_base_se']:.3f}" if r["vs_base"] is not None else "-"
        print(f"{m:32s} {r['P']:.3f} ± {r['P_se']:.3f}  {r['L1']:.3f}  {r['L2']:.3f}  {r['L3']:.3f} "
              f"{r['random_moves']:6.2%} {vb:>15s}")


if __name__ == "__main__":
    main()
