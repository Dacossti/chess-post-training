#!/usr/bin/env python3
"""Offline retraining on the Stockfish-labelled games collected by train_distill.py.

Data collection is the expensive part; training is cheap. This script loads every
<data>/data_round*.pkl, holds out a few % of the games as a validation set (to see
whether the model generalises or just memorises), trains for many epochs from the
base model, saves checkpoints, and evaluates them against the engine (P = levels 1-3).

    uv run retrain.py --data runs/sf --out runs/retrain --epochs 20 --save_every 5
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import train_distill as td
from chess_hw import load_model, save_model


@torch.no_grad()
def validate(model, games, args, dev):
    model.eval()
    s = np.zeros(4)
    n = 0
    for i in range(0, len(games), args.bs):
        x, mask, valid, tid, tp, has_t = td.make_batch(games[i:i + args.bs], args.multipv, dev)
        logp = F.log_softmax(model(x).float(), -1)
        vf, hf = valid.float(), has_t.float()
        top1 = logp.argmax(-1)
        s += [((-(tp * logp.gather(-1, tid)).sum(-1)) * hf).sum().item(),
              (mask.gather(-1, top1.unsqueeze(-1)).squeeze(-1).float() * vf).sum().item(),
              ((top1 == tid[..., 0]).float() * hf).sum().item(),
              hf.sum().item()]
        n += vf.sum().item()
    return {"ce": s[0] / s[3], "top1_legal": s[1] / n, "top1_sf": s[2] / s[3]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="runs/sf", help="folder with data_round*.pkl")
    ap.add_argument("--base", default=str(td.ROOT / "base_model"))
    ap.add_argument("--init", default=None, help="weights to start from (default: base model)")
    ap.add_argument("--out", default="runs/retrain")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--save_every", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lam_ce", type=float, default=1.0, help="weight of the Stockfish imitation loss (0 = off)")
    ap.add_argument("--target", choices=["soft", "hard"], default="soft",
                    help="soft = Stockfish top-5 weighted by score, hard = Stockfish best move only")
    ap.add_argument("--skip_base_eval", action="store_true", help="don't re-evaluate the base model")
    ap.add_argument("--lam_legal", type=float, default=1.0)
    ap.add_argument("--lam_kl", type=float, default=0.05)
    ap.add_argument("--multipv", type=int, default=5)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--eval_seeds", type=int, nargs="+", default=[101, 202])
    ap.add_argument("--eval_openings", type=int, default=50)
    ap.add_argument("--h2h_openings", type=int, default=100)
    ap.add_argument("--no_eval", action="store_true", help="only train and save checkpoints")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(Path(args.data).glob("data_round*.pkl"))
    games = []
    for f in files:
        with open(f, "rb") as fh:
            games += pickle.load(fh)
    random.Random(0).shuffle(games)
    n_val = max(1, int(len(games) * args.val_frac))
    val, train = games[:n_val], games[n_val:]
    n_pos = sum(sum(t is not None for t in g["tid"]) for g in train)
    log(f"=== {time.strftime('%Y-%m-%d %H:%M')} {len(files)} files, {len(train)} train games ({n_pos} labelled "
        f"positions), {len(val)} val games | args={vars(args)}")

    base = load_model(args.base, device=dev)
    for p in base.parameters():
        p.requires_grad_(False)
    model = load_model(args.init or args.base, device=dev)
    v = validate(model, val, args, dev)
    log(f"  start: val ce {v['ce']:.3f} top1 legal {v['top1_legal']:.2%} top1=SF-best {v['top1_sf']:.2%}")

    # train_round runs `epochs` epochs with one cosine schedule; we run it in chunks of
    # save_every epochs over a single long schedule by driving the optimizer ourselves.
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    steps_per_ep = (len(train) + args.bs - 1) // args.bs
    total = args.epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total)))
    ckpts = []
    order = list(range(len(train)))
    for ep in range(args.epochs):
        model.train()
        t = time.time()
        random.shuffle(order)
        acc = np.zeros(3)
        for s in range(0, len(order), args.bs):
            x, mask, valid, tid, tp, has_t = td.make_batch([train[i] for i in order[s:s + args.bs]], args.multipv, dev)
            if args.target == "hard":
                tp = torch.zeros_like(tp)
                tp[..., 0] = 1.0
            logp = F.log_softmax(model(x).float(), -1)
            vf, hf = valid.float(), has_t.float()
            l_legal = -(torch.logsumexp(logp.masked_fill(~mask, -1e9), -1) * vf).sum() / vf.sum()
            l_ce = (-(tp * logp.gather(-1, tid)).sum(-1) * hf).sum() / hf.sum().clamp(min=1)
            with torch.no_grad():
                blogp = F.log_softmax(base(x).float(), -1)
            l_kl = ((blogp.exp() * (blogp - logp)).sum(-1) * vf).sum() / vf.sum()
            loss = args.lam_ce * l_ce + args.lam_legal * l_legal + args.lam_kl * l_kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            acc += [l_ce.item(), l_legal.item(), l_kl.item()]
        a = acc / steps_per_ep
        v = validate(model, val, args, dev)
        log(f"  epoch {ep + 1}: train ce {a[0]:.3f} legal {a[1]:.4f} kl {a[2]:.3f} | val ce {v['ce']:.3f} "
            f"top1 legal {v['top1_legal']:.2%} top1=SF-best {v['top1_sf']:.2%} ({time.time() - t:.0f}s)")
        if (ep + 1) % args.save_every == 0 or ep + 1 == args.epochs:
            ckpts.append(save_model(model, out / f"ep{ep + 1}").parent)

    if args.no_eval:
        log("done (no eval).")
        return
    hist = {} if args.skip_base_eval else {"base": td.evaluate(args.base, args, log, h2h=False)}
    best, best_p = None, hist["base"]["mean"] if hist else 0.085  # base P on seeds 101/202
    for c in ckpts:
        hist[c.name] = td.evaluate(c, args, log)
        (out / "history.json").write_text(json.dumps(hist, indent=1))
        if hist[c.name]["mean"] > best_p:
            best, best_p = c, hist[c.name]["mean"]
    if best is not None:
        shutil.copytree(best, out / "best", dirs_exist_ok=True)
        log(f"done. best {best.name}: P(L1-3) {best_p:.3f} -> {out / 'best'}")
    else:
        log(f"done. no checkpoint beat the base model (P {best_p:.3f})")


if __name__ == "__main__":
    main()
