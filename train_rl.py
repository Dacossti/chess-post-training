#!/usr/bin/env python3
"""Engine-focused RL (GRPO-style) on game results, chess post-training homework.

Starts from a post-trained model (e.g. reranking round 5) and optimizes the actual graded
quantity: the game result against the provided engine (levels 1-3), with games against the
base model mixed in so that tournament strength is not thrown away.

Each iteration:
  1. PLAY     groups of G games from the same opening, same opponent, same colour. The model
              SAMPLES its moves among the legal moves (temperature --temp); the engine and the
              base model are deterministic, so the games of a group differ only by the model's
              choices. Rules as in the official runner (book opening, 250-ply cap, claimable draws).
  2. REWARD   game result for the model: win 1, draw 0.5, loss 0.
              Advantage of a game = its reward - mean reward of its group (groups where every
              game got the same result carry no signal and are skipped).
  3. TRAIN    loss = - sum_games A_g * mean_t log pi(a_t | s_t)       (policy gradient)
                     + beta  * KL(pi_ref || pi)   at the model's plies  (stay close to --init)
                     + lam_legal * -log P(legal)  at the model's plies  (greedy play must stay legal)
  4. EVAL     every --eval_every iterations: greedy P on levels 1-3 (one seed) and a match
              against the base model. Every iteration is saved as <out>/iterN.

    uv run train_rl.py --init runs/rr/round5 --out runs/rl --iters 12 --workers 12
Resume with --resume. Pick the final model with compare.py.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from multiprocessing import get_context
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F

import train_distill as td
from chess_hw import load_model, save_model
from chess_hw.match import EnginePlayer, load_openings, score_for
from chess_hw.play import ModelPlayer

TOK = td.TOK
V = td.V
MAX_PLIES = 250
_W: dict = {}


def _init_worker(model_path: str, base_path: str, temp: float):
    torch.set_num_threads(1)
    _W["model"] = load_model(model_path, device="cpu").eval()
    _W["base"] = ModelPlayer(load_model(base_path, device="cpu"), name="base")
    _W["temp"] = temp


@torch.inference_mode()
def sample_move(board: chess.Board, rng: random.Random):
    """Sample a legal move from the model's distribution (restricted to legal moves)."""
    ids = torch.tensor([TOK.encode([m.uci() for m in board.move_stack])])
    logits = _W["model"](ids)[0, -1].float()
    legal = [m for m in board.legal_moves]
    lid = torch.tensor([TOK.token_to_id[board.uci(m)] for m in legal])
    p = torch.softmax(logits[lid] / _W["temp"], -1).numpy().astype(np.float64)
    p /= p.sum()
    j = rng.choices(range(len(legal)), weights=p)[0]
    return legal[j], int(lid[j])


def _game_task(task):
    gid, j, seed, oid, level, model_white = task
    rng = random.Random(f"rl-{seed}-{gid}-{j}")
    board = chess.Board()
    for u in load_openings()[oid]:
        board.push_uci(u)
    opp = _W["base"] if level == -1 else EnginePlayer(level, seed=f"rl-{seed}-{gid}")
    color = chess.WHITE if model_white else chess.BLACK
    plies, actions, legal = [], [], []
    result = None
    while True:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            result, term = outcome.result(), outcome.termination.name.lower()
            break
        if board.ply() >= MAX_PLIES:
            result, term = "1/2-1/2", "max_plies"
            break
        if board.turn == color:
            legal.append(np.array(sorted(TOK.token_to_id[board.uci(m)] for m in board.legal_moves), dtype=np.int16))
            mv, tid = sample_move(board, rng)
            plies.append(board.ply())  # position index t in [BOS] m1..mt predicts move t+1
            actions.append(tid)
        else:
            mv = opp.choose(board).move
            if mv is None:  # base model failed 3 times: random legal move, as in the official runner
                mv = rng.choice(sorted(board.legal_moves, key=lambda m: m.uci()))
        board.push(mv)
    return {
        "gid": gid, "level": level, "ids": np.array(TOK.encode([m.uci() for m in board.move_stack]), dtype=np.int16),
        "plies": np.array(plies, dtype=np.int64), "actions": np.array(actions, dtype=np.int64), "legal": legal,
        "reward": score_for(result, color), "termination": term,
    }


def collect(model_path, args, it):
    rng = random.Random(f"rl-collect-{it}")
    book = load_openings()
    tasks = []
    for g in range(args.groups):
        oid = rng.randrange(len(book))
        level = rng.choices(args.levels, args.level_weights)[0]
        white = rng.random() < 0.5
        tasks += [(g, j, it, oid, level, white) for j in range(args.group_size)]
    out = []
    with get_context("spawn").Pool(args.workers, initializer=_init_worker,
                                   initargs=(str(model_path), str(args.base), args.temp)) as pool:
        it_ = pool.imap_unordered(_game_task, tasks, chunksize=2)
        try:
            from tqdm import tqdm
            it_ = tqdm(it_, total=len(tasks), desc="rl games", smoothing=0.05)
        except ImportError:
            pass
        for g in it_:
            out.append(g)
    return out


def advantages(games):
    by = {}
    for g in games:
        by.setdefault(g["gid"], []).append(g)
    n_signal = 0
    for grp in by.values():
        r = np.array([g["reward"] for g in grp])
        a = r - r.mean()
        for g, ai in zip(grp, a):
            g["adv"] = float(ai)
        n_signal += float(r.std() > 0)
    return n_signal / max(len(by), 1)


def make_batch(games, dev):
    B = len(games)
    T = max(len(g["ids"]) for g in games) - 1
    x = np.zeros((B, T), dtype=np.int64)
    pos = np.zeros((B, T), dtype=bool)        # model's plies
    act = np.zeros((B, T), dtype=np.int64)
    adv = np.zeros((B,), dtype=np.float32)
    flat = []
    for i, g in enumerate(games):
        n = len(g["ids"]) - 1
        x[i, :n] = g["ids"][:-1]
        pos[i, g["plies"]] = True
        act[i, g["plies"]] = g["actions"]
        adv[i] = g["adv"]
        for t, lg in zip(g["plies"], g["legal"]):
            flat.append((i * T + t) * V + lg.astype(np.int64))
    mask = torch.zeros(B * T * V, dtype=torch.bool)
    mask[torch.from_numpy(np.concatenate(flat))] = True
    to = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
    return to(x), to(pos), to(act), to(adv), mask.view(B, T, V).to(dev)


def train_iter(model, ref, games, opt, args, dev, log):
    games = [g for g in games if len(g["plies"]) > 0]
    model.train()
    random.shuffle(games)
    acc, nb = np.zeros(4), 0
    for s in range(0, len(games), args.bs):
        x, pos, act, adv, mask = make_batch(games[s:s + args.bs], dev)
        logp = F.log_softmax(model(x).float(), -1)
        pf = pos.float()
        n_g = pf.sum(1).clamp(min=1)
        lp_act = (logp.gather(-1, act.unsqueeze(-1)).squeeze(-1) * pf).sum(1) / n_g  # mean log-prob per game
        l_pg = -(adv * lp_act).sum() / max(1, (adv != 0).sum().item())
        with torch.no_grad():
            rlogp = F.log_softmax(ref(x).float(), -1)
        kl = ((rlogp.exp() * (rlogp - logp)).sum(-1) * pf).sum() / pf.sum()
        l_legal = -(torch.logsumexp(logp.masked_fill(~mask, -1e9), -1) * pf).sum() / pf.sum()
        loss = l_pg + args.beta * kl + args.lam_legal * l_legal
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        acc += [l_pg.item(), kl.item(), l_legal.item(), loss.item()]
        nb += 1
    a = acc / max(nb, 1)
    log(f"  train: pg {a[0]:+.4f} kl {a[1]:.4f} legal {a[2]:.4f} ({nb} steps)")
    model.eval()


def quick_eval(path, args, log):
    a = argparse.Namespace(eval_seeds=[args.eval_seed], eval_openings=args.eval_openings, workers=args.workers,
                           h2h_openings=args.h2h_openings, base=args.base)
    return td.evaluate(path, a, log)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="starting weights, e.g. runs/rr/round5")
    ap.add_argument("--ref", default=None, help="KL reference (default: --init)")
    ap.add_argument("--base", default=str(td.ROOT / "base_model"))
    ap.add_argument("--out", default="runs/rl")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--groups", type=int, default=128, help="groups per iteration")
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3, -1], help="engine levels, -1 = base model")
    ap.add_argument("--level_weights", type=float, nargs="+", default=[0.3, 0.3, 0.2, 0.2])
    ap.add_argument("--temp", type=float, default=0.7, help="sampling temperature while playing")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--beta", type=float, default=0.1, help="KL weight towards --ref")
    ap.add_argument("--lam_legal", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--eval_every", type=int, default=2)
    ap.add_argument("--eval_seed", type=int, default=101)
    ap.add_argument("--eval_openings", type=int, default=50)
    ap.add_argument("--h2h_openings", type=int, default=100)
    args = ap.parse_args()
    assert len(args.levels) == len(args.level_weights)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"=== {time.strftime('%Y-%m-%d %H:%M')} device={dev} args={vars(args)}")
    hist_path = out / "history.json"
    hist = json.loads(hist_path.read_text()) if (args.resume and hist_path.exists()) else {"iters": []}
    start = len(hist["iters"])
    cur = out / f"iter{start - 1}" if start > 0 else Path(args.init)
    model = load_model(cur, device=dev)
    ref = load_model(args.ref or args.init, device=dev)
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    log(f"starting from {cur} (iteration {start})")

    for it in range(start, args.iters):
        log(f"--- iteration {it}")
        t = time.time()
        games = collect(cur, args, it)
        frac = advantages(games)
        by = {}
        for g in games:
            by.setdefault(g["level"], []).append(g["reward"])
        name = {-1: "base"}
        lv = " ".join(f"{name.get(k, f'L{k}')}:{np.mean(v):.3f}" for k, v in sorted(by.items()))
        rep = np.mean([g["termination"] == "threefold_repetition" for g in games])
        log(f"  {len(games)} sampled games in {time.time() - t:.0f}s | mean reward {lv} | "
            f"groups with signal {frac:.0%} | threefold repetitions {rep:.0%}")
        with open(out / f"games_iter{it}.pkl", "wb") as fh:
            pickle.dump([{k: g[k] for k in ("level", "reward", "termination")} for g in games], fh)

        train_iter(model, ref, games, opt, args, dev, log)
        cur = save_model(model, out / f"iter{it}").parent
        rec = {"iter": it}
        if (it + 1) % args.eval_every == 0 or it + 1 == args.iters:
            rec["eval"] = quick_eval(cur, args, log)
        hist["iters"].append(rec)
        hist_path.write_text(json.dumps(hist, indent=1))
    log("done. pick the final model with compare.py")


if __name__ == "__main__":
    main()
