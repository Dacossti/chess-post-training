#!/usr/bin/env python3
"""On-policy Stockfish distillation (DAgger-style) for the chess post-training homework.

Put this file at the root of the homework repo (next to evaluate.py) and run:

    uv run train_distill.py --out runs/sf --rounds 6 --games 2000 --workers 12

Each round:
  1. COLLECT  the current model plays the provided engine (levels 0-3), the base model
              (opponent "-1") and itself ("-2") from book openings, with exactly the official rules (chess_hw.match.play_game: top-3 legality
              fallback, random move if all 3 are illegal, 250-ply cap, claimable draws).
  2. LABEL    every position after the 8-ply opening (both sides) is analysed by Stockfish
              (MultiPV). Its top moves become a SOFT target: softmax(score / T), with mates
              scored so that shorter mates are strongly preferred (so the model learns to
              actually finish games instead of drawing by repetition / 250-ply cap).
  3. TRAIN    on all data collected so far (aggregated, as in DAgger), loss =
                  CE(soft Stockfish target)                       (distillation)
                + lam_legal * -log P(legal moves)  at every ply   (legality)
                + lam_kl    * KL(base || model)    at every ply   (anti-forgetting)
  4. EVAL     the new weights against the engine at levels 1-3 (the graded score P is
              their mean) on seeds other than 0, plus a head-to-head match against the
              base model (tournament proxy); keep the round with the best P in <out>/best/.

Resume an interrupted run with --resume (same --out).
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import shutil
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from chess_hw import ChessTokenizer, load_model, save_model  # noqa: E402
from chess_hw.match import (EnginePlayer, _pair_task, evaluate_vs_engine, load_openings,  # noqa: E402
                            run_tasks, score_for, select_openings)
from chess_hw.match import play_game as official_play_game  # noqa: E402
from chess_hw.play import ModelPlayer  # noqa: E402

TOK = ChessTokenizer()
V = TOK.vocab_size
BOOK_PLIES = 8  # official games start after an 8-ply book opening

# ---------------------------------------------------------------------------
# Stockfish labelling
# ---------------------------------------------------------------------------

def find_stockfish(path: str | None) -> str:
    for cand in [path, shutil.which("stockfish"), "/usr/games/stockfish", "/usr/bin/stockfish"]:
        if cand and Path(cand).exists():
            return str(cand)
    raise SystemExit("Stockfish not found: install it (sudo apt install stockfish) or pass --stockfish PATH")


def score_to_value(score: chess.engine.PovScore, turn: chess.Color, mate_base: int = 3000, clip: int = 2000) -> float:
    """Centipawns from the side to move. Mate in n -> 3000 - 100 n (shorter mates much better)."""
    s = score.pov(turn)
    if s.is_mate():
        m = s.mate()
        return float(mate_base - 100 * m) if m > 0 else float(-mate_base - 100 * m)
    return float(max(-clip, min(clip, s.score())))


_W: dict = {}


def _open_sf():
    sf = chess.engine.SimpleEngine.popen_uci(_W["sf_path"])
    sf.configure({"Threads": 1, "Hash": 16})
    return sf


def _init_worker(model_path: str, base_path: str, sf_path: str, nodes: int, multipv: int, temp: float):
    torch.set_num_threads(1)
    _W.update(sf_path=sf_path, nodes=nodes, multipv=multipv, temp=temp)
    _W["player"] = ModelPlayer(load_model(model_path, device="cpu"), name="model")
    _W["base"] = ModelPlayer(load_model(base_path, device="cpu"), name="base")
    _W["sf"] = _open_sf()


def label_position(board: chess.Board):
    """Return (token ids, probabilities) of Stockfish's soft target, or None on failure."""
    for _ in range(2):
        try:
            infos = _W["sf"].analyse(board, chess.engine.Limit(nodes=_W["nodes"]), multipv=_W["multipv"])
            break
        except Exception:  # engine died: restart once
            try:
                _W["sf"].quit()
            except Exception:
                pass
            _W["sf"] = _open_sf()
    else:
        return None
    ids, vals, seen = [], [], set()
    for info in infos:
        pv = info.get("pv")
        if not pv or "score" not in info:
            continue
        uci = board.uci(pv[0])
        if uci in seen:
            continue
        seen.add(uci)
        ids.append(TOK.token_to_id[uci])
        vals.append(score_to_value(info["score"], board.turn))
    if not ids:
        return None
    v = np.array(vals, dtype=np.float64)
    p = np.exp((v - v.max()) / _W["temp"])
    p /= p.sum()
    return np.array(ids, dtype=np.int16), p.astype(np.float32)


def _game_task(task):
    gi, seed, level, model_white = task
    rng = random.Random(f"dagger-{seed}-{gi}")
    book = load_openings()
    oid = rng.randrange(len(book))
    model = _W["player"]
    if level == -1:      # base model (tournament-like, human-style opponent)
        opp = _W["base"]
    elif level == -2:    # self-play
        opp = model
    else:
        opp = EnginePlayer(level, seed=f"train-{seed}-{gi}")
    white, black = (model, opp) if model_white else (opp, model)
    rec = official_play_game(white, black, book[oid], oid)

    moves = rec.moves
    board = chess.Board()
    legal, tids, tps = [], [], []
    for t, u in enumerate(moves):
        legal.append(np.array(sorted(TOK.token_to_id[board.uci(m)] for m in board.legal_moves), dtype=np.int16))
        lab = label_position(board) if t >= BOOK_PLIES else None
        tids.append(lab[0] if lab else None)
        tps.append(lab[1] if lab else None)
        board.push_uci(u)
    color = chess.WHITE if model_white else chess.BLACK
    st = rec.white_stats if model_white else rec.black_stats
    return {
        "ids": np.array(TOK.encode(moves), dtype=np.int16),
        "legal": legal, "tid": tids, "tp": tps,
        "level": level, "score": score_for(rec.result, color),
        "termination": rec.termination, "fallbacks": st.fallbacks, "decisions": st.decisions,
    }


def collect(model_path, n_games, seed, args):
    rng = random.Random(f"collect-{seed}")
    tasks = [(g, seed, rng.choices(args.levels, args.level_weights)[0], g % 2 == 0) for g in range(n_games)]
    init = (str(model_path), str(args.base), args.stockfish, args.nodes, args.multipv, args.temp)
    out = []
    with get_context("spawn").Pool(args.workers, initializer=_init_worker, initargs=init) as pool:
        it = pool.imap_unordered(_game_task, tasks, chunksize=2)
        try:
            from tqdm import tqdm
            it = tqdm(it, total=n_games, desc="play+label", smoothing=0.05)
        except ImportError:
            pass
        for g in it:
            out.append(g)
    return out


def collect_summary(games):
    by = {}
    for g in games:
        d = by.setdefault(g["level"], [0, 0.0])
        d[0] += 1
        d[1] += g["score"]
    dec = sum(g["decisions"] for g in games)
    fb = sum(g["fallbacks"] for g in games)
    name = {-1: "base", -2: "self"}
    lv = " ".join(f"{name.get(k, f'L{k}')}:{v[1] / v[0]:.3f}" for k, v in sorted(by.items()))
    return f"self-play scores {lv} | random-move rate {fb / max(dec, 1):.2%}"

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def make_batch(games, K, dev):
    B = len(games)
    T = max(len(g["ids"]) for g in games) - 1
    x = np.zeros((B, T), dtype=np.int64)
    valid = np.zeros((B, T), dtype=bool)
    tid = np.zeros((B, T, K), dtype=np.int64)
    tp = np.zeros((B, T, K), dtype=np.float32)
    has_t = np.zeros((B, T), dtype=bool)
    flat = []
    for i, g in enumerate(games):
        n = len(g["ids"]) - 1
        x[i, :n] = g["ids"][:-1]
        valid[i, :n] = True
        for t in range(n):
            flat.append((i * T + t) * V + g["legal"][t].astype(np.int64))
            if g["tid"][t] is not None:
                k = len(g["tid"][t])
                tid[i, t, :k] = g["tid"][t]
                tp[i, t, :k] = g["tp"][t]
                has_t[i, t] = True
    mask = torch.zeros(B * T * V, dtype=torch.bool)
    mask[torch.from_numpy(np.concatenate(flat))] = True
    to = lambda a: torch.from_numpy(a).to(dev, non_blocking=True)  # noqa: E731
    return to(x), mask.view(B, T, V).to(dev), to(valid), to(tid), to(tp), to(has_t)


def train_round(model, base, games, args, dev, log):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    steps_total = args.epochs * ((len(games) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + np.cos(np.pi * min(s, steps_total) / steps_total)))
    model.train()
    order = list(range(len(games)))
    for ep in range(args.epochs):
        random.shuffle(order)
        acc = np.zeros(6)
        nb = 0
        for s in range(0, len(order), args.bs):
            x, mask, valid, tid, tp, has_t = make_batch([games[i] for i in order[s:s + args.bs]], args.multipv, dev)
            logp = F.log_softmax(model(x).float(), -1)
            vf, hf = valid.float(), has_t.float()

            l_legal = -(torch.logsumexp(logp.masked_fill(~mask, -1e9), -1) * vf).sum() / vf.sum()
            ce = -(tp * logp.gather(-1, tid)).sum(-1)
            l_ce = (ce * hf).sum() / hf.sum().clamp(min=1)
            if args.lam_kl > 0:
                with torch.no_grad():
                    blogp = F.log_softmax(base(x).float(), -1)
                kl = (blogp.exp() * (blogp - logp)).sum(-1)
                l_kl = (kl * vf).sum() / vf.sum()
            else:
                l_kl = torch.zeros((), device=dev)
            loss = l_ce + args.lam_legal * l_legal + args.lam_kl * l_kl

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            with torch.no_grad():
                top1 = logp.argmax(-1)
                legal_top1 = (mask.gather(-1, top1.unsqueeze(-1)).squeeze(-1).float() * vf).sum() / vf.sum()
                sf_top1 = ((top1 == tid[..., 0]).float() * hf).sum() / hf.sum().clamp(min=1)
            acc += [loss.item(), l_ce.item(), l_legal.item(), l_kl.item(), legal_top1.item(), sf_top1.item()]
            nb += 1
        a = acc / max(nb, 1)
        log(f"  epoch {ep}: loss {a[0]:.3f} | ce {a[1]:.3f} legal {a[2]:.4f} kl {a[3]:.3f} | "
            f"top1 legal {a[4]:.2%} top1=SF-best {a[5]:.2%}")
    model.eval()

# ---------------------------------------------------------------------------
# Evaluation and main loop
# ---------------------------------------------------------------------------

def vs_base(path, args):
    """Head-to-head score of `path` against the base model (both colours, private-like openings)."""
    oids = select_openings(args.eval_seeds[0] + 7, args.h2h_openings)
    tasks = [("a", "b", oid, w) for oid in oids for w in (True, False)]
    recs = run_tasks(_pair_task, tasks, {"a": str(path), "b": str(args.base)}, args.workers, progress=False)
    return float(np.mean([score_for(r["result"], chess.WHITE if r["meta"]["a_white"] else chess.BLACK)
                          for r in recs]))


def evaluate(path, args, log, h2h=True):
    res = []
    for sd in args.eval_seeds:
        r = evaluate_vs_engine(str(path), levels=(1, 2, 3), n_openings=args.eval_openings,
                               seed=sd, workers=args.workers, progress=False)
        res.append(r)
    mean = float(np.mean([r["mean_score"] for r in res]))  # = graded P (levels 1-3)
    per = {lv: float(np.mean([r["per_level"][lv]["score"] for r in res])) for lv in res[0]["per_level"]}
    rnd = float(np.mean([r["random_move_rate"] for r in res]))
    h = vs_base(path, args) if (h2h and args.h2h_openings > 0) else None
    log(f"  eval {path} (seeds {args.eval_seeds}): P(L1-3) {mean:.3f} | "
        + " ".join(f"L{k} {v:.3f}" for k, v in per.items()) + f" | random moves {rnd:.2%}"
        + (f" | vs base {h:.3f}" if h is not None else ""))
    return {"mean": mean, "per_level": per, "random_move_rate": rnd, "vs_base": h}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=str(ROOT / "base_model"))
    ap.add_argument("--out", default="runs/sf")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--games", type=int, default=2000, help="games per round")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3, -1, -2],
                    help="opponents: engine levels 0-4, -1 = base model, -2 = self-play")
    ap.add_argument("--level_weights", type=float, nargs="+", default=[0.05, 0.3, 0.3, 0.15, 0.1, 0.1])
    ap.add_argument("--stockfish", default=None)
    ap.add_argument("--nodes", type=int, default=10000, help="Stockfish nodes per position")
    ap.add_argument("--multipv", type=int, default=5)
    ap.add_argument("--temp", type=float, default=60.0, help="softmax temperature in centipawns")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lam_legal", type=float, default=1.0)
    ap.add_argument("--lam_kl", type=float, default=0.05)
    ap.add_argument("--eval_seeds", type=int, nargs="+", default=[101, 202])
    ap.add_argument("--eval_openings", type=int, default=50)
    ap.add_argument("--h2h_openings", type=int, default=100, help="openings for the match vs base (0 = skip)")
    ap.add_argument("--no_eval_base", action="store_true")
    args = ap.parse_args()
    assert len(args.levels) == len(args.level_weights)
    args.stockfish = find_stockfish(args.stockfish)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"=== {time.strftime('%Y-%m-%d %H:%M')} device={dev} stockfish={args.stockfish} args={vars(args)}")
    hist_path = out / "history.json"
    hist = json.loads(hist_path.read_text()) if (args.resume and hist_path.exists()) else {"rounds": []}

    base = load_model(args.base, device=dev)
    for p in base.parameters():
        p.requires_grad_(False)

    start = len(hist["rounds"]) if args.resume else 0
    if start > 0:
        cur = out / f"round{start - 1}"
        model = load_model(cur, device=dev)
        games = []
        for r in range(start):
            with open(out / f"data_round{r}.pkl", "rb") as fh:
                games += pickle.load(fh)
        log(f"resuming at round {start} from {cur} with {len(games)} games")
    else:
        cur = Path(args.base)
        model = load_model(args.base, device=dev)
        games = []
        if not args.no_eval_base and "base" not in hist:
            hist["base"] = evaluate(args.base, args, log, h2h=False)
            hist_path.write_text(json.dumps(hist, indent=1))

    best = max([r["eval"]["mean"] for r in hist["rounds"]], default=hist.get("base", {}).get("mean", -1))
    for r in range(start, args.rounds):
        log(f"--- round {r}")
        t = time.time()
        new = collect(cur, args.games, seed=1000 + r, args=args)
        with open(out / f"data_round{r}.pkl", "wb") as fh:
            pickle.dump(new, fh)
        games += new
        n_lab = sum(sum(x is not None for x in g["tid"]) for g in new)
        log(f"  collected {len(new)} games, {n_lab} labelled positions in {time.time() - t:.0f}s | "
            + collect_summary(new))

        t = time.time()
        train_round(model, base, games, args, dev, log)
        cur = save_model(model, out / f"round{r}").parent
        log(f"  trained on {len(games)} games in {time.time() - t:.0f}s -> {cur}")

        ev = evaluate(cur, args, log)
        hist["rounds"].append({"round": r, "eval": ev, "n_games": len(games)})
        hist_path.write_text(json.dumps(hist, indent=1))
        if ev["mean"] > best:
            best = ev["mean"]
            shutil.copytree(cur, out / "best", dirs_exist_ok=True)
            log(f"  new best P={best:.3f} -> {out / 'best'}")
    if (out / "best").exists():
        log(f"done. best P(L1-3) {best:.3f}: {out / 'best'}")
    else:
        log(f"done. no round beat the base model (P {best:.3f}); nothing copied to {out / 'best'}")


if __name__ == "__main__":
    main()
