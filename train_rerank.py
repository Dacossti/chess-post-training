#!/usr/bin/env python3
"""On-policy candidate reranking with Stockfish (DAgger-style), chess post-training homework.

Lesson from train_distill.py / retrain.py: imitating Stockfish's best move does NOT
generalise for this tiny model (held-out match with Stockfish stayed at ~24%). So instead
of teaching it a new move, we teach it to choose better among the moves it ALREADY likes:

Each round:
  1. COLLECT  the current model plays the engine (levels 0-3), the base model (-1) and
              itself (-2) with the official rules (chess_hw.match.play_game).
  2. LABEL    at every position after the 8-ply book (both sides), take the model's top-k
              LEGAL moves by logit and let Stockfish score exactly those moves
              (root_moves=..., MultiPV). Target q = softmax(score / T) over the k candidates.
              Each position is weighted by the score spread among the candidates, so
              "all candidates are fine" positions barely count and "one candidate hangs
              a piece" positions count fully.
  3. TRAIN    loss = sum_w CE(q, softmax(model logits restricted to the k candidates))
                    + lam_legal * -log P(legal)       (every ply)
                    + lam_kl    * KL(base || model)   (every ply, anti-forgetting)
              The restricted softmax only reorders the candidates; it does not push mass
              towards moves the model does not consider.
  4. EVAL     P = mean score vs engine levels 1-3 on seeds 101/202, + match vs the base
              model; best round copied to <out>/best/. Validation (held-out games) logs how
              often the model's top candidate is the best one and how often it blunders.

    uv run train_rerank.py --out runs/rr --rounds 4 --games 2000 --workers 12
Resume with --resume.

Options added after the first run:
  --init PATH   start from these weights instead of the base model (the KL penalty
                still pulls towards the base model).
  --rep_draw    a candidate move that recreates a position already seen in the game is
                scored as a draw (0), whatever Stockfish says. The provided engine and all
                models are deterministic and the engine ignores repetitions, so repeating a
                position usually ends in a threefold-repetition draw. In a lost position this
                makes the model bail out into a draw; in a won position it stops the model
                from repeating instead of converting.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import shutil
import time
from multiprocessing import get_context
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch
import torch.nn.functional as F

import train_distill as td
from chess_hw import load_model, save_model
from chess_hw.match import EnginePlayer, load_openings, score_for
from chess_hw.match import play_game as official_play_game

TOK = td.TOK
V = td.V
W = td._W  # per-worker state (model, base, stockfish), filled by td._init_worker


def _init_worker(model_path, base_path, sf_path, nodes, k, temp, spread_scale, rep_draw=False, finish_cp=0.0):
    td._init_worker(model_path, base_path, sf_path, nodes, k, temp)
    W["k"] = k
    W["spread_scale"] = spread_scale
    W["rep_draw"] = rep_draw
    W["finish_cp"] = finish_cp


def stockfish_best(board: chess.Board):
    """Stockfish's own best move and its value (centipawns, side to move), or (None, None)."""
    try:
        info = W["sf"].analyse(board, chess.engine.Limit(nodes=W["nodes"]))
    except Exception:
        return None, None
    pv = info.get("pv")
    if not pv or "score" not in info:
        return None, None
    return pv[0], td.score_to_value(info["score"], board.turn)


def score_candidates(board: chess.Board, moves):
    """Stockfish values (centipawns, side to move) of exactly `moves`, or None."""
    for _ in range(2):
        try:
            infos = W["sf"].analyse(board, chess.engine.Limit(nodes=W["nodes"]),
                                    multipv=len(moves), root_moves=moves)
            break
        except Exception:
            try:
                W["sf"].quit()
            except Exception:
                pass
            W["sf"] = td._open_sf()
    else:
        return None
    vals = {}
    for info in infos:
        pv = info.get("pv")
        if pv and "score" in info and pv[0] not in vals:
            vals[pv[0]] = td.score_to_value(info["score"], board.turn)
    if len(vals) < len(moves):
        return None
    return [vals[m] for m in moves]


def _game_task(task):
    gi, seed, level, model_white = task
    rng = random.Random(f"rerank-{seed}-{gi}")
    book = load_openings()
    oid = rng.randrange(len(book))
    model = W["player"]
    if level == -1:
        opp = W["base"]
    elif level == -2:
        opp = model
    else:
        opp = EnginePlayer(level, seed=f"rr-{seed}-{gi}")
    white, black = (model, opp) if model_white else (opp, model)
    rec = official_play_game(white, black, book[oid], oid)
    moves = rec.moves
    ids = TOK.encode(moves)

    with torch.inference_mode():  # model logits at every position of the game, one pass
        logits = model.model(torch.tensor([ids[:-1]]))[0].float().numpy()

    k, T = W["k"], W["temp"]
    board = chess.Board()
    legal, cid, cq, cw = [], [], [], []
    n_rep = n_fin = 0
    model_color = chess.WHITE if model_white else chess.BLACK
    max_adv = -1e9  # best value the model had in hand at one of its own moves
    for t, u in enumerate(moves):
        lg = sorted(TOK.token_to_id[board.uci(m)] for m in board.legal_moves)
        legal.append(np.array(lg, dtype=np.int16))
        c_ids = c_q = None
        w = 0.0
        if t >= td.BOOK_PLIES and len(lg) >= 2:
            lset = set(lg)
            cands = [int(i) for i in np.argsort(-logits[t], kind="stable") if int(i) in lset][:k]
            cmoves = [chess.Move.from_uci(TOK.id_to_token[i]) for i in cands]
            vals = score_candidates(board, cmoves)
            if vals is not None and W.get("finish_cp") and max(vals) >= W["finish_cp"]:
                # Winning position: make sure the move that converts is a candidate, even if the model
                # does not consider it. The base model has seen few mates (most Lichess games end by
                # resignation), so reranking its own top-k alone cannot teach it to finish games.
                bm, bv = stockfish_best(board)
                if bm is not None and bm not in cmoves and board.is_legal(bm):
                    bid = TOK.token_to_id.get(board.uci(bm))
                    if bid is not None:
                        cands.append(int(bid))
                        cmoves.append(bm)
                        vals.append(bv)
                        n_fin += 1
            if vals is not None and board.turn == model_color:
                max_adv = max(max_adv, max(vals))
            if vals is not None and W.get("rep_draw"):
                for j, mv in enumerate(cmoves):
                    board.push(mv)
                    if board.is_repetition(2):  # this position already occurred in the game
                        vals[j] = 0.0
                        n_rep += 1
                    board.pop()
            if vals is not None:
                v = np.array(vals, dtype=np.float64)
                q = np.exp((v - v.max()) / T)
                q /= q.sum()
                c_ids = np.array(cands, dtype=np.int16)
                c_q = q.astype(np.float32)
                w = float(min(1.0, (v.max() - v.min()) / W["spread_scale"]))
                c_v = v.astype(np.float32)
        cid.append(c_ids)
        cq.append(c_q)
        cw.append(w)
        if c_ids is not None:
            cw[-1] = (w, c_v)
        board.push_uci(u)
    st = rec.white_stats if model_white else rec.black_stats
    return {
        "ids": np.array(ids, dtype=np.int16), "legal": legal, "cid": cid, "cq": cq,
        "cw": [x[0] if isinstance(x, tuple) else x for x in cw],
        "cv": [x[1] if isinstance(x, tuple) else None for x in cw],
        "level": level, "score": score_for(rec.result, chess.WHITE if model_white else chess.BLACK),
        "fallbacks": st.fallbacks, "decisions": st.decisions, "n_rep": n_rep, "n_fin": n_fin,
        "max_adv": float(max_adv),
        "termination": rec.termination,
    }


def collect(model_path, n_games, seed, args):
    rng = random.Random(f"rr-collect-{seed}")
    tasks = [(g, seed, rng.choices(args.levels, args.level_weights)[0], g % 2 == 0) for g in range(n_games)]
    init = (str(model_path), str(args.base), args.stockfish, args.nodes, args.k, args.temp, args.spread_scale,
            args.rep_draw, args.finish_cp)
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


W_CAP = 1.0      # set from --w_cap in main()
SPREAD = 100.0   # set from --spread_scale in main()


def make_batch(games, K, dev):
    B = len(games)
    T = max(len(g["ids"]) for g in games) - 1
    x = np.zeros((B, T), dtype=np.int64)
    valid = np.zeros((B, T), dtype=bool)
    cid = np.zeros((B, T, K), dtype=np.int64)
    cq = np.zeros((B, T, K), dtype=np.float32)
    cv = np.zeros((B, T, K), dtype=np.float32)
    cmask = np.zeros((B, T, K), dtype=bool)
    cw = np.zeros((B, T), dtype=np.float32)
    flat = []
    for i, g in enumerate(games):
        n = len(g["ids"]) - 1
        x[i, :n] = g["ids"][:-1]
        valid[i, :n] = True
        for t in range(n):
            flat.append((i * T + t) * V + g["legal"][t].astype(np.int64))
            if g["cid"][t] is not None:
                m = len(g["cid"][t])
                cid[i, t, :m] = g["cid"][t]
                cq[i, t, :m] = g["cq"][t]
                cv[i, t, :m] = g["cv"][t]
                cmask[i, t, :m] = True
                v = np.asarray(g["cv"][t], dtype=np.float64)
                cw[i, t] = min(W_CAP, (v.max() - v.min()) / SPREAD)
    mask = torch.zeros(B * T * V, dtype=torch.bool)
    mask[torch.from_numpy(np.concatenate(flat))] = True
    to = lambda a: torch.from_numpy(a).to(dev, non_blocking=True)  # noqa: E731
    return to(x), mask.view(B, T, V).to(dev), to(valid), to(cid), to(cq), to(cv), to(cmask), to(cw)


def losses(model, base, batch, args):
    x, mask, valid, cid, cq, cv, cmask, cw = batch
    logp = F.log_softmax(model(x).float(), -1)
    vf = valid.float()
    l_legal = -(torch.logsumexp(logp.masked_fill(~mask, -1e9), -1) * vf).sum() / vf.sum()
    cl = logp.gather(-1, cid).masked_fill(~cmask, -1e9)
    lpc = cl - torch.logsumexp(cl, -1, keepdim=True)  # log-softmax restricted to the candidates
    ce = -(cq * lpc.masked_fill(~cmask, 0)).sum(-1)
    l_rr = (ce * cw).sum() / cw.sum().clamp(min=1e-6)
    if args.lam_kl > 0:
        with torch.no_grad():
            blogp = F.log_softmax(base(x).float(), -1)
        l_kl = ((blogp.exp() * (blogp - logp)).sum(-1) * vf).sum() / vf.sum()
    else:
        l_kl = torch.zeros((), device=x.device)
    # diagnostics: is the model's top candidate the best one? does it blunder (>= 150 cp worse)?
    with torch.no_grad():
        has = cmask.any(-1) & (cmask.sum(-1) >= 2)
        top = cl.argmax(-1, keepdim=True)
        v_top = cv.gather(-1, top).squeeze(-1)
        v_best = cv.masked_fill(~cmask, -1e9).max(-1).values
        hf = has.float()
        best_rate = (((v_best - v_top) < 1e-3).float() * hf).sum() / hf.sum().clamp(min=1)
        blunder = (((v_best - v_top) >= 150).float() * hf).sum() / hf.sum().clamp(min=1)
        v_min = cv.masked_fill(~cmask, 1e9).min(-1).values
        dec = (has & (v_best >= 500) & (v_best - v_min >= 300)).float()  # a winning move is a candidate
        decisive = (((v_best - v_top) <= 50).float() * dec).sum() / dec.sum().clamp(min=1)
    return l_rr, l_legal, l_kl, best_rate, blunder, decisive


def run_epochs(model, base, games, args, dev, log, epochs, val=None):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    total = epochs * ((len(games) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total)))
    order = list(range(len(games)))
    for ep in range(epochs):
        model.train()
        random.shuffle(order)
        acc, nb = np.zeros(6), 0
        for s in range(0, len(order), args.bs):
            b = make_batch([games[i] for i in order[s:s + args.bs]], args.K, dev)
            l_rr, l_legal, l_kl, br, bl, dc = losses(model, base, b, args)
            loss = l_rr + args.lam_legal * l_legal + args.lam_kl * l_kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            acc += [l_rr.item(), l_legal.item(), l_kl.item(), br.item(), bl.item(), dc.item()]
            nb += 1
        a = acc / max(nb, 1)
        msg = (f"  epoch {ep}: rerank {a[0]:.3f} legal {a[1]:.4f} kl {a[2]:.3f} | train: top=best {a[3]:.2%} "
               f"blunder {a[4]:.2%} winning-move-first {a[5]:.1%}")
        if val:
            v = validate(model, base, val, args, dev)
            msg += f" | val: top=best {v[0]:.2%} blunder {v[1]:.2%} winning-move-first {v[2]:.1%}"
        log(msg)
    model.eval()


@torch.no_grad()
def validate(model, base, games, args, dev):
    model.eval()
    s, n = np.zeros(3), 0
    for i in range(0, len(games), args.bs):
        b = make_batch(games[i:i + args.bs], args.K, dev)
        _, _, _, br, bl, dc = losses(model, base, b, args)
        s += [br.item(), bl.item(), dc.item()]
        n += 1
    return s / max(n, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=str(td.ROOT / "base_model"))
    ap.add_argument("--init", default=None, help="starting weights (default: the base model)")
    ap.add_argument("--rep_draw", action="store_true", help="score repetition moves as draws (0)")
    ap.add_argument("--w_cap", type=float, default=1.0,
                    help="position weight = min(w_cap, spread / spread_scale): > 1 lets decisive positions count more")
    ap.add_argument("--finish_cp", type=float, default=0.0,
                    help="if > 0: when the best candidate is worth at least this many centipawns, add Stockfish's "
                         "own best move to the candidates (teaches the model to convert won positions)")
    ap.add_argument("--out", default="runs/rr")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3, -1, -2])
    ap.add_argument("--level_weights", type=float, nargs="+", default=[0.05, 0.3, 0.3, 0.15, 0.1, 0.1])
    ap.add_argument("--stockfish", default=None)
    ap.add_argument("--nodes", type=int, default=10000)
    ap.add_argument("--k", type=int, default=4, help="number of model candidates scored per position")
    ap.add_argument("--temp", type=float, default=50.0, help="softmax temperature (centipawns)")
    ap.add_argument("--spread_scale", type=float, default=100.0,
                    help="position weight = min(1, (best - worst candidate) / spread_scale)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam_legal", type=float, default=1.0)
    ap.add_argument("--lam_kl", type=float, default=0.1)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--eval_seeds", type=int, nargs="+", default=[101, 202])
    ap.add_argument("--eval_openings", type=int, default=50)
    ap.add_argument("--h2h_openings", type=int, default=100)
    ap.add_argument("--base_p", type=float, default=0.085, help="base model P on the eval seeds (known)")
    args = ap.parse_args()
    assert len(args.levels) == len(args.level_weights)
    args.stockfish = td.find_stockfish(args.stockfish)
    args.K = args.k + (1 if args.finish_cp > 0 else 0)
    global W_CAP, SPREAD
    W_CAP, SPREAD = args.w_cap, args.spread_scale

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
    hist = json.loads(hist_path.read_text()) if (args.resume and hist_path.exists()) else {"rounds": []}
    base = load_model(args.base, device=dev)
    for p in base.parameters():
        p.requires_grad_(False)

    start = len(hist["rounds"]) if args.resume else 0
    train, val = [], []
    if start > 0:
        cur = out / f"round{start - 1}"
        model = load_model(cur, device=dev)
        for r in range(start):
            with open(out / f"data_round{r}.pkl", "rb") as fh:
                g = pickle.load(fh)
            nv = int(len(g) * args.val_frac)
            val += g[:nv]
            train += g[nv:]
        log(f"resuming at round {start} from {cur} ({len(train)} train / {len(val)} val games)")
    else:
        cur = Path(args.init or args.base)
        model = load_model(cur, device=dev)
        if args.init:
            log(f"starting from {cur}")

    best = max([r["eval"]["mean"] for r in hist["rounds"]], default=args.base_p)
    for r in range(start, args.rounds):
        log(f"--- round {r}")
        t = time.time()
        new = collect(cur, args.games, seed=2000 + r, args=args)
        with open(out / f"data_round{r}.pkl", "wb") as fh:
            pickle.dump(new, fh)
        nv = int(len(new) * args.val_frac)
        val += new[:nv]
        train += new[nv:]
        n_lab = sum(sum(c is not None for c in g["cid"]) for g in new)
        log(f"  collected {len(new)} games, {n_lab} scored positions in {time.time() - t:.0f}s | "
            + td.collect_summary(new))
        n_rep = sum(g.get("n_rep", 0) for g in new)
        rep_draws = sum(g.get("termination") == "threefold_repetition" for g in new)
        log(f"  repetition candidates scored as draws: {n_rep} | games ending in threefold repetition: "
            f"{rep_draws}/{len(new)}")
        n_fin = sum(g.get("n_fin", 0) for g in new)
        won_pos = [g for g in new if g.get("max_adv", -1e9) >= 500]
        conv = sum(g["score"] == 1.0 for g in won_pos)
        log(f"  finishing moves added: {n_fin} | games where the model reached +5 pawns: {len(won_pos)}, "
            f"won {conv} ({conv / max(len(won_pos), 1):.1%})")
        v0 = validate(model, base, val, args, dev)
        log(f"  before training: val top=best {v0[0]:.2%} blunder {v0[1]:.2%} winning-move-first {v0[2]:.1%}")

        t = time.time()
        run_epochs(model, base, train, args, dev, log, args.epochs, val=val)
        cur = save_model(model, out / f"round{r}").parent
        log(f"  trained on {len(train)} games in {time.time() - t:.0f}s -> {cur}")

        ev = td.evaluate(cur, args, log)
        hist["rounds"].append({"round": r, "eval": ev})
        hist_path.write_text(json.dumps(hist, indent=1))
        if ev["mean"] > best:
            best = ev["mean"]
            shutil.copytree(cur, out / "best", dirs_exist_ok=True)
            log(f"  new best P={best:.3f} -> {out / 'best'}")
    if (out / "best").exists():
        log(f"done. best P(L1-3) {best:.3f}: {out / 'best'}")
    else:
        log(f"done. no round beat the base model (P {args.base_p:.3f})")


if __name__ == "__main__":
    main()
