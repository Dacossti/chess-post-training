<p align="center">
  <img src="assets/mva.jpg" alt="Université Paris-Saclay" height="70">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/ens-paris-saclay.jpg" alt="ENS Paris-Saclay" height="70">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/polytechnique.png" alt="École Polytechnique" height="70">
</p>

<h1 align="center">Post-Training a Chess Language Model</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face">
  <img src="https://img.shields.io/badge/Stockfish-2B2B2B?style=for-the-badge" alt="Stockfish">
  <img src="https://img.shields.io/badge/Lichess-000000?style=for-the-badge&logo=lichess&logoColor=white" alt="Lichess">
</p>

Homework for the **Foundations of Large Language Models** course of the
**MVA Master (Mathématiques, Vision, Apprentissage)**, Université Paris-Saclay, Fall 2026.

A tiny GPT-style model (**946,816 parameters**) was pre-trained on 940k Lichess games to predict the next
move, and plays like an average online player. The task is to **post-train** it so that it wins more games,
while everything except the weights stays fixed: architecture, tokenizer and decoding rule.

**Result:** imitating a much stronger engine (Stockfish) does **not** generalize for a model this small.
What works is **candidate reranking**: Stockfish scores the model's own top-4 moves, and the model learns to
put the safest one first. This is a one-step, KL-regularized policy improvement with an engine-estimated
Q-function. It raised the graded score **P from 0.085 to 0.124** after one round.

---

## The setup

| | |
|---|---|
| **Model** | GPT-style decoder, 4 layers, 4 heads, width 128, context 256, tied embeddings |
| **Tokens** | one token per UCI move (`e2e4`, `e7e8q`, …): 1,968 moves + 3 special tokens |
| **Input** | `[BOS] m1 m2 … mk`: the move list only. The model **never sees the board** or the legal moves |
| **Decoding** | greedy: try the top-1 token, then the 2nd, then the 3rd. If none is legal, a **random** legal move is played |
| **Opponent** | deterministic alpha-beta engine, levels 1–3 = search depth 1–3 plies + quiescence |
| **Games** | 8-ply book opening, each played with both colours, draw after 250 plies |

**Graded score.** $P = (S_1 + S_2 + S_3)/3$, where $S_k = (\text{wins} + 0.5\,\text{draws})/\text{games}$ against
engine level $k$, on private openings. A round-robin tournament between all submitted models gives a second, Elo-based score.

**Baseline.** The base model almost never loses to a random player but cannot finish games
(level 0: 36 wins, 64 draws). Against the engine it loses almost every game: P = 0.073 on seed 0, 0.085 on my
evaluation seeds. About 3% of its moves are illegal three times in a row and get replaced by a random move.

## Method: candidate reranking with Stockfish

Each round is on-policy (DAgger-style): the model reaches its own positions, and those positions are labelled.

1. **Play.** The current model plays 2,000 games with the official game runner, against engine levels 0–3,
   the base model and itself (the last two as a proxy for the tournament).
2. **Score its own candidates.** At every position after the book, take the model's top-$k$ **legal** moves
   ($k = 4$) and let Stockfish (10k nodes) score exactly those moves, in centipawns $v(a)$. Mates are scored
   $\pm(3000 - 100n)$, so that a shorter mate is clearly better.
3. **Train** on all games collected so far:

$$
\mathcal{L} \;=\; \underbrace{\sum_{s} w_s \,\mathrm{CE}\big(q_s,\; \pi_\theta(\cdot \mid s, C_s)\big)}_{\text{rerank}}
\;+\; \lambda_{\text{legal}} \underbrace{\big(-\log \pi_\theta(\text{legal} \mid s)\big)}_{\text{legality}}
\;+\; \lambda_{\text{KL}} \underbrace{\mathrm{KL}\big(\pi_{\text{base}} \,\|\, \pi_\theta\big)}_{\text{anti-forgetting}}
$$

where $C_s$ is the candidate set, $\pi_\theta(\cdot \mid s, C_s)$ is the model's softmax **restricted to the candidates**, and

$$
q_s(a) \;\propto\; \exp\!\big(v(a)/T\big), \quad a \in C_s, \qquad
w_s = \min\!\Big(1, \tfrac{\max_a v(a) - \min_a v(a)}{100}\Big).
$$

- **Only reorders, never adds.** The restricted softmax changes the order of moves the model already
  considers. It never pushes probability towards moves the model does not understand.
- **Positions are weighted by what is at stake.** If all candidates are about equal, the position barely
  counts. If one candidate hangs a piece, it counts fully.
- **Why it works where imitation fails.** It is the closed form of KL-regularized reward maximization,
  $\pi^{\ast}(a) \propto \pi_{\text{ref}}(a)\, e^{r(a)/\beta}$ (the same objective behind RLHF and DPO). Here the
  reward is a **dense, per-move** engine estimate of $Q(s, a)$ instead of a sparse game result, so there is
  no credit-assignment problem and no need for exploration.

Settings: $T = 50$ cp, $\lambda_{\text{legal}} = 0.1$, $\lambda_{\text{KL}} = 0.3$, learning rate $10^{-4}$, 3 epochs per round.

## Results

All numbers are P on levels 1–3, measured on the same openings (seeds 101 and 202, 600 games per model),
standard error ≈ ±0.015.

| Model | P (L1–3) | L1 | L2 | L3 | vs base model |
|---|---|---|---|---|---|
| Base model | 0.085 | 0.143 | 0.070 | 0.043 | — |
| **Reranking, round 0** | **0.124** | **0.208** | **0.117** | 0.048 | 0.525 |
| Reranking, round 1 | 0.105 | 0.188 | 0.087 | 0.040 | 0.507 |

<!-- TODO: replace with the final compare.py table (4 seeds x 50 openings, with standard errors) -->

**The base model blunders a lot.** In **22%** of positions, its first choice is at least 1.5 pawns worse than
another move in its own top 4: it "knows" a better move but ranks it lower. On held-out games, reranking
lowered this to 20.5% and raised the share of positions where its first choice is the best candidate from 47.6% to 48.9%.

## What did not work

| Experiment | P (L1–3) | Held-out match with Stockfish's best move | Finding |
|---|---|---|---|
| Base model | 0.085 | 24.1% | — |
| On-policy distillation, 6 rounds (Stockfish top-5, soft) | 0.064 – 0.082 | — | no round beat the base model |
| Offline distillation, 20 epochs, soft target | 0.087 | 24.3% | memorizes, does not generalize |
| Offline distillation, 20 epochs, best move only | 0.053 – 0.058 | 24.0% | memorizes faster, plays worse |
| Legality loss only | 0.060 – 0.076 | 18 – 21% | most legal model (1.2% random moves), but loses to the base model 0.40 – 0.60 |

- **Imitation does not generalize.** Training loss falls, validation loss rises from the first epoch, and the
  held-out agreement with Stockfish stays at 24%. The model has to rebuild the board from the move list with
  4 layers. It cannot learn *why* an engine move is good, only memorize it in the positions it has seen.
- **Legality is a trap.** Maximizing the probability of *any* legal move makes the model more legal and weaker:
  it moves probability onto bad legal moves. At full weight it does more harm than good.
- **Noise matters.** With 600 games per evaluation, P has a standard error of about ±0.015. Keeping the best of
  several noisy rounds overestimates it. Final models are compared on separate seeds with error bars (`compare.py`).

**Concepts:** post-training, distillation, DAgger (on-policy data aggregation), KL-regularized policy
improvement, advantage-weighted regression, expert iteration, dense vs sparse rewards, catastrophic forgetting,
evaluation noise and selection bias.

---

## Repository structure

```
chess-post-training/
├── README.md
├── assets/            # logos shown at the top of this page
├── train_rerank.py    # on-policy candidate reranking (the method that works)
├── train_distill.py   # on-policy Stockfish distillation (shared helpers + negative result)
├── retrain.py         # offline experiments on the distillation data
├── compare.py         # fair comparison of checkpoints, with standard errors
└── logs/              # training and evaluation logs
```

The scripts run at the root of the course repository, next to `evaluate.py`, and use its `chess_hw` package
(model, tokenizer, engine, game runner), which is not included here. Weights and game data are not included either.

```bash
uv run train_rerank.py --out runs/rr --rounds 4 --games 2000 --workers 12 --lam_legal 0.1 --lam_kl 0.3
uv run compare.py base_model runs/rr/round0 runs/rr/round1
```

Hardware: one laptop (16 CPU threads, RTX 3050 4 GB). Self-play and Stockfish scoring run on 12 CPU workers,
training on the GPU. One round takes about 25 minutes.

## Author

**Stave Icnel Dany Osias**, MVA Master student, Université Paris-Saclay
