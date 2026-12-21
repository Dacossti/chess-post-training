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
Q-function. It raised the score **P from 0.088 to 0.118** (+34%) on held-out openings.

A second stage of **reinforcement learning on game results (GRPO)** pushed P further, to **0.138–0.141**,
but at the cost of losing slightly to the base model head to head. Since half of the grade came from a
tournament between models, the reranking model (round 5) was submitted.

**Official results:** graded score **P = 0.124** on the private openings (base model 0.088), and a tournament
Elo of **1020**, **11th of 106** submitted models (base model 1000).

**After the course debrief:** weighting decisive positions more raised P to **0.132–0.136** on new
openings (round 5: 0.116), still beating the base model head to head. See [Stage 3](#stage-3-decisive-positions).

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

```math
\mathcal{L} \;=\; \underbrace{\sum_{s} w_s \,\mathrm{CE}\big(q_s,\; \pi_\theta(\cdot \mid s, C_s)\big)}_{\text{rerank}}
\;+\; \lambda_{\text{legal}} \underbrace{\big(-\log \pi_\theta(\text{legal} \mid s)\big)}_{\text{legality}}
\;+\; \lambda_{\text{KL}} \underbrace{\mathrm{KL}\big(\pi_{\text{base}} \,\|\, \pi_\theta\big)}_{\text{anti-forgetting}}
```

where $C_s$ is the candidate set, $\pi_\theta(\cdot \mid s, C_s)$ is the model's softmax **restricted to the candidates**, and

```math
q_s(a) \;\propto\; \exp\!\big(v(a)/T\big), \quad a \in C_s, \qquad
w_s = \min\!\Big(1, \tfrac{\max_a v(a) - \min_a v(a)}{100}\Big).
```

- **Only reorders, never adds.** The restricted softmax changes the order of moves the model already
  considers. It never pushes probability towards moves the model does not understand.
- **Positions are weighted by what is at stake.** If all candidates are about equal, the position barely
  counts. If one candidate hangs a piece, it counts fully.
- **Why it works where imitation fails.** It is the closed form of KL-regularized reward maximization,
  $\pi^{\ast}(a) \propto \pi_{\text{ref}}(a)\, e^{r(a)/\beta}$ (the same objective behind RLHF and DPO). Here the
  reward is a **dense, per-move** engine estimate of $Q(s, a)$ instead of a sparse game result, so there is
  no credit-assignment problem and no need for exploration.

Settings: $T = 50$ cp, $\lambda_{\text{legal}} = 0.1$, $\lambda_{\text{KL}} = 0.3$, learning rate $10^{-4}$, 3 epochs per round.

## Stage 2: reinforcement learning on game results (GRPO)

Reranking saturates at P ≈ 0.12, because Stockfish's move scores are only a proxy for winning against this
particular engine. The second stage optimizes the graded quantity directly, starting from round 5:

1. **Play in groups.** 128 groups of 8 games per iteration. The games of a group share the same opening,
   opponent and colour; the model **samples** its moves (temperature 0.7) while the opponent is
   deterministic, so the games of a group differ only by the model's choices. Opponents: engine levels 1, 2, 3
   and the base model (weights 0.3, 0.3, 0.2, 0.2), the last one to keep tournament strength.
2. **Reward and advantage.** Reward = game result for the model (win 1, draw 0.5, loss 0). The advantage of a
   game is its reward minus the mean reward of its group, as in GRPO: no value network is needed, and groups
   where every game ended the same way carry no signal and are skipped.
3. **Train:**

```math
\mathcal{L} \;=\; -\sum_{g} A_g \,\frac{1}{|g|}\sum_{t \in g} \log \pi_\theta(a_t \mid s_t)
\;+\; \beta\, \mathrm{KL}\big(\pi_{\text{ref}} \,\|\, \pi_\theta\big)
\;+\; \lambda_{\text{legal}} \big(-\log \pi_\theta(\text{legal} \mid s)\big)
```

with the KL towards round 5 and the legality term computed at the model's plies.

Settings: learning rate $3 \cdot 10^{-5}$, $\beta = 0.1$, $\lambda_{\text{legal}} = 0.3$, 12 iterations of 1,024 games.

## Results

Final comparison on **held-out openings** (seeds never used for training or for choosing rounds),
400 games per level per model, ± one standard error:

| Model | P (L1–3) | L1 | L2 | L3 | vs base model |
|---|---|---|---|---|---|
| Base model | 0.088 ± 0.006 | 0.174 | 0.061 | 0.030 | — |
| Round 2 | 0.100 ± 0.006 | 0.200 | 0.070 | 0.031 | 0.509 ± 0.009 |
| **Round 5 (submitted)** | **0.118 ± 0.006** | **0.220** | **0.089** | **0.045** | **0.535 ± 0.010** |
| Round 7 | 0.121 ± 0.006 | 0.229 | 0.095 | 0.040 | 0.520 ± 0.011 |
| GRPO, iteration 7 | 0.137 ± 0.006 | 0.246 | 0.107 | 0.056 | 0.489 ± 0.010 |
| GRPO, iteration 9 | 0.138 ± 0.006 | 0.225 | 0.124 | 0.066 | 0.495 ± 0.009 |
| GRPO, iteration 11 | 0.141 ± 0.006 | 0.250 | 0.114 | 0.060 | 0.484 ± 0.010 |

**+34% on the graded score**, about 5 standard errors, with gains at all three levels, and a win over the base
model head to head. Rounds 5 and 7 are tied on P; round 5 does better against the base model (the
tournament proxy) and has drifted less from it.

**GRPO** adds another +0.02 on P (+57% over the base model in total), with the largest gains at levels 2 and 3,
but every GRPO checkpoint loses slightly to the base model head to head. Optimizing the result against one
fixed engine traded away some general strength. With half of the grade decided by a tournament between
models, round 5 was submitted. It ranked 11th of 106 in that tournament (Elo 1020).

**Learning curve.** Scores of each model in its own 2,000 practice games (a larger sample than the per-round evaluations):

| Model | Base | Round 0 | Round 1 | Round 2 | Round 3 | Round 4 | Round 5 | Round 6 |
|---|---|---|---|---|---|---|---|---|
| P (L1–3) | 0.080 | 0.103 | 0.112 | 0.124 | 0.117 | 0.117 | 0.117 | 0.121 |

The gains come from the first three rounds, then the method saturates at P ≈ 0.12.

**The base model blunders a lot.** In **22%** of positions, its first choice is at least 1.5 pawns worse than
another move in its own top 4: it "knows" a better move but ranks it lower. On held-out games, reranking
lowered this to 19.8% and raised the share of positions where its first choice is the best candidate from 47.6% to 48.6%.

## Stage 3: decisive positions

The course debrief found that the best tournament models were those that **converted won positions**.
Mine did not: in games where a move worth +5 pawns was among its top 4 candidates, it won only **10%**
(43% lost, 44% drawn by repetition). When such a move was a candidate, the model ranked it first only
**about 54%** of the time ([logs/finish_analysis.log](logs/finish_analysis.log)).

**The fix:** weight decisive positions more. The position weight was capped at 1, so a free queen
counted as much as a one-pawn gap. Raising the cap to 5 (`--w_cap 5`) keeps pure reranking of the
model's own moves, with repetitions scored as draws (`--rep_draw`).

**Held-out comparison** (new seeds 707–1010, 400 games per level per model):

| Model | P (L1–3) | L3 | Random moves | vs base model |
|---|---|---|---|---|
| Base model | 0.096 ± 0.006 | 0.043 | 2.89% | — |
| Round 5 (submitted) | 0.116 ± 0.006 | 0.026 | 3.40% | 0.530 ± 0.010 |
| Decisive, round 1 | 0.136 ± 0.007 | 0.055 | 3.02% | 0.521 ± 0.011 |
| **Decisive, round 2** | **0.132 ± 0.006** | **0.059** | **2.92%** | **0.532 ± 0.010** |

About +0.02 over round 5 (≈ 2 standard errors), and unlike GRPO, no loss against the base model.
Converting won games remains the main open problem.

```bash
uv run train_rerank.py --init runs/rr/round5 --out runs/decisive --rounds 3 --lam_legal 0.3 --lam_kl 0.3 --rep_draw --w_cap 5
```

## What did not work

| Experiment | P (L1–3) | Held-out match with Stockfish's best move | Finding |
|---|---|---|---|
| Base model | 0.085 | 24.1% | — |
| On-policy distillation, 6 rounds (Stockfish top-5, soft) | 0.064 – 0.082 | — | no round beat the base model |
| Offline distillation, 20 epochs, soft target | 0.087 | 24.3% | memorizes, does not generalize |
| Offline distillation, 20 epochs, best move only | 0.053 – 0.058 | 24.0% | memorizes faster, plays worse |
| Legality loss only | 0.060 – 0.076 | 18 – 21% | most legal model (1.2% random moves), but loses to the base model 0.40 – 0.60 |
| Reranking + repetitions scored as draws, from round 5 (3 rounds) | 0.111 – 0.126 (held-out seeds) | — | +0.008 over round 5 (≈ 1 SE), lower vs base model (0.519); not kept |
| Adding Stockfish's best move in winning positions (`--finish_cp 300`), from round 5 (3 rounds) | 0.100 – 0.109 (seeds 101, 202) | — | conversion unchanged (≈ 10%); memorizes, as in distillation |

- **Imitation does not generalize.** Training loss falls, validation loss rises from the first epoch, and the
  held-out agreement with Stockfish stays at 24%. The model has to rebuild the board from the move list with
  4 layers. It cannot learn *why* an engine move is good, only memorize it in the positions it has seen.
- **Legality is a trap.** Maximizing the probability of *any* legal move makes the model more legal and weaker:
  it moves probability onto bad legal moves. At full weight it does more harm than good.
- **Noise matters.** With 600 games per evaluation, P has a standard error of about ±0.015. Keeping the best of
  several noisy rounds overestimates it. Final models are compared on separate seeds with error bars (`compare.py`).

**Concepts:** post-training, distillation, DAgger (on-policy data aggregation), KL-regularized policy
improvement, advantage-weighted regression, expert iteration, GRPO (group-relative policy optimization),
dense vs sparse rewards, catastrophic forgetting,
evaluation noise and selection bias.

---

## Repository structure

```
chess-post-training/
├── README.md
├── assets/            # logos shown at the top of this page
├── train_rerank.py    # on-policy candidate reranking (the submitted method; stage 3 options)
├── train_rl.py        # GRPO on game results, starting from a reranking checkpoint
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
uv run train_rl.py --init runs/rr/round5 --out runs/rl --iters 12 --workers 12
```

Hardware: one laptop (16 CPU threads, RTX 3050 4 GB). Self-play and Stockfish scoring run on 12 CPU workers,
training on the GPU. One round takes about 25 minutes.

## Author

**Stave Icnel Dany Osias**, MVA Master student, Université Paris-Saclay
