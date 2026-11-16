# Write-up: Stave Icnel Dany Osias (Dacossti)

## Summary

I post-trained the model with **on-policy candidate reranking**: the model plays games, Stockfish scores the
model's own top-4 legal moves in every position it reaches, and the model is trained to rank the best of them
first. It never imitates a move it does not already consider. This is a one-step, KL-regularized policy
improvement with an engine-estimated Q-function, repeated over 8 rounds of new games (DAgger-style).
Over the first three rounds, the model's score against the engine at levels 1–3 rose from P = 0.080 to
about 0.12 on the large self-play samples, then stayed there, and the submitted model (round 5) reaches **P = 0.118 ± 0.006** against the base model's
**0.088 ± 0.006** on held-out openings (+34%), and beats the base model head to head (0.535 ± 0.010). Plain imitation of Stockfish, which I tried first, did not generalize and did
not beat the base model: the 4-layer model cannot learn *why* an engine move is good, only memorize it.

## Method

**Data.** All training data is on-policy and generated with the official game runner
(`chess_hw.match.play_game`: same top-3 legality fallback, 8-ply book openings, 250-ply cap).

- Each round, the current model plays 2,000 games, both colours, from random book openings, against a mix of
  opponents: engine level 0 (5%), level 1 (30%), level 2 (30%), level 3 (15%), the base model (10%) and itself (10%).
  The last two make the data closer to the tournament.
- In every position after the book (both sides to move), I take the model's **top-k legal moves by logit**
  (k = 4, from one forward pass over the whole game) and let Stockfish 14.1 score **exactly those moves**
  (`root_moves`, MultiPV = 4, 10,000 nodes, 1 thread). Scores are centipawns from the side to move; a mate
  in n is scored ±(3000 − 100n), so that shorter mates are clearly preferred.
- About 125k scored positions per round, about 1M in total over 8 rounds. Data is aggregated across rounds,
  and 5% of each round's games are held out for validation.

**Objective.** For a position s with candidate set C_s and Stockfish values v(a):

- **Target:** q_s(a) ∝ exp(v(a) / T) over the candidates, with T = 50 centipawns.
- **Rerank loss:** cross-entropy between q_s and the model's softmax **restricted to C_s**. This only reorders
  the moves the model already considers; it never pushes probability towards moves outside its top 4.
- **Position weight:** w_s = min(1, (max v − min v) / 100), so that positions where all candidates are about
  equal barely count, and positions where one candidate loses material count fully.
- **Legality:** −log P(legal moves), at every ply, weight λ_legal = 0.1.
- **Regularization:** KL(π_base ‖ π_θ) at every ply, weight λ_KL = 0.3, against forgetting.

Total loss = Σ_s w_s CE(q_s, π_θ(·|s, C_s)) / Σ_s w_s + 0.1 · L_legal + 0.3 · KL.

The target is the closed form of KL-regularized reward maximization, π*(a) ∝ π_ref(a) exp(r(a)/β) (the
objective behind RLHF and DPO), with a **dense per-move reward** from the engine instead of the sparse game
result. That removes the credit-assignment problem and the need for exploration.

**Algorithm and hyper-parameters.**

- 8 rounds of: collect 2,000 games → score candidates → train on all games so far → evaluate.
- Each round continues from the previous round's weights; fresh AdamW optimizer, learning rate 1e-4,
  no weight decay, 100-step linear warm-up then cosine decay, gradient clipping at 1.0.
- Batch = 32 full games (up to 250 positions each); 3 epochs per round on the aggregated data
  (from about 180 steps in round 0 to about 1,400 in round 7; about 6,400 steps in total).
- Model selection: P on levels 1–3 at seeds 101 and 202 after each round, then a final comparison of the
  candidate rounds on **separate seeds** (303, 404, 505, 606; 400 games per level per model) with standard
  errors, to avoid picking a round that was just lucky on one evaluation.

**Compute.** One laptop: 16 CPU threads, RTX 3050 Laptop GPU (4 GB), WSL2. Self-play and Stockfish scoring
run on 12 CPU workers (about 12 minutes per round), training on the GPU (10–60 seconds per round), evaluation
about 10 minutes per round. Total for the final method: about 3.3 hours for 8 rounds.

## Results

P = mean score against engine levels 1–3.

**Per-round scores of the model during data collection** (about 600 games each at L1 and L2, 300 at L3):

| Model playing | L1 | L2 | L3 | P |
|---|---|---|---|---|
| Base model | 0.150 | 0.064 | 0.026 | 0.080 |
| After round 0 | 0.191 | 0.087 | 0.030 | 0.103 |
| After round 1 | 0.197 | 0.088 | 0.051 | 0.112 |
| After round 2 | 0.215 | 0.104 | 0.054 | 0.124 |
| After round 3 | 0.214 | 0.110 | 0.028 | 0.117 |
| After round 4 | 0.212 | 0.093 | 0.046 | 0.117 |
| After round 5 | 0.213 | 0.095 | 0.042 | 0.117 |
| After round 6 | 0.212 | 0.100 | 0.050 | 0.121 |

The gains come from the first three rounds; from round 3 on, P stays at about 0.12. The held-out blunder rate
follows the same curve (22.0% → 19.9% after round 2, then 19.6% after round 7). Every round from 3 on beats
the base model head to head (0.517–0.550 over 200 games).

**Final comparison on held-out openings** (seeds 303, 404, 505, 606; ± one standard error):

| Model | P (L1–3) | L1 | L2 | L3 | Random moves | vs base model (400 games) |
|---|---|---|---|---|---|---|
| Base model | 0.088 ± 0.006 | 0.174 | 0.061 | 0.030 | 2.99% | — |
| Round 2 | 0.100 ± 0.006 | 0.200 | 0.070 | 0.031 | 3.11% | 0.509 ± 0.009 |
| **Round 5 (submitted)** | **0.118 ± 0.006** | **0.220** | **0.089** | **0.045** | 3.45% | **0.535 ± 0.010** |
| Round 7 | 0.121 ± 0.006 | 0.229 | 0.095 | 0.040 | 3.47% | 0.520 ± 0.011 |

Rounds 5 and 7 are tied on P (difference 0.003, well within the noise). I submitted round 5 because it does
better against the base model, the best proxy I have for the tournament, and it has drifted less from the base
model (KL 0.15 vs 0.165). The gain over the base model is about 5 standard errors. Legality did not improve
(the random-move rate even rose slightly, 3.0% → 3.5%): all of the gain comes from better move choices.

**Blunders.** In **22%** of positions, the base model's first choice was at least 1.5 pawns worse than another
move in its own top 4. On held-out games this fell to **19.8%** after round 5, and the share of positions where
its first choice is the best of its candidates rose from 47.6% to 48.6%. (The held-out set grows each round, so
these two numbers are measured on slightly different sets of games.) The effect per position is small, but it
removes blunders in exactly the positions the engine punishes.

## What did not work

All numbers are P on levels 1–3 at seeds 101/202 (base model: 0.085), 600 games per model, standard error ≈ ±0.015.

1. **On-policy Stockfish distillation** (`train_distill.py`). Same loop, but the target was Stockfish's own top-5
   moves (MultiPV, softmax with T = 60 cp), plus the legality loss (weight 1.0) and a KL penalty (0.05).
   6 rounds × 2,000 games (≈ 750k labelled positions): P = 0.077, 0.082, 0.081, 0.081, 0.077, 0.064, never above
   the base model. Legality improved (random moves 3.4% → 2.0%) and the model finished more games against the
   random player (level 0: 0.63 → 0.74), but play against the engine did not improve.

2. **More training on the same data** (`retrain.py`, 20 epochs from the base model, 5% of games held out):
   - soft Stockfish target: P = 0.087 / 0.086 (after 10 / 20 epochs);
   - Stockfish's best move only: P = 0.053 / 0.058;
   - in both cases, the **held-out** agreement with Stockfish's best move stayed at 24% (24.1% at the start),
     while training loss fell and validation loss rose from the first epoch. The model memorizes the engine's
     moves in the positions it has seen, but does not generalize. My explanation: with 4 layers and no board,
     it must reconstruct the position from the move list, and has no capacity left to learn why an engine move
     is good.

3. **Legality loss alone** (no Stockfish target): the most legal model (random moves 3.4% → 1.2%), but clearly
   weaker: P = 0.076 / 0.060, it lost to the base model (0.40 – 0.60), and its agreement with Stockfish dropped
   to 18–21%. Maximizing the probability of *any* legal move moves mass onto bad legal moves. This is why the
   final method uses it with a small weight (0.1).

4. **Selecting on a single small evaluation.** With 600 games, P has a standard error of about ±0.015, and
   taking the best of several rounds overestimates it (round 0 of the reranking run scored 0.124, rounds 1–3
   scored 0.105–0.117, while the larger self-play samples showed steady improvement). I therefore chose the
   final model with a separate, larger comparison on different seeds.
