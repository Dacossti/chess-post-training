# Write-up: Stave Icnel Dany Osias (Dacossti)

## Summary

I submitted a model trained by what I call **candidate reranking**: in each position the model reaches,
Stockfish scores the model's own four favourite legal moves, and I train the model to put the best of those
four first. I got there after the more obvious idea, imitating Stockfish directly, failed: the model memorized
Stockfish's moves on the training games but did not play any better on new ones.

Reranking worked. On openings I never used for training or for picking checkpoints, the submitted model
(round 5) scores **P = 0.118 ± 0.006** against **0.088 ± 0.006** for the base model, with gains at all three
levels, and **0.132** on the course's seed 0 (base: 0.073). It also beats the base model head to head,
**0.535 ± 0.010** over 400 games (about +24 Elo), which I cared about because of the tournament.

## Method

**The idea.** When I looked at the base model's games, the problem was not that it had no idea what to play.
In 22% of positions, its first choice was at least 1.5 pawns worse than another move that was also in its
own top 4. It "knew" a good move but ranked a blunder above it. Asking it to find Stockfish's move is asking
a 4-layer model that cannot see the board to understand why a strong engine plays what it plays. Asking it to
reorder moves it already considers is a much smaller request, and it targets exactly the mistakes that the
engine punishes.

**Data.** Everything is on-policy and played with the official game runner (`chess_hw.match.play_game`), so
the rules are exactly the evaluation's. Each round, the current model plays 2,000 games from random book
openings, with both colours. I mixed the opponents: engine levels 1 and 2 (30% each), level 3 (15%),
level 0 (5%), the base model (10%) and the model itself (10%). I added the last two because I did not want a
model that only knows how to play against the alpha-beta engine.

In every position after the 8-ply opening, I take the model's top 4 **legal** moves (one forward pass over the
whole game gives all the logits) and ask Stockfish 14.1 to score exactly those moves (`root_moves`, 10,000 nodes,
1 thread). Scores are in centipawns from the side to move, and a mate in n counts as ±(3000 − 100n) so that a
shorter mate is clearly preferred. That gives about 125,000 scored positions per round. I keep everything across
rounds and hold out 5% of each round's games to check that what I measure is not just memorization.

**Objective.** For each position, the target is a softmax over the four candidates, q(a) ∝ exp(v(a) / 50),
where v is Stockfish's score. The loss is the cross-entropy between this target and the model's softmax
**restricted to those four moves**, so training only changes their order and never pushes the model towards
a move it does not consider. I weight each position by how much is at stake, min(1, (best − worst) / 100):
if all four moves are about equal it barely counts, if one of them hangs a piece it counts fully.

I add two small terms: −log P(legal moves) with weight 0.1, and KL(base ‖ model) with weight 0.3 to keep the
model close to the base. In hindsight, this setup is a one-step, KL-regularized policy improvement: the target
has the same form as the optimal policy of KL-regularized reward maximization (π ∝ π_ref · e^{r/β}), with a
dense per-move reward from the engine instead of a game result at the very end. That is, I think, why it
needs so little data and compute compared to RL on game outcomes.

**Hyper-parameters.** 8 rounds of play → score → train → evaluate. Each round starts from the previous
round's weights with a fresh AdamW optimizer: learning rate 1e-4, no weight decay, 100-step warm-up then
cosine decay, gradient clipping at 1.0. A batch is 32 full games, and I train 3 epochs per round on all the data
so far, from about 180 steps in round 0 to about 1,400 in round 7 (about 6,400 in total).

**Compute.** Everything ran on my laptop: 16 CPU threads, an RTX 3050 Laptop GPU (4 GB), under WSL2.
Playing and scoring take about 12 minutes per round on 12 CPU workers, training takes under a minute on the
GPU, and evaluating takes about 10 minutes. The final method took about 3.3 hours for 8 rounds, and the whole
project, including the failed attempts and the comparisons, about 10 hours.

## Results and how I chose the model

The per-round evaluations (600 games each) were noisy: ±0.015 on P, enough that rounds jumped up and down.
I found a more reliable signal in each round's own 2,000 practice games, since they record how the current
model scores against the engine:

| Model playing | Base | Rd 0 | Rd 1 | Rd 2 | Rd 3 | Rd 4 | Rd 5 | Rd 6 |
|---|---|---|---|---|---|---|---|---|
| P (levels 1–3) | 0.080 | 0.103 | 0.112 | 0.124 | 0.117 | 0.117 | 0.117 | 0.121 |

The gains come from the first three rounds, then it levels off around 0.12. The blunder rate on held-out games
follows the same curve, from 22% down to about 19.8%.

Since picking the best of several noisy evaluations tends to pick a lucky one, I re-evaluated the candidates
on four seeds I had never used (303, 404, 505, 606), 400 games per level per model:

| Model | P (L1–3) | L1 | L2 | L3 | vs base model |
|---|---|---|---|---|---|
| Base model | 0.088 ± 0.006 | 0.174 | 0.061 | 0.030 | — |
| Round 2 | 0.100 ± 0.006 | 0.200 | 0.070 | 0.031 | 0.509 ± 0.009 |
| **Round 5 (submitted)** | **0.118 ± 0.006** | **0.220** | **0.089** | **0.045** | **0.535 ± 0.010** |
| Round 7 | 0.121 ± 0.006 | 0.229 | 0.095 | 0.040 | 0.520 ± 0.011 |

Rounds 5 and 7 are tied on P. I chose round 5 because it is better against the base model and has drifted less
from it. On seed 0, with the course's own command, round 5 scores 0.210 / 0.135 / 0.050, so P = 0.132.

One thing did not improve: legality. Random moves went from 3.0% to 3.5%. Reranking only reorders legal
candidates, and the legality weight of 0.1 was not enough to hold the line. All the gain comes from better
choices, not from fewer illegal moves.

## What did not work

**Imitating Stockfish (my first attempt).** I ran the same on-policy loop, but trained the model to predict
Stockfish's own top 5 moves (soft target), with the legality loss at full weight. Over 6 rounds and about
750,000 labelled positions, no round beat the base model: P went 0.077, 0.082, 0.081, 0.081, 0.077, 0.064
(base: 0.085 on those seeds). It did become more legal (random moves 3.4% → 2.0%) and better at finishing games
against the random player (level 0: 0.63 → 0.74), but not better against the engine.

**More training on the same data.** I thought it might just be undertrained, since each round trained for
only about 15 seconds. So I retrained from the base model for 20 epochs on all the data, holding out 5% of
the games. That is where it became clear what was going on. On the held-out games, the share of positions
where the model played Stockfish's best move was 24.1% before training and still 24.3% after, while the
training loss kept falling and the validation loss rose from the first epoch. The model was memorizing.
Training on Stockfish's single best move instead of its top 5 made it memorize faster and play worse
(P = 0.053 – 0.058). My conclusion is that a model this small, which has to rebuild the board from a list of
moves, simply cannot learn why an engine move is good, and that more data of the same kind would not change that.

**Legality alone.** Training with only the legality loss gave the most legal model of the project (1.2% random
moves) and also a clearly weaker one: P = 0.060 – 0.076, a loss to the base model (about 0.40 – 0.60), and
less agreement with Stockfish (18–21%). Making any legal move more likely also makes bad legal moves more likely.
This is why I kept the legality term small in the final method.

**Scoring repetitions as draws.** After submitting, I noticed that 35% of my model's games ended in threefold
repetition. The provided engine and the models are all deterministic and the engine ignores repetitions, so
once a position comes back, the game usually ends in a draw. I tried scoring any candidate move that recreates
an earlier position as a draw (0) instead of Stockfish's value: when losing, that rewards bailing out into a draw,
and when winning, it penalizes repeating instead of converting. I ran 3 more rounds from round 5, with the legality
weight raised to 0.3. The best round reached P = 0.126 ± 0.006 (vs 0.118 for round 5) but scored lower against
the base model (0.519 vs 0.535). Both differences are about one standard error, and the previous round of the
same run scored lower than round 5 (0.111). The one clear gain was legality (random moves 3.45% → 2.64%).
I decided to keep round 5: the gain on the engine was not significant, it came with a small loss against the base
model, and I preferred to submit a model that is better at chess over one that partly relies on how the engine
handles repetitions.
