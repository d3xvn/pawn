# Search results

All with `weights/pawn-1m`. "Nodes" is the number of positions evaluated per move.
Lc0/Maia matches: 100 games per row from 50 distinct openings (seed 1234 unless noted), each
played with both colors; Lc0 runs on the BLAS backend with smart pruning off and a fresh tree
every move. Elo differences are from the score alone; each row is roughly ±60.

## Puzzles (DeepMind 10K set, tuned search)

| Nodes | Solved | 1600–1999 | 2000–2399 | 2400–2799 |
|---|---|---|---|---|
| 1 | 74.6% | 64.6% | 37.0% | 12.7% |
| 16 | 82.9% | 79.7% | 54.4% | 21.3% |
| 64 | 90.0% | — | — | — |
| 256 | 95.0% | 94.9% | 87.2% | 64.1% |

Tuning (64 nodes, 10K puzzles), defaults → tuned:
`c_init` 1.25 → 0.8, FPU reduction 0.3 → 0.6, policy temperature 1.0 → 1.3: 88.7% → 90.0%.
Value-head temperature 0.6–1.6 on 2K puzzles: 89.9 / 90.7 / 90.7 / 90.3 / 89.2%, so unchanged at 1.0.

## No search (1 node each, Pawn with --avoid-repetition)

| Opponent | Params | W / D / L | Score | Elo diff |
|---|---|---|---|---|
| Maia-1900 | 0.87M | 86 / 10 / 4 | 91.0% | +402 |
| Lc0 11258-64x6-se | 4.6M | 78 / 18 / 4 | 87.0% | +330 |
| Lc0 11258-96x8-se | 5.6M | 59 / 32 / 9 | 75.0% | +191 |
| Lc0 11258-128x10-se | 7.3M | 37 / 40 / 23 | 57.0% | +49 |
| Lc0 11258-128x10-se (openings seed 7) | 7.3M | 49 / 25 / 26 | 61.5% | +81 |

## Equal search, tuned (256 nodes each)

| Opponent | W / D / L | Score | Elo diff |
|---|---|---|---|
| Maia-1900 | 87 / 11 / 2 | 92.5% | +436 |
| Lc0 11258-64x6-se | 67 / 23 / 10 | 78.5% | +225 |
| Lc0 11258-96x8-se | 56 / 32 / 12 | 72.0% | +164 |
| Lc0 11258-128x10-se | 40 / 33 / 27 | 56.5% | +45 |

Before tuning, the same table read 84.0 / 67.5 / 59.5 / 41.5%.

## Lc0 11258-128x10-se at other node counts (tuned)

| Nodes | W / D / L | Score |
|---|---|---|
| 64 | 25 / 27 / 48 | 38.5% |
| 64 (openings seed 7) | 20 / 33 / 47 | 36.5% |
| 128 | 24 / 41 / 35 | 44.5% |
| 128 (openings seed 7) | 32 / 34 / 34 | 49.0% |
| 1024 | 37 / 42 / 21 | 58.0% |

Variants at 256 nodes: draw score −0.1 gave 52% (37 / 30 / 33); tree reuse gave 57%
(36 / 42 / 22). Neither is on by default.

## Stockfish 19 at fixed UCI_Elo (256 nodes, tuned, 100 games per level)

| Level | W / D / L | Score |
|---|---|---|
| 3000 | 20 / 58 / 22 | 49% |
| 3190 | 11 / 60 / 29 | 41% |

Maximum-likelihood estimate: 3057. 89 of the 118 draws are threefold repetitions.

These used play.py's default 0.05 s per move, far below the 120s+1s time control UCI_Elo is
calibrated at, which weakens the top levels. At 2 s per move (12 Stockfish processes, one per core):

| Level | W / D / L | Score | Performance |
|---|---|---|---|
| 3000 | 4 / 65 / 31 | 36.5% | 2904 |
| 3190 (10 games) | 0 / 5 / 5 | 25% | ~3000 |
| 3000 (30 more games, played until Pawn's first mate) | 1 / 21 / 8 | 38.3% | ~2918 |

## Value fine-tune on search positions (not adopted)

170K positions visited by Pawn's 256-node self-play search, labelled by Stockfish (depth 10,
MultiPV 5), mixed 1:1 with unseen Lichess positions, 1M samples at Muon lr 0.002.

| | Released | Fine-tuned |
|---|---|---|
| Search-position holdout: value / policy loss | 0.582 / 1.818 | 0.558 / 1.748 |
| Lichess validation: value / policy loss | 0.529 / 1.509 | 0.536 / 1.526 |
| Puzzles, 1 node | 74.6% | 74.8% |
| Puzzles, 64 nodes (2K) | 90.7% | 89.9% |
| vs Lc0 128x10 at 64 nodes | 38.5% | 30.0% |

## Continued training on 70M more positions (not adopted)

From the final model, re-warmed to Muon lr 0.002 and decayed over the second half:
validation policy loss 1.5086 → 1.5129, value loss 0.5287 → 0.5303, puzzles 74.6% → 74.2%.
