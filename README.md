# Pawn

A **0.94M-parameter** chess transformer that plays without search: one forward pass per move,
no tree search, no lookahead. It solves **74.6%** of DeepMind's 10,000-puzzle benchmark, where
DeepMind's 9M-parameter searchless model solves 85.5%, and plays at roughly 2000-level strength.

**[Play against Pawn in your browser](https://d3xvn.com/pawn)**. The model runs locally on your device.

**[Read how it was built](https://medium.com/@d3xvn/how-i-trained-pawn-the-strongest-transformer-based-searchless-chess-model-below-1m-parameters-67c5a58b31e8)**, a technical write-up on Medium.

It was trained from scratch on a single MacBook (M4 Pro) in about 10 hours, using Stockfish
evaluations from the public [Lichess evaluation database](https://database.lichess.org/#evals).

![Pawn checkmating Stockfish 19 at its 2500 Elo setting](assets/pawn-vs-stockfish.gif)

*One of Pawn's wins against Stockfish 19 at its limited-strength 2500 Elo setting.*

## Results

| Metric | Pawn (0.94M) |
|---|---|
| DeepMind puzzle set (10,000 Lichess puzzles, exact-sequence match) | **74.6%** |
| Matches Stockfish's best move on held-out positions | 53.9% |
| Elo vs Stockfish 19 at fixed strength (600 games, see caveats) | ~2109 |

Puzzle accuracy by puzzle rating:

| Rating | 400–799 | 800–1199 | 1200–1599 | 1600–1999 | 2000–2399 | 2400–2799 |
|---|---|---|---|---|---|---|
| Solved | 98.1% | 94.1% | 84.5% | 64.6% | 37.0% | 12.7% |

Puzzle scoring follows DeepMind's protocol exactly: the model must reproduce the full solution
line, except that any checkmating move also counts. Every position from the puzzle set was
removed from the training data. Match details and raw training logs are in [`results/`](results).

### How it compares

Only the DeepMind puzzle comparison is like-for-like. The other projects measure strength in
different ways, so treat the rest as rough placement.

| Model | Params | Reported result | Comparable? |
|---|---|---|---|
| **Pawn** | **0.94M** | 74.6% DeepMind puzzles; ~2109 vs fixed-strength Stockfish | — |
| [DeepMind searchless chess](https://arxiv.org/abs/2402.04494) | 9M | 85.5% DeepMind puzzles; 2054 Lichess blitz (mostly vs bots) | Puzzles: yes |
| [searchless-chess ViT-Small](https://github.com/mateuszgrzyb-pl/searchless-chess) | 2.64M | ~1817 estimated from puzzles | Same method, different puzzles |
| [searchless-chess ViT-Medium](https://github.com/mateuszgrzyb-pl/searchless-chess) | 9.5M | ~1960 estimated from puzzles | Same method, different puzzles |
| [chess-lm XS](https://huggingface.co/sinha/chess-lm) (move-list LLM) | 5.2M | ~1182 vs fixed-strength Stockfish | Similar scale, different settings |
| [Chessformer GAB-2.5M](https://arxiv.org/abs/2605.19091) | 2.5M | 61.5% DeepMind puzzles | Puzzles: yes |

Using the same "puzzle rating solved half the time" estimate as searchless-chess, Pawn lands
at roughly 1880–1960. We are not aware of a published searchless model under 1M parameters
that reports stronger results.

### Against Maia and small Lc0 networks

Head-to-head with no search on either side: every engine plays the top move of its policy head
(Lc0 at 1 node). 100 games per opponent from 50 distinct openings, each played with both colors.

| Opponent | Params | Pawn's score | W / D / L | Elo difference |
|---|---|---|---|---|
| [Maia-1900](https://github.com/CSSLab/maia-chess) | 0.87M | 91% | 86 / 10 / 4 | +402 |
| [Lc0 11258-64x6-se](https://github.com/dkappe/leela-chess-weights) | 4.6M | 87% | 78 / 18 / 4 | +330 |
| [Lc0 11258-96x8-se](https://github.com/dkappe/leela-chess-weights) | 5.6M | 75% | 59 / 32 / 9 | +191 |
| [Lc0 11258-128x10-se](https://github.com/dkappe/leela-chess-weights) | 7.3M | 57% | 37 / 40 / 23 | +49 |

Most of the Lc0 networks' parameters sit in one 3.8M fully connected policy layer; their
residual towers are 0.5M–3.1M. Maia predicts human moves at a target rating rather than the
best move, so it's the closest match in size but not in goal.

### Caveats

- **The Stockfish Elo is inflated.** Most draws are threefold repetitions in positions where
  *the model is losing* and limited-strength Stockfish fails to convert. The analysis is in
  [`results/matches.md`](results/matches.md). The number is useful for comparing our own models,
  not as a human rating.
- **No game history.** The model sees only the current position, so it can't detect
  repetitions or the fifty-move rule. An optional filter (`--avoid-repetition`) skips moves that
  repeat a position whenever the value head thinks it's winning.
- **Pawns always promote to a queen.** The move head scores from-square/to-square pairs, so
  under-promotions share a slot with queen promotion.

## Optional: Pawn with search

Everything above is searchless. As a separate mode, [`pawn/search.py`](pawn/search.py) adds
AlphaZero/Lc0-style tree search (PUCT): the move head proposes moves, the value head scores the
positions it reaches, and positions repeated in the game or along a search line count as draws.
Every number here is labelled by **nodes**, the number of positions the network evaluates per
move. The searchless model is 1 node. Full results are in [`results/search.md`](results/search.md).

| Nodes per move | DeepMind puzzles |
|---|---|
| 1 (no search) | 74.6% |
| 16 | 82.9% |
| 64 | 90.0% |
| 256 | 95.0% |

At equal search, both sides evaluating 256 nodes per move, against the same opponents and
openings as above (Lc0 starts every move with a fresh tree, as Pawn does):

| Opponent | Params | Pawn's score | W / D / L | Elo difference |
|---|---|---|---|---|
| Maia-1900 | 0.87M | 92.5% | 87 / 11 / 2 | +436 |
| Lc0 11258-64x6-se | 4.6M | 78.5% | 67 / 23 / 10 | +225 |
| Lc0 11258-96x8-se | 5.6M | 72% | 56 / 32 / 12 | +164 |
| Lc0 11258-128x10-se | 7.3M | 56.5% | 40 / 33 / 27 | +45 |

Against the largest of these, Lc0 128x10, at other node counts (both sides equal):

| Nodes per move | 1 | 64 | 128 | 256 | 1024 |
|---|---|---|---|---|---|
| Pawn's score | 59% | 37.5% | 47% | 56.5% | 58% |

Pawn keeps a steady edge with no search and from 256 nodes up, but falls behind at 64–128
nodes. The 1-, 64- and 128-node scores average two sets of 50 openings. Pawn's value head is
noticeably worse on the tactical positions search visits than on positions from real games
(value loss 0.58 against 0.53), and with few nodes the search can't explore enough to correct
it. Fine-tuning on 170K search positions labelled by Stockfish at depth 10 fixed the loss on
those positions but made play worse, so the released weights are unchanged.

Against fixed-strength Stockfish 19 at 2 s per move, 256 nodes scores 36.5% at UCI_Elo 3000
(4 / 65 / 31 over 100 games), an estimate of about 2900 on that scale, against about 2109 without
search. An earlier run gave Stockfish only 0.05 s per move, far below the 120s+1s time control
UCI_Elo is calibrated at, and overstated this as about 3060. Full-strength Stockfish 19 is rated
about 3650 on CCRL 40/15; UCI_Elo tops out at 3190. Most draws are repetitions, so treat the
estimate as rough. Details are in [`results/search.md`](results/search.md).

The search settings (`c_init` 0.8, first-play-urgency reduction 0.6, policy temperature 1.3) were
tuned on the first 1,000 puzzles with [`tune_search.py`](tune_search.py). The tuning moved the
256-node score against Lc0 128x10 from 42% to 57%.

```bash
uv run play.py weights/pawn-1m --search mcts --nodes 256 --levels 3000 --games 100 --movetime 2 --procs 12
uv run play.py weights/pawn-1m --search mcts --nodes 256 --lc0 maia-1900.pb.gz --lc0-nodes 256
```

Lc0/Maia matches need `brew install lc0` and the network files from the links above.

## Architecture

An encoder-only transformer over the 64 squares, always seen from the side to move.

- **Input:** one token per square (13 piece types, board mirrored when Black is to move),
  plus learned castling-rights and en-passant embeddings added to every token.
- **Body:** 8 pre-norm blocks, width 96, 4 heads, QK-norm, SwiGLU MLP.
- **Geometric Attention Bias (GAB)** from [Chessformer](https://arxiv.org/abs/2605.19091):
  each layer compresses the board into a small vector and uses it to mix a bank of 16 learned
  64×64 attention-bias templates, so attention can follow chess geometry (diagonals, knight
  jumps) that changes with the position. The template bank is shared across layers to fit the
  parameter budget.
- **Move head:** a bilinear from-square/to-square score, giving 4096 logits for about 6K
  parameters. Illegal moves are masked at inference.
- **Value head:** predicts the side to move's win probability. It's trained as an auxiliary
  loss and used by the repetition filter and the optional search.

Ablations, each trained on the same 2M positions:

| Config | Params | Puzzles | Best-move accuracy |
|---|---|---|---|
| Width 128, 5 layers, no GAB | 876K | 39.9% | 40.5% |
| Width 128, 5 layers, GAB | 998K | 50.6% | 44.3% |
| Width 96, 8 layers, GAB (final) | 942K | 52.3% | 45.2% |

## Training

- **Data:** the first 180M positions of the Lichess evaluation database, which stores
  Stockfish's top lines (up to 5) for each position. The move target is a soft distribution over
  those lines, weighted by win probability with temperature 0.02. The value target is the best
  line's win probability.
- **Optimizers:** [Muon](https://kellerjordan.github.io/posts/muon/) (lr 0.02) for the
  transformer's weight matrices; AdamW (lr 3e-3) for embeddings, norms and heads.
- **Schedule:** batch size 1024, one pass over the data, 500 warmup steps, constant learning
  rate, then linear decay over the final 25%. Loss = move cross-entropy + 0.5 × value loss.
- **Precision:** transformer blocks in bfloat16, embeddings and heads in float32. Move logits
  grow past 100, where bfloat16 can only represent whole numbers, so running the heads in
  bfloat16 quietly ruins training. The failed run is in
  [`results/train_60m_bf16_failed.jsonl`](results/train_60m_bf16_failed.jsonl).
- **Hardware:** a MacBook Pro (M4 Pro, 48GB) with [MLX](https://github.com/ml-explore/mlx),
  at about 5,000 positions per second, about 10 hours in total.

Going from 60M to 180M positions raised puzzle accuracy from 71.9% to 74.6% and gained about
36 Elo against Stockfish. Continuing from the final model on the next 70M positions of the
dump (re-warmed to a 10× lower learning rate, then decayed again) did not help: validation loss
went from 1.5086 to 1.5129 and puzzles from 74.6% to 74.2%. At this size, more data of the same
kind looks close to exhausted.

## Usage

Requires macOS on Apple silicon (MLX), [uv](https://docs.astral.sh/uv/), and for matches and
data prep, `stockfish` and `zstd` (`brew install stockfish zstd`).

**Play in the browser:**

```bash
uv run demo.py            # http://localhost:8000
```

**Self-hosted web client with game review** (any OS, including Intel Macs, or a phone):
besides the official demo at [d3xvn.com/pawn](https://d3xvn.com/pawn), `web/` holds a plain
JavaScript port of the model that runs entirely client-side from the same weights, so anyone can
serve it or build on it. There is a hosted copy at [play-pawn.com](https://play-pawn.com), or
serve the repo root with any static server:

```bash
python3 -m http.server 8000   # http://localhost:8000/web/
```

![Playing Pawn in the browser](assets/web-demo.png)

Play as White or Black (click or drag), take back, flip, or widen the board (`T`). Beginners
can give Pawn a handicap by removing some of its pieces (classic odds games). You can also
import a PGN (paste it, pick a file or drop it on the page) and step through the game: each
position shows Pawn's eval, an arrow for the move Pawn would play and whether the game followed
it, plus an eval graph over the whole game, and you can continue against Pawn from any position.

The port matches the MLX model's move on about 98% of positions; every disagreement is a
near-tie caused by MLX running the blocks in bfloat16. To re-check after changing the model
(needs `node`):

```bash
uv run web/parity.py
```

The eval shown beside the board comes from the value head. Pawn predicts a win probability,
not centipawns, but its value targets were built from Stockfish centipawns through Lichess's
curve `wp = 1 / (1 + exp(-0.00368208 * cp))`, so the page inverts that curve to show a pawn
score. Treat it as Pawn's opinion, not Stockfish's. Pieces are Colin M.L. Burnett's set (GPLv2+),
as used by Lichess and Wikipedia.

**Score puzzles:**

```bash
curl -L -o data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
uv run python -c "from pawn.engine import Engine, puzzle_accuracy; from pawn.model import load; print(puzzle_accuracy(Engine(load('weights/pawn-1m'))))"
```

**Play matches against Stockfish:**

```bash
uv run play.py weights/pawn-1m --levels 1600 1900 2200 --games 200 --avoid-repetition
```

**Reproduce training:**

```bash
mkdir -p data
curl -L -o data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
curl -s https://database.lichess.org/lichess_db_eval.jsonl.zst | zstd -dc | uv run prep.py   # ~15GB of shards
uv run train.py --name pawn1m_180m                                                           # ~10 hours on an M4 Pro
```

`prep.py` drops every position from the puzzle set before writing training data, and holds out
the first ~120K positions of the dump as a validation set.

## Repository layout

| Path | Contents |
|---|---|
| `pawn/board.py` | Board encoding, move indexing, centipawn-to-win-probability conversion |
| `pawn/model.py` | The model, plus saving and loading |
| `pawn/engine.py` | Batched move selection with legal-move masking; puzzle scoring |
| `prep.py` | Streams the Lichess dump into training shards |
| `train.py` | Training loop with validation and puzzle checkpoints |
| `pawn/search.py` | Optional tree search (PUCT) on top of the model |
| `play.py` | Matches against Stockfish or Lc0/Maia networks, with Elo estimation |
| `tune_search.py` | Grid search over search settings on the puzzles |
| `search_data.py` | Collects positions from Pawn's search and labels them with Stockfish |
| `demo.py`, `pawn/demo.html` | Browser demo |
| `weights/` | Final model (2MB) |
| `results/` | Training logs, ablations and match results |

## Acknowledgements

Built on ideas from [Grandmaster-Level Chess Without Search](https://arxiv.org/abs/2402.04494)
(Ruoss et al.), whose puzzle set we use for evaluation, and
[Chessformer](https://arxiv.org/abs/2605.19091) (Leela Chess Zero / Maia), whose Geometric
Attention Bias the model uses. Training data comes from the Lichess evaluation database (CC0).

## License

MIT
