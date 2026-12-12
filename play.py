"""Play Pawn against Stockfish at fixed UCI_Elo levels.

    uv run play.py weights/pawn-1m --levels 1600 1900 2200 --games 200 --avoid-repetition
    uv run play.py weights/pawn-1m --search mcts --nodes 256 --levels 3000 --movetime 2 --procs 12

Without --search, Pawn plays from its policy alone (one forward pass per move).
"""

import argparse
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import numpy as np

from pawn.engine import Engine
from pawn.model import load
from pawn.search import SearchEngine


def stockfish(level):
    sf = chess.engine.SimpleEngine.popen_uci("stockfish")
    sf.configure({"UCI_LimitStrength": True, "UCI_Elo": level, "Threads": 1, "Hash": 16})
    return sf


def lc0(weights):
    # Smart pruning off so every move uses the full node budget.
    e = chess.engine.SimpleEngine.popen_uci(["lc0", f"--weights={weights}", "--backend=blas"])
    e.configure({"Threads": 1, "SmartPruningFactor": 0})
    return e


def play_level(engine, level, games, movetime, open_plies, temp, seed, avoid_repetition, procs=None):
    return play_match(engine, lambda: stockfish(level), procs or games, games, chess.engine.Limit(time=movetime),
                      False, open_plies, temp, seed, avoid_repetition)


def make_openings(engine, pairs, plies, seed):
    """Distinct opening positions, sampled from the searchless policy at temperature 1."""
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    while len(out) < pairs:
        boards = [chess.Board() for _ in range(pairs)]
        for _ in range(plies):
            for b, mv in zip(boards, engine.best_moves(boards, 1.0, rng)):
                b.push(mv)
        for b in boards:
            if b.epd() not in seen and len(out) < pairs and not b.is_game_over():
                seen.add(b.epd())
                out.append(b)
    return out


def play_match(engine, make_opponent, procs, games, limit, fresh_tree, open_plies, temp, seed, avoid_repetition,
               openings=None):
    """Pawn against `procs` opponent processes shared across `games` games.

    fresh_tree sends ucinewgame before every opponent move, so Lc0 can't reuse its tree
    from the previous move and searches exactly like Pawn's MCTS does. With openings,
    game 2k and 2k+1 start from openings[k] with colors swapped.
    """
    rng = np.random.default_rng(seed)
    if hasattr(engine, "reset"):
        engine.reset()
    sfs = [make_opponent() for _ in range(procs)]
    if openings:
        boards = [openings[i // 2].copy() for i in range(games)]
        open_plies = 0
    else:
        boards = [chess.Board() for _ in range(games)]
    model_white = [i % 2 == 0 for i in range(games)]

    def opponent_moves(p, idx):
        return [sfs[p].play(boards[i], limit, game=object() if fresh_tree else i).move for i in idx]

    with ThreadPoolExecutor(min(procs, 16)) as pool:
        while True:
            live = [i for i, b in enumerate(boards) if not b.is_game_over(claim_draw=True) and b.ply() < 400]
            if not live:
                break
            mine = [i for i in live if (boards[i].turn == chess.WHITE) == model_white[i]]
            theirs = [i for i in live if i not in set(mine)]
            opening = [i for i in mine if boards[i].ply() < open_plies]
            rest = [i for i in mine if boards[i].ply() >= open_plies]
            for group, t in ((opening, temp), (rest, 0.0)):
                picks = engine.best_moves([boards[i] for i in group], t, rng, avoid_repetition)
                for i, mv in zip(group, picks):
                    boards[i].push(mv)
            groups = [(p, [i for i in theirs if i % procs == p]) for p in range(procs)]
            for (_, idx), moves in zip(groups, pool.map(lambda g: opponent_moves(*g), groups)):
                for i, mv in zip(idx, moves):
                    boards[i].push(mv)
    for sf in sfs:
        sf.quit()
    w = d = l = 0
    draws = Counter()
    for b, white in zip(boards, model_white):
        out = b.outcome(claim_draw=True)
        if out is None or out.winner is None:
            d += 1
            draws[out.termination.name.lower() if out else "move_cap"] += 1
        elif out.winner == (chess.WHITE if white else chess.BLACK):
            w += 1
        else:
            l += 1
    score = (w + 0.5 * d) / games
    return w, d, l, score, draws, list(zip(boards, model_white))


def mle_elo(results):
    """Maximum-likelihood rating given (opponent_elo, score, games) triples."""
    best, best_ll = None, -1e18
    for r in range(600, 3400):
        ll = 0.0
        for opp, s, n in results:
            p = 1 / (1 + 10 ** ((opp - r) / 400))
            ll += n * (s * math.log(p) + (1 - s) * math.log(1 - p))
        if ll > best_ll:
            best, best_ll = r, ll
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--levels", type=int, nargs="+", default=[1320, 1600, 1900, 2200])
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--movetime", type=float, default=0.05)
    ap.add_argument("--open-plies", type=int, default=8, help="plies sampled with temperature for variety")
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--avoid-repetition", action="store_true")
    ap.add_argument("--search", choices=["none", "value1", "mcts"], default="none")
    ap.add_argument("--nodes", type=int, default=256, help="mcts positions evaluated per move")
    ap.add_argument("--draw-score", type=float, default=0.0, help="value of a draw to Pawn's search (<0 avoids draws)")
    ap.add_argument("--reuse-tree", action="store_true", help="keep Pawn's search tree between moves")
    ap.add_argument("--c-init", type=float, default=0.8)
    ap.add_argument("--fpu", type=float, default=0.6)
    ap.add_argument("--policy-temp", type=float, default=1.3)
    ap.add_argument("--lc0", nargs="+", help="play Lc0 with these weight files instead of Stockfish")
    ap.add_argument("--lc0-nodes", type=int, default=1, help="Lc0 nodes per move (1 = policy only)")
    ap.add_argument("--procs", type=int, help="opponent processes; keep at or below the core count for "
                    "longer movetimes (default: 8 for Lc0, one per game for Stockfish)")
    ap.add_argument("--openings-seed", type=int, default=1234)
    args = ap.parse_args()

    model = load(args.checkpoint)
    if args.search == "none":
        engine = Engine(model)
    else:
        engine = SearchEngine(model, args.search, nodes=args.nodes, draw_score=args.draw_score,
                              reuse_tree=args.reuse_tree, c_init=args.c_init, fpu_reduction=args.fpu,
                              policy_temp=args.policy_temp)
    if args.search == "mcts":
        print(f"search=mcts nodes={args.nodes} c_init={args.c_init} fpu={args.fpu} policy_temp={args.policy_temp} "
              f"draw_score={args.draw_score} reuse_tree={args.reuse_tree}", flush=True)
    else:
        print(f"search={args.search}", flush=True)
    if args.lc0:
        # Lc0 is deterministic, so games need distinct starts to be independent samples.
        openings = make_openings(Engine(model), (args.games + 1) // 2, args.open_plies, seed=args.openings_seed)
        for k, weights in enumerate(args.lc0):
            w, d, l, s, draws, _ = play_match(
                engine, lambda: lc0(weights), args.procs or 8, args.games, chess.engine.Limit(nodes=args.lc0_nodes),
                True, args.open_plies, args.temp, k, args.avoid_repetition, openings,
            )
            diff = 400 * math.log10(max(s, 1e-3) / max(1 - s, 1e-3))
            print(f"vs {os.path.basename(weights)} @ {args.lc0_nodes} nodes: +{w} ={d} -{l}  score {s:.3f}  "
                  f"Elo diff {diff:+.0f}  draws {dict(draws)}", flush=True)
        return
    results = []
    for k, level in enumerate(args.levels):
        w, d, l, s, draws, _ = play_level(
            engine, level, args.games, args.movetime, args.open_plies, args.temp, k, args.avoid_repetition, args.procs
        )
        perf = level + 400 * math.log10(max(s, 1e-3) / max(1 - s, 1e-3))
        print(f"vs SF {level}: +{w} ={d} -{l}  score {s:.3f}  perf {perf:.0f}  draws {dict(draws)}", flush=True)
        results.append((level, s, args.games))
    print(f"estimated Elo (Stockfish UCI_Elo scale): {mle_elo(results)}")


if __name__ == "__main__":
    main()
