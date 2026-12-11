"""Grid-search MCTS settings on the DeepMind puzzles.

    uv run tune_search.py weights/pawn-1m --nodes 64 --limit 1000

Prints puzzle accuracy for every combination, best first. Puzzles are a fast proxy;
confirm the winners with play.py before trusting them.
"""

import argparse
import itertools
import time

from pawn.engine import puzzle_accuracy
from pawn.model import load
from pawn.search import SearchEngine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--nodes", type=int, default=64)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--c-init", type=float, nargs="+", default=[0.8, 1.25, 2.0, 3.0])
    ap.add_argument("--fpu", type=float, nargs="+", default=[0.0, 0.3, 0.6])
    ap.add_argument("--policy-temp", type=float, nargs="+", default=[1.0, 1.3])
    args = ap.parse_args()

    model = load(args.checkpoint)
    results = []
    for c, fpu, pt in itertools.product(args.c_init, args.fpu, args.policy_temp):
        eng = SearchEngine(model, "mcts", nodes=args.nodes, c_init=c, fpu_reduction=fpu, policy_temp=pt)
        t = time.time()
        acc = puzzle_accuracy(eng, limit=args.limit)
        acc = acc[0] if isinstance(acc, tuple) else acc
        results.append((acc, c, fpu, pt))
        print(f"c_init={c:<5} fpu={fpu:<4} policy_temp={pt:<4} puzzles={acc:.3f}  ({time.time() - t:.0f}s)", flush=True)
    print("\nbest first:")
    for acc, c, fpu, pt in sorted(results, reverse=True)[:5]:
        print(f"  {acc:.3f}  c_init={c} fpu={fpu} policy_temp={pt}")


if __name__ == "__main__":
    main()
