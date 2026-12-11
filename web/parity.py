"""Check that the JavaScript port (web/pawn-model.js) picks the same moves as the MLX model.

    uv run web/parity.py [checkpoint] [--games 12] [--seed 0]

Plays a few games with the MLX engine (sampling at temperature 0.8 for variety), then runs
every position through the JS model with Node and compares the best legal move. Requires
`node` on the PATH. Small disagreements are expected on near-ties: MLX runs the transformer
blocks in bfloat16, the JS port in float32.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import chess
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pawn.engine import Engine, legal_moves  # noqa: E402
from pawn.model import load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default="weights/pawn-1m")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    engine = Engine(load(str(ROOT / args.checkpoint)))
    rng = np.random.default_rng(args.seed)
    boards = []
    for _ in range(args.games):
        b = chess.Board()
        while not b.is_game_over() and len(b.move_stack) < 80:
            boards.append(b.copy(stack=False))
            b.push(engine.best_moves([b], temperature=0.8, rng=rng)[0])

    pol, val, flips = engine.logits(boards)
    ref = []
    for b, p, v, flip in zip(boards, pol, val, flips):
        legal = [i for i, _ in legal_moves(b, flip)]
        ref.append({
            "fen": b.fen(),
            "legal": legal,
            "best": legal[int(np.argmax(p[legal]))],
            "value": float(v),
            "logits": [float(p[i]) for i in legal],
        })

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(ref, f)
    out = subprocess.run(
        ["node", str(ROOT / "web" / "parity.js"), str(ROOT / args.checkpoint), f.name],
        check=True, capture_output=True, text=True,
    ).stdout
    Path(f.name).unlink()
    print(out, end="")


if __name__ == "__main__":
    main()
