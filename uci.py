"""UCI front-end for chess GUIs. No search: every `go` returns the policy's top move at once, so time
controls, depth and `searchmoves` are ignored.

    uv run uci.py [checkpoint]
"""

import argparse
import math
import sys
from pathlib import Path

import chess

from pawn.board import cp_to_wp
from pawn.engine import Engine
from pawn.model import load

MAX_CP = 2000  # the value head saturates; clamp so the inverted score stays finite


def wp_to_cp(wp: float) -> int:
    """Inverse of cp_to_wp, clamped to +/-MAX_CP."""
    wp = min(max(wp, cp_to_wp(-MAX_CP)), cp_to_wp(MAX_CP))
    return round(math.log(wp / (1 - wp)) / 0.00368208)


def parse_position(args: list[str]) -> chess.Board:
    moves = args.index("moves") if "moves" in args else len(args)
    board = chess.Board() if args[0] == "startpos" else chess.Board(" ".join(args[1:moves]))
    for mv in args[moves + 1 :]:
        board.push_uci(mv)
    return board


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default=str(Path(__file__).parent / "weights" / "pawn-1m"))
    args = ap.parse_args()
    engine = Engine(load(args.checkpoint))
    board = chess.Board()
    opts = {"avoidrepetition": True, "uci_showwdl": False}
    pending = None

    def send(line):
        print(line, flush=True)

    for line in sys.stdin:
        cmd, *rest = line.split() or [""]
        if cmd == "uci":
            send("id name Pawn")
            send("id author Deven Joshi")
            send("option name AvoidRepetition type check default true")
            send("option name UCI_ShowWDL type check default false")
            send("uciok")
        elif cmd == "isready":
            send("readyok")
        elif cmd == "ucinewgame":
            board = chess.Board()
        elif cmd == "setoption" and "name" in rest and "value" in rest:
            name = " ".join(rest[rest.index("name") + 1 : rest.index("value")]).lower()
            if name in opts:
                opts[name] = rest[-1].lower() == "true"
        elif cmd == "position" and rest:
            try:
                board = parse_position(rest)
            except ValueError:  # illegal FEN or move: keep the last good position
                pass
        elif cmd == "go":
            mv = "0000"
            if any(board.legal_moves):
                _, val, _ = engine.logits([board])
                wp = float(val[0])  # side to move's win probability
                mv = engine.best_moves([board], avoid_repetition=opts["avoidrepetition"])[0].uci()
                # The value head predicts a single expected score, not separate draw odds, so WDL has d=0.
                w = round(1000 * wp)
                wdl = f" wdl {w} 0 {1000 - w}" if opts["uci_showwdl"] else ""
                send(f"info depth 1 score cp {wp_to_cp(wp)}{wdl} pv {mv}")
            if "infinite" in rest:
                pending = mv  # under "go infinite" the bestmove must wait for "stop"
            else:
                send(f"bestmove {mv}")
        elif cmd == "stop" and pending:
            send(f"bestmove {pending}")
            pending = None
        elif cmd == "quit":
            break


if __name__ == "__main__":
    main()
