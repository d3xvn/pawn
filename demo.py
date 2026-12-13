"""Play against Pawn in the browser.

    uv run demo.py [checkpoint] [--port 8000]
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import chess

from pawn.engine import Engine
from pawn.model import count_params, load

PAGE = Path(__file__).parent / "pawn" / "demo.html"


def board_from(moves):
    board = chess.Board()
    for mv in moves:
        board.push_uci(mv)
    return board


def state(board: chess.Board, engine: Engine):
    _, val, _ = engine.logits([board])
    white_wp = float(val[0]) if board.turn == chess.WHITE else 1 - float(val[0])
    out = board.outcome(claim_draw=True)
    best = best_san = None
    if out is None and any(board.legal_moves):
        move = engine.best_moves([board])[0]
        best, best_san = move.uci(), board.san(move)
    return {
        "fen": board.fen(),
        "moves": [m.uci() for m in board.move_stack],
        "san": chess.Board().variation_san(board.move_stack) if board.move_stack else "",
        "legal": [m.uci() for m in board.legal_moves],
        "turn": "w" if board.turn == chess.WHITE else "b",
        "check": board.is_check(),
        "over": out is not None,
        "result": out.result() if out else None,
        "reason": out.termination.name.lower().replace("_", " ") if out else None,
        "white_win_prob": white_wp,
        "best": best,
        "best_san": best_san,
    }


def make_handler(engine: Engine, info: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, ctype="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self.send(200, json.dumps(info))
            else:
                self.send(404, "{}")

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            try:
                board = board_from(req.get("moves", []))
            except ValueError:
                self.send(400, json.dumps({"error": "illegal move list"}))
                return
            if self.path == "/api/play" and not board.is_game_over(claim_draw=True):
                board.push(engine.best_moves([board], avoid_repetition=True)[0])
            if self.path in ("/api/play", "/api/state"):
                self.send(200, json.dumps(state(board, engine)))
            else:
                self.send(404, "{}")

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default="weights/pawn-1m")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    model = load(args.checkpoint)
    engine = Engine(model)
    info = {"name": Path(args.checkpoint).name, "params": count_params(model)}
    print(f"Pawn ({info['params']:,} params) at http://localhost:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), make_handler(engine, info)).serve_forever()


if __name__ == "__main__":
    main()
