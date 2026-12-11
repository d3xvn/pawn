"""Training data from the positions Pawn's search visits, labelled by Stockfish.

The Lichess dump holds positions from real games; search mostly evaluates positions
mid-tactic (pieces hanging, captures half done) that the dump rarely contains.

    uv run search_data.py collect weights/pawn-1m --games 400 --out data/search/fens.txt
    uv run search_data.py label data/search/fens.txt --positions 1000000 --out data/search/evals.jsonl
    uv run prep.py --out data/search --no-val --max 1000000 < data/search/evals.jsonl

`label` writes the Lichess eval-dump format, so prep.py builds the shards as usual.
"""

import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor

import chess
import chess.engine

from pawn.engine import Engine
from pawn.model import load
from pawn.search import SearchEngine


def collect(args):
    from play import make_openings

    model = load(args.checkpoint)
    eng = SearchEngine(model, "mcts", nodes=args.nodes)
    eng.record = []
    seen = set()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for r in range(0, args.games, args.batch):
            boards = make_openings(Engine(model), min(args.batch, args.games - r), args.open_plies, seed=1000 + r)
            while True:
                live = [b for b in boards if not b.is_game_over(claim_draw=True) and b.ply() < 300]
                if not live:
                    break
                for b, mv in zip(live, eng.best_moves(live)):
                    b.push(mv)
                for fen in eng.record:
                    key = " ".join(fen.split()[:4])
                    if key not in seen:
                        seen.add(key)
                        f.write(fen + "\n")
                eng.record.clear()
            print(f"games {r + len(boards)}/{args.games}: {len(seen):,} distinct positions", flush=True)


def _label_chunk(job):
    fens, depth = job
    sf = chess.engine.SimpleEngine.popen_uci("stockfish")
    sf.configure({"Threads": 1, "Hash": 32})
    out = []
    for fen in fens:
        board = chess.Board(fen)
        if board.is_game_over():
            continue
        infos = sf.analyse(board, chess.engine.Limit(depth=depth), multipv=5)
        pvs = []
        for info in infos:
            if "pv" not in info or not info["pv"]:
                continue
            score = info["score"].white()
            pv = {"line": " ".join(m.uci() for m in info["pv"][:10])}
            if score.is_mate():
                pv["mate"] = score.mate()
            else:
                pv["cp"] = score.score()
            pvs.append(pv)
        if pvs:
            out.append(json.dumps({"fen": " ".join(fen.split()[:4]), "evals": [{"pvs": pvs, "depth": depth}]}))
    sf.quit()
    return out


def label(args):
    with open(args.fens) as f:
        fens = [line.strip() for line in f if line.strip()]
    random.Random(0).shuffle(fens)
    fens = fens[: args.positions]
    jobs = [(fens[i : i + 500], args.depth) for i in range(0, len(fens), 500)]
    done = 0
    with open(args.out, "w") as f, ProcessPoolExecutor(args.procs) as pool:
        for lines in pool.map(_label_chunk, jobs):
            f.write("\n".join(lines) + "\n")
            done += len(lines)
            if done // 20000 != (done - len(lines)) // 20000:
                print(f"labelled {done:,}/{len(fens):,}", flush=True)
    print(f"done: {done:,} positions", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("checkpoint")
    c.add_argument("--games", type=int, default=400)
    c.add_argument("--batch", type=int, default=100, help="games played in lockstep")
    c.add_argument("--nodes", type=int, default=256)
    c.add_argument("--open-plies", type=int, default=8)
    c.add_argument("--out", default="data/search/fens.txt")
    l = sub.add_parser("label")
    l.add_argument("fens")
    l.add_argument("--positions", type=int, default=1_000_000)
    l.add_argument("--depth", type=int, default=12)
    l.add_argument("--procs", type=int, default=os.cpu_count() - 2)
    l.add_argument("--out", default="data/search/evals.jsonl")
    args = ap.parse_args()
    collect(args) if args.cmd == "collect" else label(args)


if __name__ == "__main__":
    main()
