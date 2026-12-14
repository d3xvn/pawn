"""Opening names by position, from the Lichess chess-openings dataset (CC0).

https://github.com/lichess-org/chess-openings (a.tsv to e.tsv at 48a8c0e733fa)
"""

from functools import cache
from pathlib import Path

import chess

from pawn.board import fen_key

TSV = Path(__file__).parent / "openings.tsv"


@cache
def _index() -> dict[str, tuple[str, str]]:
    """fen_key -> (eco, name); keyed by position, so transpositions match too."""
    out = {}
    for line in TSV.read_text(encoding="utf-8").splitlines()[1:]:
        eco, name, pgn = line.split("\t")
        board = chess.Board()
        for tok in pgn.split():
            if not tok.endswith("."):
                board.push_san(tok)
        out.setdefault(fen_key(board.fen()), (eco, name))
    return out


def opening(board: chess.Board) -> tuple[str, str] | None:
    """(eco, name) of the deepest named position reached in the game, or None."""
    idx = _index()
    board = board.copy()
    while True:
        if hit := idx.get(fen_key(board.fen())):
            return hit
        if not board.move_stack:
            return None
        board.pop()
