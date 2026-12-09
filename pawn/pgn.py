"""Export completed evaluation games without importing the model runtime."""

import chess.pgn


def write_games(stream, games, level):
    """Write one PGN per (board, pawn_is_white), in match order."""
    for number, (board, pawn_is_white) in enumerate(games, 1):
        game = chess.pgn.Game.from_board(board)
        game.headers.update({
            "Event": f"Pawn vs Stockfish (UCI_Elo {level})",
            "Round": str(number),
            "White": "Pawn" if pawn_is_white else "Stockfish",
            "Black": "Stockfish" if pawn_is_white else "Pawn",
            "BlackElo" if pawn_is_white else "WhiteElo": str(level),
        })
        # Use the same rules as play_level, including claimable draws and the ply cap.
        outcome = board.outcome(claim_draw=True)
        game.headers["Result"] = outcome.result() if outcome else "1/2-1/2"
        if outcome is None:
            game.headers["Termination"] = "adjudication"
        print(game, file=stream, end="\n\n")
