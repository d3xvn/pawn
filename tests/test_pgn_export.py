import io
import unittest

import chess
import chess.pgn

from pawn.pgn import write_games


class MatchExportTests(unittest.TestCase):
    def test_multiple_games_can_be_read_back(self):
        mate = chess.Board()
        for san in ["f3", "e5", "g4", "Qh4#"]:
            mate.push_san(san)
        capped = chess.Board()
        capped.push_san("e4")
        stream = io.StringIO()
        write_games(stream, [(mate, False), (capped, True)], level=1600)
        stream.seek(0)
        first = chess.pgn.read_game(stream)
        self.assertEqual((first.headers["Black"], first.headers["WhiteElo"]), ("Pawn", "1600"))
        self.assertEqual(first.headers["Result"], "0-1")
        self.assertEqual(list(first.mainline_moves()), mate.move_stack)
        second = chess.pgn.read_game(stream)
        self.assertEqual((second.headers["White"], second.headers["Round"]), ("Pawn", "2"))
        self.assertEqual(second.headers["Result"], "1/2-1/2")
        self.assertEqual(second.headers["Termination"], "adjudication")
        self.assertEqual(list(second.mainline_moves()), capped.move_stack)
        self.assertIsNone(chess.pgn.read_game(stream))

    def test_claimable_repetition_is_not_reported_as_a_ply_cap(self):
        board = chess.Board()
        for san in ["Nf3", "Nf6", "Ng1", "Ng8"] * 2:
            board.push_san(san)
        stream = io.StringIO()
        write_games(stream, [(board, True)], level=1400)
        stream.seek(0)
        game = chess.pgn.read_game(stream)
        self.assertEqual(game.headers["Result"], "1/2-1/2")
        self.assertNotEqual(game.headers.get("Termination"), "adjudication")
