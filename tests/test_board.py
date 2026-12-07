import unittest

import numpy as np

from pawn.board import (
    cp_to_wp,
    encode_fen,
    fen_key,
    idx_to_squares,
    pv_wp_white,
    uci_to_idx,
)

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
EMPTY = "8/8/8/8/8/8/8/8 w - - 0 1"


class TestEncodeFen(unittest.TestCase):
    def test_start_position_white_to_move(self):
        board, castle, ep, flip = encode_fen(START)
        self.assertEqual(board.shape, (64,))
        self.assertEqual(board.dtype, np.uint8)
        self.assertEqual(int(np.count_nonzero(board)), 32)
        self.assertFalse(flip)
        self.assertEqual(board[0], 4)  # a1, own rook
        self.assertEqual(board[4], 6)  # e1, own king
        self.assertEqual(board[8], 1)  # a2, own pawn
        self.assertEqual(board[56], 10)  # a8, opposing rook
        self.assertEqual(board[60], 12)  # e8, opposing king
        self.assertEqual(int(castle), 15)
        self.assertEqual(ep, 0)

    def test_start_position_black_to_move_is_mirrored(self):
        board, castle, ep, flip = encode_fen(START.replace(" w ", " b "))
        self.assertTrue(flip)
        self.assertEqual(int(np.count_nonzero(board)), 32)
        self.assertEqual(board[0], 4)  # a8 rook, mirrored to a1, now own
        self.assertEqual(board[56], 10)  # a1 rook, mirrored to a8, now opposing
        self.assertEqual(board[4], 6)  # e8 king, mirrored to e1, now own
        self.assertEqual(int(castle), 15)
        self.assertEqual(ep, 0)

    def test_empty_board(self):
        board, castle, ep, _ = encode_fen(EMPTY)
        self.assertEqual(int(np.count_nonzero(board)), 0)
        self.assertEqual(int(castle), 0)
        self.assertEqual(ep, 0)

    def test_castling_bits_are_relative_to_side_to_move(self):
        self.assertEqual(int(encode_fen("8/8/8/8/8/8/8/8 w K - 0 1")[1]), 1)
        self.assertEqual(int(encode_fen("8/8/8/8/8/8/8/8 w q - 0 1")[1]), 8)
        self.assertEqual(int(encode_fen("8/8/8/8/8/8/8/8 b kq - 0 1")[1]), 3)
        self.assertEqual(int(encode_fen("8/8/8/8/8/8/8/8 b KQ - 0 1")[1]), 12)

    def test_en_passant_file(self):
        self.assertEqual(encode_fen("8/8/8/8/8/8/8/8 w - a3 0 1")[2], 1)
        self.assertEqual(encode_fen("8/8/8/8/8/8/8/8 w - e3 0 1")[2], 5)
        self.assertEqual(encode_fen("8/8/8/8/8/8/8/8 b - h6 0 1")[2], 8)


class TestMovesAndScores(unittest.TestCase):
    def test_uci_index_round_trip(self):
        for uci in ("a1a2", "e2e4", "g1f3", "h8h7"):
            for flip in (False, True):
                idx = uci_to_idx(uci, flip)
                from_sq, to_sq = idx_to_squares(idx, flip)
                unpacked = (
                    chr(97 + from_sq % 8)
                    + str(from_sq // 8 + 1)
                    + chr(97 + to_sq % 8)
                    + str(to_sq // 8 + 1)
                )
                self.assertEqual(unpacked, uci)

    def test_cp_to_wp(self):
        self.assertEqual(cp_to_wp(0), 0.5)
        self.assertLess(cp_to_wp(-200), cp_to_wp(0))
        self.assertLess(cp_to_wp(0), cp_to_wp(200))
        self.assertAlmostEqual(cp_to_wp(150) + cp_to_wp(-150), 1.0)

    def test_pv_wp_white(self):
        self.assertEqual(pv_wp_white({"mate": 3}), 1.0)
        self.assertEqual(pv_wp_white({"mate": -2}), 0.0)
        self.assertEqual(pv_wp_white({"cp": 0}), 0.5)


class TestFenKey(unittest.TestCase):
    def test_keeps_first_four_fields(self):
        self.assertEqual(
            fen_key(START),
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
        )


if __name__ == "__main__":
    unittest.main()
