"""Optional search on top of the searchless model.

Two strategies, both drop-in replacements for Engine.best_moves:

- value1: evaluate every legal move's resulting position with the value head
  and play the best one (one forward pass per legal move, batched).
- mcts: AlphaZero/Lc0-style PUCT tree search. The policy head gives move
  priors, the value head scores leaves. A position repeated along the game or
  search path is scored as a draw, so the tree sees history the model can't.

Searches for many boards run in lockstep so every forward pass is one batch.
"""

import math

import chess
import numpy as np

from pawn.engine import Engine, legal_moves


def _terminal_value(board: chess.Board, draw: float = 0.0):
    """Value for the side to move if the game is over at this node, else None.

    draw is what a draw is worth to the side to move."""
    if board.is_checkmate():
        return -1.0
    if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100:
        return draw
    if board.is_repetition(2):
        return draw
    return None


class Node:
    __slots__ = ("prior", "n", "w", "moves", "children", "terminal", "pending")

    def __init__(self, prior: float):
        self.prior = prior
        self.n = 0
        self.w = 0.0  # summed value from the perspective of the player who moved into this node
        self.moves = None  # list[chess.Move] once expanded
        self.children = None  # list[Node] once expanded
        self.terminal = None
        self.pending = False


class SearchEngine:
    def __init__(
        self,
        model,
        strategy: str = "mcts",
        nodes: int = 100,
        leaf_batch: int = 8,
        c_init: float = 0.8,
        c_base: float = 19652.0,
        fpu_reduction: float = 0.6,
        policy_temp: float = 1.3,
        draw_score: float = 0.0,
        reuse_tree: bool = False,
        value_temp: float = 1.0,
        batch: int = 1024,
    ):
        """draw_score: what a draw is worth to the searching side, in [-1, 1]. Below zero
        (contempt) steers away from repetitions and other draws when not losing.

        reuse_tree: keep the subtree for the position reached after our move and the
        reply, so the next search starts from its visits. Each move still adds `nodes`
        new visits.

        value_temp divides the value head's logit: above 1 makes its win probabilities
        less confident, below 1 more confident."""
        assert strategy in ("value1", "mcts")
        self.net = Engine(model, batch=batch)
        self.strategy = strategy
        self.nodes = nodes
        self.leaf_batch = leaf_batch
        self.c_init = c_init
        self.c_base = c_base
        self.fpu_reduction = fpu_reduction
        self.policy_temp = policy_temp
        self.draw_score = draw_score
        self.reuse_tree = reuse_tree
        self.value_temp = value_temp
        self.record = None  # set to a list to collect the FEN of every position the search evaluates
        self._trees = {}  # id(board) -> (move stack at search time, root)

    def _evaluate(self, boards):
        pol, val, flips = self.net.logits(boards)
        if self.value_temp != 1.0:
            p = np.clip(val, 1e-6, 1 - 1e-6)
            val = 1 / (1 + np.exp(-np.log(p / (1 - p)) / self.value_temp))
        return pol, val, flips

    def reset(self):
        self._trees.clear()

    def best_moves(self, boards, temperature=0.0, rng=None, avoid_repetition=False):
        if not boards:
            return []
        if self.strategy == "value1":
            return self._value1(boards)
        roots = self._mcts(boards)
        out = []
        for b, root in zip(boards, roots):
            visits = np.array([c.n for c in root.children], dtype=np.float64)
            if temperature > 0:
                p = visits ** (1 / temperature)
                k = (rng or np.random).choice(len(visits), p=p / p.sum())
            else:
                q = np.array([c.w / c.n if c.n else -2.0 for c in root.children])
                k = int(np.lexsort((q, visits))[-1])
            out.append(root.moves[k])
            if self.reuse_tree:
                self._trees[id(b)] = (list(b.move_stack), root)
        return out

    def _reused_root(self, board):
        """The stored subtree for this board's current position, if the game continued from it."""
        entry = self._trees.pop(id(board), None)
        if entry is None:
            return None
        stack, node = entry
        if board.move_stack[: len(stack)] != stack:
            return None
        for mv in board.move_stack[len(stack):]:
            if node.children is None or mv not in node.moves:
                return None
            node = node.children[node.moves.index(mv)]
        if node.children is None or node.terminal is not None or node.n == 0:
            return None
        return node

    # ---- one-ply value search ------------------------------------------------

    def _value1(self, boards):
        children, owners, fixed = [], [], []
        cand = []
        for bi, b in enumerate(boards):
            moves = [mv for _, mv in legal_moves(b, b.turn == chess.BLACK)]
            cand.append(moves)
            scores = [None] * len(moves)
            for mi, mv in enumerate(moves):
                b.push(mv)
                t = _terminal_value(b, -self.draw_score)
                if t is None:
                    children.append(b.copy(stack=False))
                    owners.append((bi, mi))
                else:
                    scores[mi] = -t
                b.pop()
            fixed.append(scores)
        if children:
            _, val, _ = self._evaluate(children)
            for (bi, mi), v in zip(owners, val):
                fixed[bi][mi] = -(2.0 * float(v) - 1.0)
        return [moves[int(np.argmax(s))] for moves, s in zip(cand, fixed)]

    # ---- PUCT tree search ----------------------------------------------------

    def _expand(self, node, board, logits, value_stm, flip):
        legal = legal_moves(board, flip)
        node.moves = [mv for _, mv in legal]
        z = logits[[i for i, _ in legal]] / self.policy_temp
        p = np.exp(z - z.max())
        p /= p.sum()
        node.children = [Node(float(x)) for x in p]
        return value_stm

    def _select_child(self, node, is_root, root_value):
        c = math.log((1 + node.n + self.c_base) / self.c_base) + self.c_init
        sqrt_n = math.sqrt(max(node.n, 1))
        if is_root:
            parent_q = root_value
        else:
            parent_q = -node.w / node.n if node.n else 0.0
        visited_policy = sum(ch.prior for ch in node.children if ch.n > 0)
        fpu = parent_q - self.fpu_reduction * math.sqrt(visited_policy)
        best, best_score = 0, -1e9
        for i, ch in enumerate(node.children):
            q = ch.w / ch.n if ch.n else fpu
            s = q + c * ch.prior * sqrt_n / (1 + ch.n)
            if s > best_score:
                best, best_score = i, s
        return best

    def _mcts(self, boards):
        roots = [self._reused_root(b) if self.reuse_tree else None for b in boards]
        root_values = [0.0] * len(boards)
        fresh = [i for i, r in enumerate(roots) if r is None]
        for i, r in enumerate(roots):
            if r is not None:
                root_values[i] = -r.w / r.n
        if fresh:
            pol, val, flips = self._evaluate([boards[i] for i in fresh])
            for j, i in enumerate(fresh):
                roots[i] = Node(1.0)
                root_values[i] = 2.0 * float(val[j]) - 1.0
                self._expand(roots[i], boards[i], pol[j], root_values[i], flips[j])
                roots[i].n = 1
        is_fresh = set(fresh)
        targets = [r.n + self.nodes - (1 if i in is_fresh else 0) for i, r in enumerate(roots)]
        root_turns = [b.turn for b in boards]

        while True:
            active = [i for i, r in enumerate(roots) if r.n < targets[i] and len(r.children) > 1]
            if not active:
                break
            leaves = []  # (tree index, path, leaf node, board copy at leaf)
            for i in active:
                b = boards[i]
                for _ in range(min(self.leaf_batch, targets[i] - roots[i].n)):
                    node, path, depth = roots[i], [roots[i]], 0
                    while node.children is not None and node.terminal is None:
                        k = self._select_child(node, depth == 0, root_values[i])
                        b.push(node.moves[k])
                        node = node.children[k]
                        path.append(node)
                        depth += 1
                    if node.pending:
                        for _ in range(depth):
                            b.pop()
                        break
                    if node.terminal is None and node.children is None:
                        draw = self.draw_score if b.turn == root_turns[i] else -self.draw_score
                        t = _terminal_value(b, draw)
                        if t is not None:
                            node.terminal = t
                    if node.terminal is not None:
                        self._backup(path, node.terminal)
                    else:
                        node.pending = True
                        for p in path[1:]:
                            p.n += 1
                            p.w -= 1.0
                        leaves.append((i, path, node, b.copy(stack=False)))
                    for _ in range(depth):
                        b.pop()
            if not leaves:
                continue
            if self.record is not None:
                self.record.extend(x[3].fen() for x in leaves)
            pol, val, flips = self._evaluate([x[3] for x in leaves])
            for (i, path, node, lb), lg, v, fl in zip(leaves, pol, val, flips):
                for p in path[1:]:
                    p.n -= 1
                    p.w += 1.0
                node.pending = False
                v_stm = self._expand(node, lb, lg, 2.0 * float(v) - 1.0, fl)
                self._backup(path, v_stm)
        return roots

    @staticmethod
    def _backup(path, value_stm_at_leaf):
        """value_stm_at_leaf is from the leaf's side-to-move perspective."""
        v = -value_stm_at_leaf
        for node in reversed(path):
            node.n += 1
            node.w += v
            v = -v
