"""S5 permutation-group state-tracking dataset generator.

Think of 5 cups arranged in a row: initially (0, 1, 2, 3, 4).
Each input token is one of the 5! = 120 permutations in S5.
At every step t, the target token is the cumulative state after
applying ops[0], ops[1], ..., ops[t] in order.

Why S5?
S5 is non-solvable, so the cumulative composition (word problem) is
NC^1-complete. Fixed-depth standard Transformers and SSMs are limited
to TC^0 and fail to length-generalize on S5 (Merrill et al., ICML 2024).
"""

from __future__ import annotations

import itertools
import random
from typing import Sequence

Perm = tuple[int, ...]

IDENTITY: Perm = (0, 1, 2, 3, 4)
ALL_PERMS: tuple[Perm, ...] = tuple(itertools.permutations(range(5)))
PERM_TO_ID: dict[Perm, int] = {p: i for i, p in enumerate(ALL_PERMS)}
VOCAB_SIZE: int = len(ALL_PERMS)  # 120


def compose(state: Perm, op: Perm) -> Perm:
    """Apply permutation ``op`` to ``state``.

    Using tuple indexing: new_state[i] = state[op[i]].
    This is associative, has identity IDENTITY, and is non-commutative.
    """
    return tuple(state[i] for i in op)


def track_states(op_ids: Sequence[int]) -> list[int]:
    """Return cumulative state ID at every step for a sequence of op IDs."""
    state = IDENTITY
    states: list[int] = []
    for op_id in op_ids:
        state = compose(state, ALL_PERMS[op_id])
        states.append(PERM_TO_ID[state])
    return states


def make_example(length: int, rng: random.Random) -> tuple[list[int], list[int]]:
    """Sample one random (ops, cumulative_states) pair of the given length."""
    if length < 1:
        raise ValueError(f"length must be >= 1, got {length}")
    op_ids = [rng.randrange(VOCAB_SIZE) for _ in range(length)]
    return op_ids, track_states(op_ids)


def make_batch(
    batch_size: int,
    length: int,
    rng: random.Random,
) -> tuple[list[list[int]], list[list[int]]]:
    """Sample a batch of (ops, cumulative_states) pairs of fixed length."""
    xs: list[list[int]] = []
    ys: list[list[int]] = []
    for _ in range(batch_size):
        x, y = make_example(length, rng)
        xs.append(x)
        ys.append(y)
    return xs, ys
