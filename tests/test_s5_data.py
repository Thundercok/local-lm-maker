import random

import pytest

from s5 import ALL_PERMS, IDENTITY, PERM_TO_ID, VOCAB_SIZE, compose, make_batch, make_example


def test_group_size_and_bijection():
    assert VOCAB_SIZE == 120
    assert len(ALL_PERMS) == 120
    assert len(PERM_TO_ID) == 120
    assert PERM_TO_ID[IDENTITY] == 0


def test_identity_and_closure():
    for p in ALL_PERMS:
        assert compose(p, IDENTITY) == p
        assert compose(IDENTITY, p) == p
        assert compose(p, p) in PERM_TO_ID


def test_associativity_and_non_commutativity():
    rng = random.Random(0)
    samples = [rng.choice(ALL_PERMS) for _ in range(30)]
    for i in range(0, len(samples), 3):
        a, b, c = samples[i], samples[i + 1], samples[i + 2]
        assert compose(compose(a, b), c) == compose(a, compose(b, c))

    # Concrete non-commuting pair in S5
    swap01 = (1, 0, 2, 3, 4)
    swap12 = (0, 2, 1, 3, 4)
    assert compose(swap01, swap12) != compose(swap12, swap01)


def test_every_element_has_inverse():
    for p in ALL_PERMS:
        inv = tuple(p.index(i) for i in range(5))
        assert compose(p, inv) == IDENTITY
        assert compose(inv, p) == IDENTITY


def test_make_example_and_batch():
    rng = random.Random(42)
    ops, states = make_example(8, rng)
    assert len(ops) == 8
    assert len(states) == 8
    assert all(0 <= t < VOCAB_SIZE for t in ops + states)

    xs, ys = make_batch(4, 6, rng)
    assert len(xs) == 4 and len(ys) == 4
    assert all(len(x) == 6 and len(y) == 6 for x, y in zip(xs, ys))


def test_invalid_length_raises():
    with pytest.raises(ValueError):
        make_example(0, random.Random(0))
