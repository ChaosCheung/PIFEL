"""Small correctness checks for the reference implementation. No data or network needed."""

import hashlib

import benchlib as fl
import numpy as np
from roundbench import (
    adm,
    base,
    check_adm,
    check_shr,
    enc,
    eval_seeds,
    h,
    mul,
    p,
    pack,
    pivots,
    project,
    prove,
    rnd,
    sample,
    ser,
    shr,
    state_digest,
    sub,
    verify,
)


def check_state():
    import struct

    sid = bytes(range(32))
    beta = 7
    total = [-1, 2, 0]
    w = [0.25, -0.5, 1.0]
    beacon = bytes(reversed(sid))

    # Construct the public input independently, including the signed field encoding.
    def encode(x):
        return (x % p).to_bytes(32, "little")

    payload = sid + encode(beta) + b"".join(encode(x) for x in total) + struct.pack("<3d", *w)
    state = state_digest(sid, beta, total, w)
    assert state == hashlib.sha256(b"st" + payload).digest()
    for args in [
        (beacon, beta, total, w),
        (sid, beta + 1, total, w),
        (sid, beta, [1, 2, 0], w),
        (sid, beta, total, [0.25, 0, 1.0]),
    ]:
        assert state_digest(*args) != state
    expected = tuple(
        int.from_bytes(hashlib.sha256(tag + sid + state + beacon).digest(), "big")
        for tag in (b"mat", b"val")
    )
    assert eval_seeds(sid, state, beacon) == expected
    # Two fresh encryptions of the same sum yield the same evaluator inputs.
    Y = base(rnd())
    records = []
    for _ in range(2):
        coins = [rnd() for _ in total]
        ct = [enc(Y, m, r) for m, r in zip(total, coins)]
        rd = h(b"roster", pack(ct))
        assert [sub(c[1], mul(r, Y)) for c, r in zip(ct, coins)] == [base(m) for m in total]
        records.append((rd, eval_seeds(sid, state_digest(sid, beta, total, w), beacon)))
    assert records[0][0] != records[1][0] and records[0][1] == records[1][1]


def run():
    check_state()
    for k, d in [(8, 19), (8, 71)]:
        A = fl.sketch(k, d, np.random.default_rng(13)).toarray().astype(int).tolist()
        A[-1] = A[0].copy()
        P = pivots(A)
        assert len(P[0]) < k
        for _ in range(10):
            m = sample(A, P)
            assert any(m) and project(A, m) == [0] * k
        Y = base(rnd())
        x = [i % 3 - 1 for i in range(d)]
        r = [rnd() for i in x]
        c = [enc(Y, a, b) for a, b in zip(x, r)]
        ctx = h(b"selfcheck", Y, pack(c))
        s, pi = prove(ctx, Y, c, x, r, A, P, 12)
        assert verify(ctx, Y, c, s, pi, A, 12) and project(A, s) == project(A, x)
        assert not verify(ctx, Y, c, [(q + 1) % p for q in s], pi, A, 12)
        for j in range(d):
            msg = h(ctx, ser(j))
            proof = adm(msg, Y, c[j], x[j], r[j])
            assert check_adm(msg, Y, c[j], proof)
            proof[0][0] = (proof[0][0] + 1) % p
            assert not check_adm(msg, Y, c[j], proof)
        key = rnd()
        pub = base(key)
        a = [q[0] for q in c]
        share = shr(ctx, key, pub, a)
        assert check_shr(ctx, pub, a, share)
        assert not check_shr(ctx, pub, a, (share[0], share[1], (share[2] + 1) % p))
    assert np.allclose(fl.pay(np.array([0, 0.10, -0.4, 0.25, 0.55])), [0, 0, 0, 0.25, 0.75])
    assert np.allclose(fl.pay(np.array([0, 0.1])), [0, 0])
    assert np.allclose(fl.cos(np.zeros((2, 7)), np.arange(7)), 0)
    print("Passed state, evaluator seed, mask, projection, proof, share, and payment checks.")


if __name__ == "__main__":
    run()
