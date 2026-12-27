"""Sequential computation in a local, single-process round (Fig. 8a)."""

import hashlib
import json
import math
import secrets
import time
from pathlib import Path

import benchlib as fl
import numpy as np
from nacl.bindings import crypto_core_ed25519_add as add
from nacl.bindings import crypto_core_ed25519_sub as sub
from nacl.bindings import crypto_scalarmult_ed25519_base_noclamp as gen0
from nacl.bindings import crypto_scalarmult_ed25519_noclamp as mul0
from nacl.signing import SigningKey

if not __debug__:
    raise RuntimeError("Run without Python optimization so all checks are active.")
clock = time.perf_counter
p = 2**252 + 27742317777372353535851937790883648493
I = b"\x01" + bytes(31)


def ser(x):
    return (int(x) % p).to_bytes(32, "little")


def rnd():
    return secrets.randbelow(p)


def base(x):
    return gen0(ser(x)) if x % p else I


def mul(x, Y):
    return mul0(ser(x), Y) if x % p and Y != I else I


def plus(A, B):
    return add(A[0], B[0]), add(A[1], B[1])


def h(*v):
    return hashlib.sha256(b"".join(v)).digest()


def hz(*v):
    return int.from_bytes(hashlib.sha512(b"".join(v)).digest(), "little") % p


def enc(y, m, r):
    return (base(r), add(base(m), mul(r, y)))


def pack(C):
    return b"".join(a + b for a, b in C)


def combine(V):
    v = I
    for f in V:
        v = add(v, f)
    return v


def project(A, u):
    return [sum(int(a) * x for a, x in zip(row, u) if a) % p for row in A]


def pivots(A):
    # Track row operations only on the independent columns, never form a d-by-d basis.
    rows = [
        [int(x) % p for x in row] + [int(i == j) for j in range(len(A))]
        for i, row in enumerate(A)
    ]
    k = len(A)
    d = len(A[0])
    piv = []
    for b in range(d):
        j = len(piv)
        if j == k:
            break
        for q in range(j, k):
            if rows[q][b]:
                break
        else:
            continue
        rows[q], rows[j] = rows[j], rows[q]
        inv = pow(rows[j][b], -1, p)
        rows[j] = [x * inv % p for x in rows[j]]
        for q in range(k):
            if q != j and rows[q][b]:
                t = rows[q][b]
                rows[q] = [(x - t * z) % p for x, z in zip(rows[q], rows[j])]
        piv.append(b)
    return piv, [x[d:] for x in rows[: len(piv)]]


def sample(A, P):
    piv, L = P
    while True:
        u = [rnd() for _ in A[0]]
        for j in piv:
            u[j] = 0
        if any(u):
            break
    v = project(A, u)
    for j, row in zip(piv, L):
        u[j] = -sum(a * x for a, x in zip(row, v)) % p
    return u


def chal(ctx, masks, l):
    a = h(b"ch", ctx, *map(pack, masks))
    count = 0
    while True:
        e = int.from_bytes(h(a, ser(count)), "little") % 2**l
        if e:
            return [(e >> i) & 1 for i in range(l)]
        count += 1


def prove(ctx, y, C, u, r, A, P, l):
    M = []
    R = []
    masks = []
    for _ in range(l):
        m = sample(A, P)
        rs = [rnd() for _ in u]
        M.append(m)
        R.append(rs)
        masks.append([enc(y, x, t) for x, t in zip(m, rs)])
    E = chal(ctx, masks, l)
    for j, b in enumerate(E):
        if b:
            M[j] = [(v + x) % p for v, x in zip(M[j], u)]
            R[j] = [(v + x) % p for v, x in zip(R[j], r)]
    return M[E.index(1)], (masks, M, R)


def verify(ctx, y, C, s, pi, A, l):
    masks, M, R = pi
    if len(masks) != l or len(M) != l or len(R) != l:
        return False
    E = chal(ctx, masks, l)
    v = project(A, s)
    if s != M[E.index(1)]:
        return False
    for b, B, T, U in zip(E, masks, M, R):
        if any(len(a) != len(C) for a in (B, T, U)):
            return False
        if project(A, T) != (v if b else [0] * len(v)):
            return False
        for c, q, x, t in zip(C, B, T, U):
            if enc(y, x, t) != (plus(c, q) if b else q):
                return False
    return True


# Fiat--Shamir OR of three equality-of-discrete-log proofs for ternary admission.
vals = [base(x) for x in (-1, 0, 1)]


def respond(e, z, a, b, y):
    return sub(base(z), mul(e, a)) + sub(mul(z, y), mul(e, b))


def adm(ctx, y, ct, m, r):
    a, b = ct
    J = m + 1
    t = rnd()
    cs = [rnd() for j in range(3)]
    zs = [rnd() for j in range(3)]
    com = [
        base(t) + mul(t, y) if j == J else respond(cs[j], zs[j], a, sub(b, vals[j]), y)
        for j in range(3)
    ]
    cs[J] = (hz(b"adm", ctx, y, a, b, *com) - sum(cs) + cs[J]) % p
    zs[J] = (t + cs[J] * r) % p
    return cs, zs


def check_adm(ctx, y, ct, pi):
    a, b = ct
    cs, zs = pi
    com = [respond(cs[j], zs[j], a, sub(b, vals[j]), y) for j in range(3)]
    return sum(cs) % p == hz(b"adm", ctx, y, a, b, *com)


def shr(ctx, sk, Y, A):
    Ds = [mul(sk, a) for a in A]
    t = rnd()
    e = hz(b"share", ctx, Y, *A, *Ds, base(t), *[mul(t, a) for a in A])
    return Ds, e, (t + e * sk) % p


def check_shr(ctx, Y, A, v):
    D, e, z = v
    return e == hz(
        b"share",
        ctx,
        Y,
        *A,
        *D,
        sub(base(z), mul(e, Y)),
        *[sub(mul(z, a), mul(e, d)) for a, d in zip(A, D)],
    )


def check(key, msg, sig):
    key.verify_key.verify(msg, sig)


def scalar_bytes(v):
    return b"".join(map(ser, v))


def sign(key, msg):
    return key.sign(msg).signature


def sigshare(ctx, v):
    return h(b"sh", ctx, *v[0], ser(v[1]), ser(v[2]))


def state_digest(sid, beta, total, w):
    # The roster and ciphertexts belong to the transcript, not to the evaluator seed.
    return h(b"st", sid, ser(beta), scalar_bytes(total), np.asarray(w, dtype="<f8").tobytes())


def eval_seeds(sid, state, beacon):
    return tuple(int.from_bytes(h(tag, sid, state, beacon), "big") for tag in (b"mat", b"val"))


def one(n, l, k, rep, data):
    """Time one sequential round, starting after setup and local training."""
    # Train the output layer on a public fixed feature map, authorized aggregate plaintext is bounded.
    clients, pool, _, _ = data
    w = fl.start(784)
    d = 170
    t = math.ceil(0.6 * n)
    coef = [rnd() for _ in range(t)]
    Y = base(coef[0])
    sk = [sum(a * pow(i + 1, j, p) for j, a in enumerate(coef)) % p for i in range(n)]
    pub = [base(x) for x in sk]
    keys = [SigningKey.generate() for _ in range(n)]
    server = SigningKey.generate()
    toint = {base(i): i for i in range(-n, n + 1)}
    H = [
        math.prod(j * pow(j - i, -1, p) % p for j in range(1, t + 1) if i != j) % p
        for i in range(1, t + 1)
    ]
    sid = h(b"PIFEL-CPU", ser(n), ser(l), ser(k), ser(rep))
    beta = rep  # locally scheduled beacon index, fixed before the roster closes
    ctx0 = h(b"round", sid, ser(beta), Y, *pub)
    # Clip the update of the 170-dimensional output layer, and keep lower weights fixed.
    X = []
    for x, y in clients[:n]:
        U = fl.fwd(w, x, y, True)[-d:]
        X.append(np.clip(np.rint(32 * U), -1, 1).astype(int).tolist())
    times = {}
    start = clock()
    since = start

    def mark(name):
        nonlocal since
        now = clock()
        times[name] = now - since
        since = now

    R = [[rnd() for _ in range(d)] for i in range(n)]
    C = [[enc(Y, m, b) for m, b in zip(xx, rr)] for xx, rr in zip(X, R)]
    mark("encrypt")
    for i, cc in enumerate(C):
        ctx = h(ctx0, ser(i), pack(cc))
        pr = [
            adm(h(ctx, ser(j)), Y, c, m, r) for j, (c, m, r) in enumerate(zip(cc, X[i], R[i]))
        ]
        b = h(ctx, *[scalar_bytes(cs + zs) for cs, zs in pr])
        sig = sign(keys[i], b)
        check(keys[i], b, sig)
        assert all(
            check_adm(h(ctx, ser(j)), Y, c, proof) for j, (c, proof) in enumerate(zip(cc, pr))
        )
    mark("admission")
    rd = h(ctx0, *map(pack, C))
    A = [combine(c[0] for c in v) for v in zip(*C)]
    B = [combine(c[1] for c in v) for v in zip(*C)]
    ctx = h(rd, *A, *B)
    shares = []
    for i in range(t):
        msg = h(ctx, ser(i))
        v = shr(msg, sk[i], pub[i], A)
        sig = sign(keys[i], sigshare(msg, v))
        check(keys[i], sigshare(msg, v), sig)
        assert check_shr(msg, pub[i], A, v)
        shares.append(v[0])
    total = [
        toint[sub(b, combine(mul(f, g) for f, g in zip(H, v)))] for b, v in zip(B, zip(*shares))
    ]
    assert total == np.sum(X, 0).tolist()
    mark("aggregate_certificate")
    w[-d:] += np.array(total) / (n * 32)
    state = state_digest(sid, beta, total, w)
    beacon = secrets.token_bytes(32)
    matseed, vm = eval_seeds(sid, state, beacon)
    A = fl.sketch(k, d, np.random.default_rng(matseed)).toarray().astype(int).tolist()
    idx = np.random.default_rng(vm).choice(1000, 128, replace=False)
    g = np.rint(fl.fwd(w, pool[0][idx], pool[1][idx], True)[-d:] * 1e6).astype(int)
    z = np.array(A) @ g
    matrix = np.asarray(A, dtype=np.int8).tobytes()
    E = h(
        b"eval",
        sid,
        state,
        beacon,
        np.asarray(idx, dtype="<u4").tobytes(),
        matrix,
        scalar_bytes(z),
    )
    mark("evaluator")
    P = pivots(A)
    mark("factor")
    acc = []
    cost = {"proof": 0.0, "verify": 0.0, "scores": 0.0}
    for i in range(n):
        trs = h(b"trs", sid, rd, state, E, ser(beta), ser(i), Y, pack(C[i]), matrix, beacon)
        a = clock()
        s, pi = prove(trs, Y, C[i], X[i], R[i], A, P, l)
        msg = h(trs, scalar_bytes(s))
        sig = sign(keys[i], msg)
        b = clock()
        check(keys[i], msg, sig)
        assert verify(trs, Y, C[i], s, pi, A, l)
        av = h(b"accept", msg, sig)
        att = sign(server, av)
        c = clock()
        check(keys[i], msg, sig)
        check(server, av, att)
        projected = [x if x < p // 2 else x - p for x in project(A, s)]
        acc.append(projected)
        e = clock()
        assert projected == (np.array(A) @ X[i]).tolist()
        cost["proof"] += b - a
        cost["verify"] += c - b
        cost["scores"] += e - c
    z0 = clock()
    scores = fl.cos(np.array(acc, dtype=float), z.astype(float))
    amounts = fl.pay(scores)
    balances = np.zeros(n)
    balances += amounts
    cost["scores"] += clock() - z0
    times.update(cost)
    times["total"] = clock() - start
    assert np.allclose(
        amounts, fl.pay(fl.cos((np.array(X) @ np.array(A).T).astype(float), z.astype(float)))
    )
    return dict(
        n=n,
        t=t,
        repeat=rep,
        k=k,
        d=d,
        lam=l,
        accepted=len(acc),
        paid=int((amounts > 0).sum()),
        sid=sid.hex(),
        beta=beta,
        rd=rd.hex(),
        state=state.hex(),
        beacon=beacon.hex(),
        eval_digest=E.hex(),
        **times,
    )


if __name__ == "__main__":
    data = fl.data(fl.load(0), 0, 1, "honest")
    for rep in range(1, 4):
        for n in [5, 10, 15]:
            r = one(n, 60, 32, rep, data)
            print(json.dumps(r), flush=True)
            Path("raw/bench_%s_%s.json" % (n, rep)).write_text(json.dumps(r))
