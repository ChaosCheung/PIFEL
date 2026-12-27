"""Dimension benchmark. Packed local honest-path implementation of roundbench.prove/verify.
The same group routines are invoked on all coordinates, with a single challenge per proof.
"""

import ctypes as C
import hashlib
import json
import os
import platform
import secrets
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nacl
import numpy as np
import roundbench as rb
from fifty import peak
from nacl._sodium import ffi, lib

ROOT = Path.cwd()
K, L, WORKERS = 128, 60, 12
DIMS = (170, 1000, 5000, 12730, 49338)
P, now = rb.p, time.perf_counter
dll = C.CDLL(
    str(
        Path(__file__).resolve().parents[1]
        / "build"
        / ("proofblock.dll" if os.name == "nt" else "proofblock.so")
    )
)
block = dll.pifel_block
vp = C.c_void_p
block.argtypes = [vp, vp, vp, C.c_size_t, C.c_int, C.c_char_p, vp, vp, vp, vp]
block.restype = C.c_int
fn = [
    int(ffi.cast("uintptr_t", ffi.addressof(lib, n)))
    for n in (
        "crypto_scalarmult_ed25519_base_noclamp",
        "crypto_scalarmult_ed25519_noclamp",
        "crypto_core_ed25519_add",
    )
]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def addr(buf):
    return C.addressof(C.c_char.from_buffer(buf))


def blocks(pool, y, d, x, r, b, ct, bits):
    """Disjoint slices, one public key, one pre-existing ciphertext per client."""
    require(d > 0 and len(y) == 32 and y != rb.I and len(bits) > 0, "dimensions or key")
    require(len(x) == len(r) == 32 * d * len(bits) and len(b) == 2 * len(x), "buffer lengths")
    require(
        (ct is None and set(bits) == {-1})
        or (ct is not None and len(ct) == 64 * d and set(bits) <= {0, 1}),
        "operation",
    )
    X, R, B = addr(x), addr(r), addr(b)
    C0 = addr(ct) if ct is not None else 0

    def call(task):
        j, a, n = task
        pos = j * d + a
        status = block(
            *fn,
            n,
            bits[j],
            y,
            X + 32 * pos,
            R + 32 * pos,
            B + 64 * pos,
            C0 + 64 * a if C0 else None,
        )
        require(status == 0, "encryption or coordinate verification failed")
        return n

    chunk = min(768, max(32, (d * len(bits) + 95) // 96))
    jobs = ((j, a, min(chunk, d - a)) for j in range(len(bits)) for a in range(0, d, chunk))
    done = sum(pool.map(call, jobs))
    require(done == len(bits) * d, "missed coordinate")
    return done


def scalars(n):
    # Rejection sampling of independent 253-bit integers, including the short
    # interval [2**252, p). No PRNG seeds shared between proofs.
    result = []
    while len(result) < n:
        a = np.frombuffer(
            bytearray(secrets.token_bytes(32 * (2 * (n - len(result)) + 32))), dtype=np.uint8
        ).reshape(-1, 32)
        a[:, 31] &= 31
        keep = a[:, 31] < 16
        for j in np.flatnonzero((a[:, 31] == 16) & (a[:, 30] == 0)):
            keep[j] = int.from_bytes(a[j], "little") < P
        result.extend(map(decode, a[keep][: (n - len(result))]))
    return result


def decode(x):
    return int.from_bytes(x, "little")


def unpack(buf):
    v = memoryview(buf)
    return [decode(v[j : j + 32]) for j in range(0, len(v), 32)]


def draw_matrix(i, seed, d):
    return rb.fl.sketch(K, d, np.random.default_rng([420, i, seed, 1, K])).astype(np.int64)


def sparse(A):
    a = A.tocsr()
    return [
        (
            [int(q) for q, z in zip(a.indices[s:t], a.data[s:t]) if z == 1],
            [int(q) for q, z in zip(a.indices[s:t], a.data[s:t]) if z == -1],
        )
        for s, t in zip(a.indptr, a.indptr[1:])
    ]


def project(rows, x):
    return [(sum(x[q] for q in pos) - sum(x[q] for q in neg)) % P for pos, neg in rows]


def factor(A):
    # Left-to-right pivot search of Fig. 3. Stop once the prefix spans the rows.
    d = A.shape[1]
    width = min(d, 2 * K)
    while True:
        piv, L0 = rb.pivots(A[:, :width].toarray().tolist())
        if len(piv) == K or width == d:
            return piv, L0
        width = min(2 * width, d)


def mask(rows, F, d):
    piv, left = F
    while True:
        m = scalars(d)
        for j in piv:
            m[j] = 0
        if any(m):
            break
    v = project(rows, m)
    for j, row in zip(piv, left):
        m[j] = -sum(a * x for a, x in zip(row, v)) % P
    return m


def challenge(ctx, B, ell):
    # Same byte string as rb.chal. Stream the packed commitments into SHA-256.
    z = hashlib.sha256(b"ch" + ctx)
    z.update(B)
    a = z.digest()
    cnt = 0
    while True:
        e = decode(rb.h(a, rb.ser(cnt))) % (1 << ell)
        if e:
            return [(e >> j) & 1 for j in range(ell)]
        cnt += 1


def parts(buf, d, ell):
    m = memoryview(buf)
    n = d * ell * 64
    require(len(m) == 2 * n, "wrong transcript length")
    return m[:n], m[n : n + n // 2], m[n + n // 2 :]


def reply(buf, j, d, delta):
    row = buf[j * 32 * d : (j + 1) * 32 * d]
    row[:] = rb.scalar_bytes([(x + y) % P for x, y in zip(unpack(row), delta)])


def prove(pool, ctx, y, u, r, A, rows, ell):
    d = len(u)
    start = now()
    F = factor(A)
    t = now()
    # Allocate the entire wire image. Its two response sections are filled in place.
    wire = bytearray(128 * d * ell)
    B, M, R = parts(wire, d, ell)
    for j in range(ell):
        M[j * 32 * d : (j + 1) * 32 * d] = rb.scalar_bytes(mask(rows, F, d))
    tm = now()
    for j in range(ell):
        R[j * 32 * d : (j + 1) * 32 * d] = rb.scalar_bytes(scalars(d))
    count = blocks(pool, y, d, M, R, B, None, [-1] * ell)
    bits = challenge(ctx, B, ell)
    for j, b in enumerate(bits):
        if b:
            reply(M, j, d, u)
            reply(R, j, d, r)
    end = now()
    return wire, dict(
        factor_s=t - start,
        mask_s=tm - t,
        prove_s=end - tm,
        rank=len(F[0]),
        encrypted=count,
        ones=sum(bits),
    )


def verify(pool, ctx, y, ct, d, rows, wire, ell):
    B, M, R = parts(wire, d, ell)
    bits = challenge(ctx, B, ell)
    v = None
    for j, b in enumerate(bits):
        T = unpack(M[32 * d * j : 32 * d * (j + 1)])
        require(
            max(T) < P and max(unpack(R[32 * d * j : 32 * d * (j + 1)])) < P, "scalar encoding"
        )
        w = project(rows, T)
        if b and v is None:
            v = w
        require(w == (v if b else [0] * len(rows)), "projection check")
    count = blocks(pool, y, d, M, R, B, ct, bits)
    return v, count


def instance(pool, u, A):
    d = len(u)
    y = rb.base(1 + secrets.randbelow(P - 1))
    r = scalars(d)
    ct = bytearray(64 * d)
    blocks(
        pool, y, d, bytearray(rb.scalar_bytes(u)), bytearray(rb.scalar_bytes(r)), ct, None, [-1]
    )
    ctx = rb.h(
        b"PIFEL-dimension",
        secrets.token_bytes(32),
        y,
        rb.ser(d),
        rb.ser(K),
        rb.ser(L),
        ct,
        A.indptr.astype("<i8").tobytes(),
        A.indices.astype("<i8").tobytes(),
        A.data.astype("<i8").tobytes(),
    )
    return ctx, y, r, ct


def run(d, seed):
    require(d in DIMS and seed in [1, 2, 3], "unlisted setting")
    i = 2 if d == 49338 else 0
    with np.load(ROOT / "dim_inputs" / f"{i}_{seed}.npz") as f:
        full = len(f["u"]) == d
        raw = f["u"][-d:]
        g = f["g"][-d:]
        expected = f["score"].item()
    A = draw_matrix(i, seed, d)
    rows = sparse(A)
    u = raw.tolist()
    require(any(u) and len(u) == d and A.nnz == 4 * d, "invalid SGD input or sketch")
    direct = A @ raw
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        ctx, y, r, ct = instance(pool, u, A)
        m0 = peak()
        wire, stats = prove(pool, ctx, y, u, r, A, rows, L)
        begin = now()
        v, count = verify(pool, ctx, y, ct, d, rows, wire, L)
        end = now()
        m1 = peak()
    decoded = np.array([x - P if x > P // 2 else x for x in v], dtype=np.int64)
    require(np.array_equal(decoded, direct), "projection differed from plaintext")
    score = float(rb.fl.cos(decoded[None, :], A @ g)[0])
    direct_score = float(rb.fl.cos(direct[None, :], A @ g)[0])
    require(score == direct_score and (not full or score == expected), "score mismatch")
    require(stats["encrypted"] == count == d * L, "check count")
    digest = lambda obj: hashlib.sha256(obj).hexdigest()
    result = dict(
        dataset=rb.fl.names[i],
        client=0,
        round=1,
        seed=seed,
        full=full,
        d=d,
        k=K,
        lam=L,
        s=4,
        scale=10**6,
        workers=WORKERS,
        verified=count,
        verify_s=end - begin,
        peak_before_bytes=m0,
        peak_bytes=m1,
        proof_bytes=len(wire),
        proof_hash=digest(wire),
        input_hash=digest(raw),
        context_hash=digest(ctx),
        mask_projected_hash=digest(decoded),
        plain_projected_hash=digest(direct),
        score=score,
        direct_score=direct_score,
        archived_score=expected if full else None,
        python=platform.python_version(),
        pynacl=nacl.__version__,
        numpy=np.__version__,
        **stats,
    )
    result["total_s"] = sum(result[n + "_s"] for n in ("factor", "mask", "prove", "verify"))
    print(
        f"d={d} seed={seed} {count} checks OK, {result['total_s']:.3f} s, "
        f"{m1 / 2**20:.1f} MiB peak, {len(wire)} bytes, score {score}",
        flush=True,
    )
    dest = ROOT / "raw" / f"dim_{d}_{seed}.json"
    with dest.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


def interoperability():
    # Cross-check both directions against the unchanged original Python harness.
    d, ell = 170, 6
    A = draw_matrix(0, 1, d)
    dense = A.toarray().tolist()
    rows = sparse(A)
    with np.load(ROOT / "dim_inputs" / "0_1.npz") as f:
        u = f["u"][-d:].tolist()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        ctx, y, r, ct = instance(pool, u, A)
        C0 = [rb.enc(y, x, t) for x, t in zip(u, r)]
        require(rb.pack(C0) == ct, "packed ciphertext")
        wire, _ = prove(pool, ctx, y, u, r, A, rows, ell)
        B, M, R = parts(wire, d, ell)
        bits = challenge(ctx, B, ell)
        masks = [
            [
                (bytes(B[q : q + 32]), bytes(B[q + 32 : q + 64]))
                for q in range(j * d * 64, (j + 1) * d * 64, 64)
            ]
            for j in range(ell)
        ]
        T, U = [[unpack(X[j * d * 32 : (j + 1) * d * 32]) for j in range(ell)] for X in (M, R)]
        require(rb.chal(ctx, masks, ell) == bits, "challenge")
        require(
            rb.verify(ctx, y, C0, T[bits.index(1)], (masks, T, U), dense, ell),
            "reference verify",
        )
        rep, (masks, T, U) = rb.prove(ctx, y, C0, u, r, dense, rb.pivots(dense), ell)
        wire = bytearray(b"".join(map(rb.pack, masks)) + b"".join(map(rb.scalar_bytes, T + U)))
        v, n = verify(pool, ctx, y, ct, d, rows, wire, ell)
        require(
            v == rb.project(dense, u) == rb.project(dense, rep) and n == d * ell,
            "packed verify",
        )
        wire[-32] ^= 1
        try:
            verify(pool, ctx, y, ct, d, rows, wire, ell)
        except ValueError:
            pass
        else:
            raise ValueError("altered response passed")
    print(
        "Both directions, packed commitments, projection and negative control OK.", flush=True
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        interoperability()
        for seed in [1, 2, 3]:
            for d in DIMS:
                subprocess.run([sys.executable, "-u", __file__, str(d), str(seed)], check=True)
    elif sys.argv[1] == "test":
        interoperability()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]))
