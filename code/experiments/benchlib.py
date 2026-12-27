"""Data loading, partitioning, model evaluation, projections and payments."""

import gzip
import os
import tarfile
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix

DATA_DIR = Path(os.environ.get("PIFEL_DATA_DIR", "."))
N = 20
T = 20
D = 10**6
S = 4
K0 = 128
KS = [32, 64, 128, 256]
names = ["MNIST", "FMNIST", "CIFAR-10"]


def load(i):
    """Read the train and test splits for MNIST, Fashion-MNIST or CIFAR-10."""
    if i != 2:

        def read(s, t):
            a = t == "images"
            name = (
                s
                + ("-images-idx3-ubyte.gz" if a else "-labels-idx1-ubyte.gz")
                + ("-fm" if i else "")
            )
            with gzip.open(DATA_DIR / name, "rb") as f:
                return (
                    np.frombuffer(f.read(), np.uint8, offset=16 if a else 8).reshape(-1, 784)
                    if a
                    else np.frombuffer(f.read(), np.uint8, offset=8)
                )

        return tuple(read(s, t) for s in ["train", "t10k"] for t in ["images", "labels"])
    with tarfile.open(DATA_DIR / "cifar-10-binary.tar.gz", "r:gz") as f:
        arr = {
            m.name.split("/")[-1]: np.frombuffer(f.extractfile(m).read(), np.uint8).reshape(
                -1, 3073
            )
            for m in f
            if m.name.endswith(".bin")
        }
    tr = np.vstack([arr["data_batch_%d.bin" % j] for j in range(1, 6)])
    te = arr["test_batch.bin"]
    return tr[:, 1:], tr[:, 0], te[:, 1:], te[:, 0]


def vec(x, i):
    v = x.astype(float) / 255.0
    return np.ascontiguousarray(v if i != 2 else v - 0.5)


def start(nf):
    """Initialize both weight matrices with a fixed seed and set the biases to zero."""
    w = np.random.default_rng(42).normal(0, 0.01, 16 * (nf + 11) + 10)
    w[16 * nf : 16 * nf + 16] = 0
    w[-10:] = 0
    return w


def fwd(w, x, y, grad=False):
    """Evaluate accuracy and log likelihood or return the negative loss gradient."""
    b = x.shape[1] * 16
    h = np.maximum(0, x @ w[:b].reshape(16, -1).T + w[b : b + 16])
    v = w[b + 16 : -10].reshape(10, 16)
    z = h @ v.T + w[-10:]
    z -= z.max(1, keepdims=True)
    pr = np.exp(z)
    pr /= pr.sum(1, keepdims=True)
    jj = np.arange(len(y))
    if not grad:
        return (z.argmax(1) == y).mean(), np.log(pr[jj, y] + 1e-12).mean()
    pr[jj, y] -= 1.0
    dh = (pr @ v) * (h > 0)
    return -np.concatenate(
        ((dh.T @ x).ravel(), dh.sum(0), (pr.T @ h).ravel(), pr.sum(0))
    ) / len(y)


def data(data0, i, seed, kind):
    """Draw disjoint validation, holdout and client sets for one partition."""
    x, y, tx, ty = data0
    r = np.random.default_rng([110, i, seed])
    order = r.permutation(len(y))
    pool = order[:1000]
    hold = order[1000:2000]
    rest = order[2000:]
    lists = [list(rest[y[rest] == z]) for z in range(10)]
    clients = []
    for c in range(N):
        counts = (
            np.full(10, 10)
            if kind == "mixed" and c >= 15
            else r.multinomial(100, r.dirichlet(np.full(10, 0.5)))
        )
        ind = [lists[l].pop() for l, m in enumerate(counts) for j in range(m)]
        r.shuffle(ind)
        clients.append((vec(x[ind], i), y[ind].astype(np.int32)))
    return (
        clients,
        (vec(x[pool], i), y[pool].astype(np.int32)),
        (vec(x[hold], i), y[hold].astype(np.int32)),
        (vec(tx, i), ty.astype(np.int32)),
    )


def sketch(k, d, r):
    """Draw four distinct signed row entries per column."""
    ix = r.integers(k, size=(d, S), dtype=np.int32)
    for j in range(1, S):
        while True:
            dup = (ix[:, :j] == ix[:, j : j + 1]).any(axis=1)
            if not dup.any():
                break
            ix[dup, j] = r.integers(k, size=dup.sum())
    sign = r.integers(0, 2, d * S, dtype=np.int8) * 2 - 1
    return csc_matrix(
        (sign.astype(float), ix.ravel(), np.arange(d + 1, dtype=np.int32) * S), shape=(k, d)
    )


def cos(a, g):
    """Return cosine scores rounded to six decimals, with zero for a zero vector."""
    norm = np.linalg.norm(a, axis=1)
    ng = np.linalg.norm(g)
    # Input vectors in integer fixed-point units. Nonzero projections in these trials clear the norm cutoff.
    v = np.divide(a @ g, norm * ng, where=(norm * ng) > 0, out=np.zeros(len(a)))
    return np.clip(np.round(v, 6), -1, 1)


def pay(z):
    """Divide a unit budget in proportion to the score excess above 0.1."""
    u = np.maximum(np.rint(z * 1e6).astype(np.int64) - 100000, 0)
    return u / max(1, u.sum())
