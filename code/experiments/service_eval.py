"""Train each client locally, then evaluate utility and participation."""

import csv
import ctypes as C
import os
import sys
import time
from math import factorial
from pathlib import Path

import numpy as np
from benchlib import K0, KS, D, N, S, T, cos, data, fwd, load, names, pay, sketch, start

ROOT = Path.cwd()
lib = C.CDLL(
    str(
        Path(__file__).resolve().parents[1]
        / "build"
        / ("reftrainer.dll" if os.name == "nt" else "reftrainer.so")
    )
)
fn = lib.train
fn.argtypes = [C.c_int, C.c_int, C.c_double] + [C.c_void_p] * 4
fn.restype = C.c_int


def train(w, x, y):
    """Call the C++ SGD loop for one epoch at learning rate 0.01."""
    assert (
        x.dtype == w.dtype == np.float64
        and x.flags.c_contiguous
        and y.flags.c_contiguous
        and y.dtype == np.int32
        and w.flags.c_contiguous
    )
    if (
        x.shape != (len(y), (len(w) - 10) // 16 - 11)
        or len(w) != 16 * (x.shape[1] + 11) + 10
        or (y < 0).any()
        or (y >= 10).any()
    ):
        raise ValueError("Invalid training batch or model shape")
    u = w.copy()
    size = fn(
        x.shape[1], len(y), 0.01, x.ctypes.data, y.ctypes.data, w.ctypes.data, u.ctypes.data
    )
    if size != len(w):
        raise RuntimeError("Unexpected model dimension")
    return u


def sim(a, b):
    a = np.broadcast_to(a, b.shape)
    return np.sum(a * b, axis=1) / np.maximum(
        1e-18, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    )


def shapley(w, u, h):
    n = len(u)
    idx = np.arange(1 << n)
    M = ((idx[:, None] >> np.arange(n)) & 1).astype(float)
    coal = (M @ u) / np.maximum(1, M.sum(1, keepdims=True))
    vals = np.array([fwd(w + v, *h)[1] for v in coal])
    weights = np.array([factorial(t) * factorial(n - t - 1) / factorial(n) for t in range(n)])
    return np.array(
        [
            np.sum(
                weights[M[m == 0].sum(1).astype(int)]
                * (vals[idx[m == 0] + (1 << i)] - vals[m == 0])
            )
            for i, m in enumerate(M.T)
        ]
    )


def run(i, seed, mode):
    now = time.time()
    clients, p, h, tst = data(DATA, i, seed, mode)
    w = start(p[0].shape[1])
    d = len(w)
    typ = (
        np.repeat(["Zero", "Random", "Medium", "High"], 5) if mode == "mixed" else ["Train"] * N
    )
    agg_prior = np.zeros_like(w)
    history = {k: np.zeros((N, d)) for k in KS}
    cumul = np.zeros((N, d))
    base = ROOT / "raw" / f"{i}_{mode}_{seed}"
    out = open(str(base) + ".csv", "w", newline="")
    log = csv.writer(out)
    log.writerow(
        [
            "data",
            "seed",
            "mode",
            "round",
            "id",
            "type",
            "k",
            "full",
            "projected",
            "payment",
            "loo_acc",
            "loo_utility",
            "shap6",
            "agg_cos",
            "sketch_cos",
            "history_cos",
            "mean_agg_cos",
            "mean_sketch_cos",
        ]
    )
    for j in range(1, T + 1):
        r = np.random.default_rng([321, i, seed, j])
        u = np.array([train(w, *v) for v in clients])
        if mode == "mixed":
            u[:5] = 0
            u[5:10] = r.normal(0, 0.001, (5, d))
            u[10:15] *= 0.6
        assert np.isfinite(u).all() and np.abs(u).max() < 100
        U = np.rint(u * D)
        u = U / D
        agg = u.mean(0)
        new = w + agg
        b = np.random.default_rng([452, i, seed, j]).choice(len(p[1]), 128, replace=False)
        G = np.rint(fwd(new, p[0][b], p[1][b], True) * D)
        full = cos(U, G)
        loo = np.array(fwd(new, *h)) - np.array(
            [fwd(w + (N * agg - z) / (N - 1), *h) for z in u]
        )
        shap = np.full(N, np.nan)
        if mode == "honest":
            shap[:6] = shapley(w, u[:6], h)
        cumul += u
        agg_prior += agg
        for k in [K0] if mode == "mixed" else KS:
            A = sketch(k, d, np.random.default_rng([420, i, seed, j, k]))
            sk = A @ U.T
            z = cos(sk.T, A @ G)
            a = pay(z)
            assert (a.sum() == 0 or np.isclose(a.sum(), 1)) and (
                mode != "mixed" or (z[:5] == 0).all()
            )
            if mode == "honest":
                dev = (sk - sk.mean(1, keepdims=True)) / D
                est = (A.T @ dev).T / S
                history[k] += est
                leak = np.stack(
                    [
                        sim(agg, u),
                        sim(agg + est, u),
                        sim(agg + history[k] / j, u),
                        sim(agg_prior, cumul),
                        sim(agg_prior + history[k], cumul),
                    ]
                ).T
            else:
                leak = np.zeros((N, 5))
            for l in range(N):
                log.writerow(
                    [
                        names[i],
                        seed,
                        mode,
                        j,
                        l,
                        typ[l],
                        k,
                        full[l],
                        z[l],
                        a[l],
                        *loo[l],
                        shap[l],
                        *leak[l],
                    ]
                )
        w = new
    out.close()
    print(
        "DONE",
        names[i],
        seed,
        mode,
        "secs",
        round(time.time() - now, 2),
        "test",
        fwd(w, *tst)[0],
        flush=True,
    )


ACTIONS = np.array(["Zero", "Random", "Reuse", "Public", "Train", "Idle"])
cost = np.array([0.005, 0.005, 0.005, 0.02, 0.02, 0])


def behave(i, seed):
    clients, p, h, tst = data(DATA, i, seed, "honest")

    def do(mode, scale):
        w = start(p[0].shape[1])
        d = len(w)
        r = np.random.default_rng([98, i, seed])
        initial = r.permutation(np.repeat(np.arange(5), 4))
        choices = np.array(
            [[k] + r.permutation(np.delete(np.arange(5), k)).tolist() + [5] for k in initial]
        )
        pos = np.zeros(N, int)
        prev = np.zeros(d)
        out = open(f"raw/{i}_policy_{seed}_{mode}_{scale}.csv", "w", newline="")
        lg = csv.writer(out)
        lg.writerow(
            [
                "data",
                "seed",
                "policy",
                "scale",
                "round",
                "client",
                "action",
                "score",
                "reward",
                "cost",
                "net",
                "test",
            ]
        )
        for j in range(1, T + 1):
            a = choices[np.arange(N), pos]
            active = a != 5
            updates = np.zeros((N, d))
            for c, what in enumerate(a):
                rc = np.random.default_rng([341, i, seed, j, c])
                if what == 1:
                    updates[c] = rc.normal(0, 0.001, d)
                if what == 2:
                    updates[c] = prev
                if what == 3:
                    idx = rc.choice(1000, 100, replace=False)
                    updates[c] = train(w, p[0][idx], p[1][idx])
                if what == 4:
                    updates[c] = train(w, *clients[c])
            U = np.rint(updates * D)
            prev = U.sum(0) / (D * max(1, active.sum()))
            w += prev
            b = np.random.default_rng([452, i, seed, j]).choice(len(p[1]), 128, replace=False)
            G = np.rint(fwd(w, p[0][b], p[1][b], True) * D)
            A = sketch(K0, d, np.random.default_rng([420, i, seed, j, K0]))
            z = cos((A @ U.T).T, A @ G)
            money = pay(z) if mode == "PIFEL" else active / max(1, active.sum())
            net = money - cost[a] * scale
            acc = fwd(w, *tst)[0] if j in [1, 5, 10, 15, T] else np.nan
            for c in range(N):
                lg.writerow(
                    [
                        names[i],
                        seed,
                        mode,
                        scale,
                        j,
                        c,
                        ACTIONS[a[c]],
                        z[c],
                        money[c],
                        cost[a[c]] * scale,
                        net[c],
                        acc,
                    ]
                )
            pos[active & (net <= 0)] += 1
        out.close()
        print("policy", i, seed, mode, scale, acc, flush=True)

    for mode in ["Uniform", "PIFEL"]:
        do(mode, 1)


if __name__ == "__main__":
    i = int(sys.argv[1])
    DATA = load(i)
    for seed in range(1, 6):
        for x in ["honest", "mixed"]:
            run(i, seed, x)
        behave(i, seed)
