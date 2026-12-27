"""Independent replays on the utility cohort. All inferences use only explicitly released statistics and public data."""

import csv
import sys

import numpy as np
import pandas as pd
from benchlib import K0, KS, D, N, T, cos, data, fwd, load, names, sketch, start
from service_eval import train


def audit(i, seed, data0):
    clients, p, h, tst = data(data0, i, seed, "honest")
    w = start(p[0].shape[1])
    d = len(w)
    truth = pd.read_csv(f"raw/{i}_honest_{seed}.csv")
    file = open(f"raw/{i}_audit_{seed}.csv", "w", newline="")
    writer = csv.writer(file)
    writer.writerow(
        ["data", "seed", "round", "id", "loo", "fp", "projected", "full", "mc16", "mc8", "norm"]
    )
    for j in range(1, T + 1):
        u = np.array([train(w, *v) for v in clients])
        U = np.rint(u * D)
        u = U / D
        new = w + u.mean(0)
        batch = np.random.default_rng([452, i, seed, j]).choice(len(p[1]), 128, replace=False)
        val = p[0][batch], p[1][batch]
        G = np.rint(fwd(new, *val, True) * D)
        A = sketch(K0, d, np.random.default_rng([420, i, seed, j, K0]))
        z = cos((A @ U.T).T, A @ G)
        r = truth[(truth["round"] == j) & (truth.k == K0)]
        assert np.allclose(z, r.projected) and np.allclose(cos(U, G), r.full)

        # Published Eqs. 3-4 of Jaramillo-Velez et al., v=exp(-public loss).
        def util(x):
            return np.exp(fwd(x, *val)[1])

        v0 = util(w)
        grand = util(new)
        alpha = np.maximum(
            0, np.array([0.5 * (grand - util(new - x / N) + util(w + x / N) - v0) for x in u])
        )
        fp = alpha / alpha.sum() * grand if alpha.sum() != 0 else np.zeros(N)
        phi = np.full((2, N), np.nan)
        if j in [1, 5, 10, 15, 20]:
            rng = np.random.default_rng([579, i, seed, j])
            delta = []
            a = fwd(w, *h)[1]
            big = fwd(new, *h)[1]
            for pair in range(8):
                v = rng.permutation(N)
                for ids in [v, v[::-1]]:
                    b = np.zeros(d)
                    before = a
                    inc = np.zeros(N)
                    for pos, jj in enumerate(ids):
                        b += u[jj]
                        curr = fwd(w + b / (pos + 1), *h)[1] if pos + 1 < N else big
                        inc[jj] = curr - before
                        before = curr
                    assert abs(inc.sum() - (big - a)) < 1e-8
                    delta.append(inc)
            phi[0] = np.mean(delta, 0)
            phi[1] = np.mean(delta[:8], 0)
        for c in range(N):
            writer.writerow(
                [
                    names[i],
                    seed,
                    j,
                    c,
                    r.loo_utility.iloc[c],
                    fp[c],
                    z[c],
                    r.full.iloc[c],
                    phi[0, c],
                    phi[1, c],
                    np.linalg.norm(u[c]),
                ]
            )
        w = new
    file.close()


def probes(i, seed, data0):
    # One-sample diagnostic on round 1: learn image prediction from 256 public examples by dual ridge.
    cl, p, _, _ = data(data0, i, seed, "honest")
    w = start(p[0].shape[1])
    d = len(w)
    px = p[0][:256]
    y = p[1][:256]

    def grad(x, y):
        return (
            np.rint(D * np.array([train(w, x[q : q + 1], y[q : q + 1]) for q in range(len(y))]))
            / D
        )

    public = grad(px, y)
    test = np.array([v[0][0] for v in cl])
    u = grad(test, np.array([v[1][0] for v in cl], np.int32))
    offset = 0.5 if i == 2 else 0.0

    def predict(x, xq):
        a = x - x.mean(0)
        f = a @ a.T
        co = np.linalg.solve(f + np.eye(len(f)) * 0.01 * np.trace(f) / len(f), px - px.mean(0))
        return np.clip((xq - x.mean(0)) @ a.T @ co + px.mean(0) + offset, 0.0, 1.0)

    with open(f"raw/{i}_probe_{seed}.csv", "w", newline="") as f:
        su = csv.writer(f)
        su.writerow(["data", "seed", "id", "k", "mse", "psnr"])
        for k in [0, *KS, d]:
            if k == 0:
                pred = np.tile(predict(public, u.mean(0, keepdims=True)), (N, 1))
            elif k == d:
                pred = predict(public, u)
            else:
                A = sketch(k, d, np.random.default_rng([420, i, seed, 1, k]))
                pred = predict((A @ public.T).T, (A @ u.T).T)
            err = ((pred - (test + offset)) ** 2).mean(1)
            for c, m in enumerate(err):
                su.writerow([names[i], seed, c, k, m, -10 * np.log10(m)])


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        i = int(ds)
        data0 = load(i)
        for seed in range(1, 6):
            probes(i, seed, data0)
            audit(i, seed, data0)
            print("audit", i, seed, flush=True)
