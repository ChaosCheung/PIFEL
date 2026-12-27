"""Paired statistical disclosure measurements on the published aggregate and projections."""

import csv
import sys

import numpy as np
import pandas as pd
from benchlib import KS, D, N, S, T, cos, data, fwd, load, names, sketch, start
from service_eval import sim, train

if __name__ == "__main__":
    for ds in sys.argv[1:]:
        i = int(ds)
        data0 = load(i)
        for seed in range(1, 6):
            clients, p, h, te = data(data0, i, seed, "honest")
            w = start(p[0].shape[1])
            d = len(w)
            truth = pd.read_csv(f"raw/{i}_honest_{seed}.csv")
            cumul = np.zeros((N, d))
            resid = {k: np.zeros((N, d)) for k in KS}
            with open(f"raw/{i}_disclosure_{seed}.csv", "w", newline="") as out:
                lg = csv.writer(out)
                lg.writerow(
                    [
                        "data",
                        "seed",
                        "round",
                        "id",
                        "k",
                        "agg",
                        "single",
                        "delta",
                        "cumagg",
                        "cumboth",
                        "cumdelta",
                        "cumtarget",
                    ]
                )
                for j in range(1, T + 1):
                    U = np.rint(D * np.array([train(w, *v) for v in clients]))
                    u = U / D
                    agg = u.mean(0)
                    w += agg
                    cumul += u
                    ag = cumul.mean(0)
                    b = np.random.default_rng([452, i, seed, j]).choice(
                        1000, 128, replace=False
                    )
                    G = np.rint(fwd(w, p[0][b], p[1][b], True) * D)
                    for k in KS:
                        A = sketch(k, d, np.random.default_rng([420, i, seed, j, k]))
                        sk = A @ U.T
                        z = cos(sk.T, A @ G)
                        q = truth[(truth["round"] == j) & (truth.k == k)]
                        assert np.allclose(q.projected, z, rtol=0, atol=1e-10)
                        # Normalize the public residual backprojection by the average squared row norm.
                        est = k / (d * S * D) * (A.T @ (sk - sk.mean(1, keepdims=True))).T
                        resid[k] += est
                        a = sim(agg, u)
                        b1 = sim(agg + est, u)
                        ca = sim(ag, cumul)
                        cb = sim(ag + resid[k], cumul)
                        # The score for a fixed client's mean update includes all releases up to j.
                        zz = sim(agg + resid[k] / j, u)
                        for c in range(N):
                            lg.writerow(
                                [
                                    names[i],
                                    seed,
                                    j,
                                    c,
                                    k,
                                    a[c],
                                    b1[c],
                                    b1[c] - a[c],
                                    ca[c],
                                    cb[c],
                                    cb[c] - ca[c],
                                    zz[c],
                                ]
                            )
            print("paired disclosure", i, seed, flush=True)
