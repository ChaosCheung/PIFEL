"""Vary training costs, the switching rule and the public update source."""

import csv
import sys

import numpy as np
from benchlib import K0, D, N, T, cos, data, fwd, load, names, pay, sketch, start
from service_eval import ACTIONS, cost, train


def behave(i, seed, DATA, patience, public):
    clients, p, h, tst = data(DATA, i, seed, "honest")

    def do(mode, scale):
        w = start(p[0].shape[1])
        d = len(w)
        r = np.random.default_rng([98, i, seed])
        initial = r.permutation(np.repeat(np.arange(5), 4))
        choices = np.array(
            [[k] + r.permutation(np.delete(np.arange(5), k)).tolist() + [5] for k in initial]
        )
        bad = np.zeros(N, int)
        pos = np.zeros(N, int)
        prev = np.zeros(d)
        out = open(
            f"raw/{i}_sensitivity_{patience}_{public}_{seed}_{mode}_{scale}.csv",
            "w",
            newline="",
        )
        lg = csv.writer(out)
        lg.writerow(
            [
                "data",
                "seed",
                "policy",
                "scale",
                "patience",
                "public",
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
                    updates[c] = (
                        train(w, p[0][idx], p[1][idx]) if public == 0 else fwd(w, *p, True)
                    )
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
                        patience,
                        public,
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
            bad = np.where(active & (net <= 0), bad + 1, 0)
            change = bad >= patience
            pos[change] += 1
            bad[change] = 0
        out.close()
        print("policy", i, seed, mode, scale, acc, flush=True)

    for mode in ["Uniform", "PIFEL"]:
        for scale in [0.5, 2] if public == 0 and patience == 1 else [1]:
            do(mode, scale)


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        i = int(ds)
        DATA = load(i)
        for seed in range(1, 6):
            for patience, public in [(2, 0), (1, 0), (1, 1)]:
                behave(i, seed, DATA, patience, public)
