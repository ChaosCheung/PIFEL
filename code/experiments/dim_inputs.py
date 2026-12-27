"""Recreate client 0 in the archived honest first rounds with the local C++ trainer."""

import csv
import hashlib
from pathlib import Path

import numpy as np
import service_eval as fl


def prepare():
    out = Path("dim_inputs")
    out.mkdir(exist_ok=True)
    for i in [0, 2]:
        data = fl.load(i)
        for seed in (1, 2, 3):
            clients, pool, _, _ = fl.data(data, i, seed, "honest")
            w = fl.start(pool[0].shape[1])
            U = np.rint(np.array([fl.train(w, *c) for c in clients]) * fl.D)
            # Use the same order of operations as service_eval.py.
            new = w + (U / fl.D).mean(0)
            batch = np.random.default_rng([452, i, seed, 1]).choice(
                len(pool[1]), 128, replace=False
            )
            g = np.rint(fl.fwd(new, pool[0][batch], pool[1][batch], True) * fl.D)
            A = fl.sketch(128, len(w), np.random.default_rng([420, i, seed, 1, 128]))
            scores = fl.cos((A @ U.T).T, A @ g)
            with Path(f"raw/{i}_honest_{seed}.csv").open(newline="") as f:
                rows = [r for r in csv.DictReader(f) if r["round"] == "1" and r["k"] == "128"]
            if len(rows) != len(U) or any(
                int(r["id"]) != j or float(r["projected"]) != scores[j]
                for j, r in enumerate(rows)
            ):
                raise ValueError("SGD replay disagrees with honest first round")
            u = U[0].astype("<i8")
            print(
                fl.names[i],
                seed,
                len(u),
                "all 20 scores match",
                scores[0],
                hashlib.sha256(u).hexdigest()[:16],
            )
            np.savez(out / f"{i}_{seed}.npz", u=u, g=g.astype("<i8"), score=scores[0])


if __name__ == "__main__":
    prepare()
