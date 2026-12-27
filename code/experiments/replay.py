"""Compare the trajectories of the C++ trainer with the recorded utility experiment."""

import csv
import json
from pathlib import Path

import benchlib as fl
import numpy as np
from service_eval import train


def replay(i, dataset, seed):
    k = fl.K0
    clients, public, _, _ = fl.data(dataset, i, seed, "honest")
    w = fl.start(public[0].shape[1])
    source = Path("raw") / f"{i}_honest_{seed}.csv"
    with source.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["k"]) == k]
    if len(rows) != fl.T * fl.N:
        raise ValueError(f"Incomplete records in {source}")
    for j in range(1, fl.T + 1):
        updates = np.rint(np.array([train(w, x, y) for x, y in clients]) * fl.D)
        w = w + (updates / fl.D).mean(0)
        batch = np.random.default_rng([452, i, seed, j]).choice(
            len(public[1]), 128, replace=False
        )
        g = np.rint(fl.fwd(w, public[0][batch], public[1][batch], True) * fl.D)
        matrix = fl.sketch(k, len(w), np.random.default_rng([420, i, seed, j, k]))
        scores = fl.cos((matrix @ updates.T).T, matrix @ g)
        expected = rows[(j - 1) * fl.N : j * fl.N]
        for client, row in enumerate(expected):
            if int(row["round"]) != j or int(row["id"]) != client:
                raise ValueError(f"Unexpected record order in {source}")
        for name, values in [
            ("full", fl.cos(updates, g)),
            ("projected", scores),
            ("payment", fl.pay(scores)),
        ]:
            target = np.array([float(row[name]) for row in expected])
            tolerance = 1e-12 if name == "payment" else 0.0
            wrong = np.flatnonzero(~np.isclose(values, target, rtol=0, atol=tolerance))
            if wrong.size:
                c = wrong[0]
                raise ValueError(
                    f"{source}, round {j}, client {c}, {name}: "
                    f"computed {values[c]}, archived {target[c]}"
                )
    return len(rows)


if __name__ == "__main__":
    counts = {}
    for i, name in enumerate(fl.names):
        data = fl.load(i)
        counts[name] = sum(replay(i, data, seed) for seed in range(1, 6))
        print(f"{name}: {counts[name]} client records matched.", flush=True)
        del data
    Path("replay.json").write_text(json.dumps({"k": fl.K0, "matched": counts}, indent=2) + "\n")
    print(f"Matched {sum(counts.values())} full scores, projected scores and payments.")
