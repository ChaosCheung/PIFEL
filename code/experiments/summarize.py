"""Compute per-partition statistics and collect round timings."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def get(pattern):
    return pd.concat(
        [pd.read_csv(f) for f in sorted(Path("raw").glob(pattern))], ignore_index=True
    )


ds = ["MNIST", "FMNIST", "CIFAR-10"]
order = ["Zero", "Random", "Medium", "High"]
e = get("*_honest_*.csv")
m = get("*_mixed_*.csv")
b = get("*_policy_*.csv")
group = ["data", "seed", "k", "round"]
assert not e.duplicated(group + ["id"]).any()


def export(a, n):
    a.to_csv(n + ".csv", index=False, float_format="%.10g")


rr = []
for key, x in e.groupby(group):

    def rho(u, v):
        if x[u].nunique() < 2 or x[v].nunique() < 2:
            return np.nan
        return x[u].corr(x[v], method="spearman")

    f = np.maximum(0, x.full - 0.1)
    f = f / f.sum() if f.sum() > 0 else f
    rr.append(
        [
            *key,
            rho("projected", "full"),
            rho("projected", "loo_utility"),
            rho("full", "loo_utility"),
            rho("projected", "loo_acc"),
            rho("full", "loo_acc"),
            rho("projected", "shap6"),
            rho("full", "shap6"),
            ((x.projected > 0.1) != (x.full > 0.1)).mean(),
            0.5 * abs(x.payment - f).sum(),
            x.payment.sum(),
            (x.payment > 0).mean(),
        ]
    )
r = pd.DataFrame(
    rr,
    columns=group
    + ["pf", "pl", "fl", "pa", "fa", "ps", "fs", "flip", "tv", "spent", "fraction"],
)
export(r, "round_rank")
r = r.groupby(group[:3], as_index=False).mean(numeric_only=True)
export(r, "rank")
for k, g in r.groupby("data"):
    print(
        k,
        g.groupby("k")
        .mean(numeric_only=True)
        .drop(columns=["round", "seed"])
        .round(3)
        .to_string(),
    )
    print("sd", g[g.k == 128].std(numeric_only=True).round(3).to_dict())
u = (
    e.groupby(group[:3])[
        ["agg_cos", "sketch_cos", "history_cos", "mean_agg_cos", "mean_sketch_cos"]
    ]
    .mean(numeric_only=True)
    .reset_index()
)
uend = (
    e[e["round"] == 20]
    .groupby(group[:3])[
        ["agg_cos", "sketch_cos", "history_cos", "mean_agg_cos", "mean_sketch_cos"]
    ]
    .mean(numeric_only=True)
    .reset_index()
)
export(u, "leakage")
export(uend, "leakage20")
print(
    "leakage",
    u.groupby(["data", "k"]).mean(numeric_only=True).round(4).to_string(),
    "\nend",
    uend[uend.k == 128].groupby("data").mean(numeric_only=True).round(4).to_string(),
)
m["passes"] = m.projected > 0.1
m["pay100"] = 100 * m.payment
tot = m.groupby(["data", "seed", "round"]).payment.sum()
print("unspent", (tot == 0).groupby("data").sum())
g = (
    m.groupby(["data", "seed", "type", "round"])
    .agg(
        projected=("projected", "mean"),
        full=("full", "mean"),
        passes=("passes", "mean"),
        payment=("pay100", "sum"),
        loo=("loo_utility", "mean"),
    )
    .reset_index()
    .groupby(["data", "seed", "type"], as_index=False)
    .mean()
)
export(g, "mixed")
print("mixed", g.groupby(["data", "type"]).mean(numeric_only=True).round(5).to_string())
v = (
    b.groupby(["data", "seed", "policy", "scale", "round"])
    .agg(
        active=("action", lambda x: (x != "Idle").sum()),
        train=("action", lambda x: (x == "Train").sum()),
        pub=("action", lambda x: (x == "Public").sum()),
        test=("test", "mean"),
        payout=("reward", "sum"),
    )
    .reset_index()
)
export(v, "policy")
print(
    "behavior",
    v[v["round"] == 20]
    .groupby(["data", "policy", "scale"])
    .agg(
        {
            "test": ["mean", "std"],
            "train": "mean",
            "pub": "mean",
            "active": "mean",
            "payout": "mean",
        }
    )
    .round(4)
    .to_string(),
)
t = (
    b.groupby(["data", "policy", "scale", "action"])
    .agg(
        avg=("reward", "mean"),
        net=("net", "mean"),
        freq=("net", "size"),
        total=("reward", "sum"),
    )
    .reset_index()
)
export(t, "actions")
print("actions", t[(t.policy == "PIFEL") & (t.scale == 1)].round(4).to_string(index=False))
z = pd.DataFrame([json.loads(f.read_text()) for f in sorted(Path("raw").glob("bench_*.json"))])
export(z, "times")
print(z.groupby("n").mean(numeric_only=True).round(4).to_string(), z.groupby("n").total.std())
