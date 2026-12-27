"""Check reward allocations and summarize the sensitivity and disclosure experiments."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def get(pattern):
    return pd.concat(
        [pd.read_csv(f) for f in sorted(Path("raw").glob(pattern))], ignore_index=True
    )


def save(v, name):
    v.to_csv(name + ".csv", index=False, float_format="%.10g")


def rho(a, b):
    mask = a.notna() & b.notna()
    if mask.sum() < 2:
        return np.nan
    x = rankdata(a[mask])
    y = rankdata(b[mask])
    return np.nan if min(np.ptp(x), np.ptp(y)) == 0 else np.corrcoef(x, y)[0, 1]


g = ["data", "seed", "round"]
a = get("*_audit_*.csv")
r = []
for key, x in a.groupby(g):
    r.append(
        [*key]
        + [
            rho(x[col], x[ref])
            for ref in ["loo", "mc16"]
            for col in ["projected", "full", "fp", "loo", "mc8"]
        ]
    )
r = pd.DataFrame(
    r, columns=g + ["pL", "fL", "fpL", "ll", "8L", "pS", "fS", "fpS", "ls", "stability"]
)
save(r, "audit_rounds")
u = r.groupby(g[:2], as_index=False).mean(numeric_only=True)
save(u, "baseline")
print("Baseline", u.groupby("data").mean(numeric_only=True).round(3).to_string())
x = get("*_disclosure_*.csv")
v = x.groupby(["data", "seed", "k"], as_index=False).mean(numeric_only=True)
save(v, "release")
save(
    x[x["round"] == 20].groupby(["data", "seed", "k"], as_index=False).mean(numeric_only=True),
    "release20",
)
print(
    "Release", v.groupby(["data", "k"])[["agg", "single", "delta"]].mean().round(4).to_string()
)
y = get("*_probe_*.csv").groupby(["data", "seed", "k"], as_index=False)[["mse", "psnr"]].mean()
save(y, "reconstruction")
print("Recon", y.groupby(["data", "k"]).psnr.mean().unstack().round(3).to_string())
e = get("*_honest_*.csv")
m = get("*_mixed_*.csv")
a1 = get("*_policy_*.csv")
a1["patience"] = 1
a1["public"] = 0
b = pd.concat([a1, get("*_sensitivity_*.csv")], ignore_index=True)


def check(x, group, method):
    scale = 1000000
    raw = np.rint(x[method].values * scale).astype(int)
    x["weights"] = np.maximum(raw - 100000, 0)
    if method == "score":
        x["active"] = x.action != "Idle"
        x.loc[~x.active, "weights"] = 0
        x.loc[(x.policy == "Uniform") & x.active, "weights"] = 1
    p = x.weights / x.groupby(group).weights.transform("sum").clip(lower=1)
    assert np.allclose(
        x["reward" if method == "score" else "payment"].values, p.values, atol=1e-10, rtol=0
    )
    assert len(x.groupby(group).size()) * 20 == len(x)
    print("Checked", len(x), "payments")


check(e, g + ["k"], "projected")
check(m, g + ["k"], "projected")
gc = ["data", "seed", "policy", "scale", "patience", "public"]
check(b, gc + ["round"], "score")
assert (m[m.type == "Zero"].projected == 0).all()
assert (b[b.action == "Zero"].score == 0).all()
b["private"] = (b.action == "Train") * 1.0
b["from_pool"] = (b.action == "Public") * 1.0
b["active"] = (b.action != "Idle") * 1.0
t = b.groupby(gc + ["round"], as_index=False).agg(
    test=("test", "mean"),
    private=("private", "sum"),
    pool=("from_pool", "sum"),
    active=("active", "sum"),
    spent=("reward", "sum"),
)
save(t, "participation")
a = b.groupby(gc + ["action"], as_index=False).agg(
    avg=("reward", "mean"), net=("net", "mean"), freq=("net", "size"), total=("reward", "sum")
)
save(a, "action_detail")
p = b.groupby(["data", "policy", "scale", "patience", "public", "action"], as_index=False).agg(
    avg=("reward", "mean"), net=("net", "mean"), freq=("net", "size"), total=("reward", "sum")
)
save(p, "action_pooled")
print(
    "sensitivity",
    t[(t["round"] == 20) & (t.policy == "PIFEL")]
    .groupby(["data", "scale", "patience", "public"])[["test", "private", "pool", "active"]]
    .mean()
    .round(4)
    .to_string(),
)
e["near"] = abs(e.full - 0.1) <= 0.05
e["flipped"] = (e.projected > 0.1) != (e.full > 0.1)
w = (
    e[e.near]
    .groupby(["data", "k"], as_index=False)
    .agg(total=("near", "size"), changed=("flipped", "sum"), rate=("flipped", "mean"))
)
save(w, "near")
print("Near", w[w.k == 128].to_string(index=False))
for k, h in m[(m.seed == 1) & (m["round"] == 1)].groupby("data"):
    save(h[["id", "type", "projected", "weights", "payment"]], k + "_example")
    print(k, "scores", list(h[h.weights > 0].projected), "total", h.weights.sum())
