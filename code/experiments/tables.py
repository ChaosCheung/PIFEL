"""Format the aggregate measurements and analytic byte counts for the tables."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def tab(n):
    return pd.read_csv(n + ".csv")


V = {}


def table(key, rows):
    V[key] = "\n".join(" & ".join(map(str, row)) + r"\\" for row in rows)


def seq(u, k=3, suffix=""):
    return (
        ", ".join(f"{v:.{k}f}" + suffix for v in u[:-1]) + " and " + f"{u[-1]:.{k}f}" + suffix
    )


DS = ["MNIST", "FMNIST", "CIFAR-10"]
z = tab("rank")
ds = [d for d in DS if d in set(z.data)]
q = z[z.k == 128]
assert len(ds) == 3
for pat, rows in [
    ("honest", 24000),
    ("mixed", 6000),
    ("policy", 12000),
    ("sensitivity", 48000),
    ("disclosure", 24000),
    ("probe", 1800),
    ("audit", 6000),
]:
    count = sum(len(pd.read_csv(f)) for f in Path("raw").glob("*_" + pat + "_*.csv"))
    assert count == rows, (pat, count)
t = tab("times")
assert len(t) == 12
k = t[t.n == 50].mean(numeric_only=True)
for ky, col in [("TOT", "total"), ("PROOF", "proof"), ("VERIFY", "verify")]:
    V[ky] = f"{k[col]:.1f}"
V["PROOFPCT"] = f"{100 * (k.proof + k.verify) / k.total:.1f}"
V["COMMON"] = f"{k.encrypt + k.admission + k.aggregate_certificate:.2f}"
V["PEAK"] = f"{t.peak_bytes.max() / 2**20:.1f}"
V["VOLUMES"] = seq([128 * 60 * d / 2**20 for d in [12730, 49338]], 1)
V["BYTES"] = (
    ", ".join(
        ("$" + f"{v:,}" + "$").replace(",", "{,}")
        for v in [50 * (256 * 170 + 64), 30 * (32 * 170 + 128), 50 * (128 * 60 * 170 + 64)]
    )
    + " and "
    + ("$" + f"{50 * (32 * 170 + 128):,}" + "$").replace(",", "{,}")
)
s = t.groupby("n")
costs = []
for col, l in [
    ("encrypt", "Encryption"),
    ("admission", "Admission"),
    ("aggregate_certificate", "Aggregation and certificate"),
    ("evaluator", "Reference and evaluator"),
    ("factor", "Mask setup"),
    ("proof", "Masking and proof"),
    ("verify", "Verification and receipt"),
    ("scores", "Settlement"),
    ("total", "Total"),
]:
    costs.append([l] + [f"{v:.4f}" for v in s[col].mean()])
costs.append(["Total (std. dev.)"] + [f"{v:.4f}" for v in s.total.std()])
table("COSTS", costs)
ml = tab("mixed")
V["RAND"] = seq(
    ml[ml.type == "Random"].groupby("data").payment.mean().loc[ds].tolist(), 2, r"\%"
)
ex = tab("MNIST_example")
assert len(ex) == 20 and (ex.iloc[:5].projected == 0).all()
exrows = [["1--5", "Zero", "0.000000", "0.000000", "0.000000"]]
for _, r in ex.iloc[5:].iterrows():
    exrows.append(
        [
            int(r.id + 1),
            r.type,
            "$" + f"{r.projected:.6f}$",
            f"{r.weights / 1e6:.6f}",
            f"{r.payment:.6f}",
        ]
    )
table("EXAMPLE", exrows)
rank = q.groupby("data").mean(numeric_only=True)
br = tab("baseline")
base = br.groupby("data").mean(numeric_only=True)
table(
    "RANK",
    [
        [
            d,
            f"{rank.loc[d, 'pf']:.3f}",
            f"{rank.loc[d, 'pl']:.3f}",
            f"{rank.loc[d, 'fl']:.3f}",
            f"{base.loc[d, 'fpL']:.3f}",
            f"{100 * rank.loc[d, 'flip']:.1f}" + r"\%",
        ]
        for d in ds
    ],
)
near = tab("near").set_index(["data", "k"])
V["COUNTS"] = seq([near.loc[(d, 128), "total"] for d in ds], 0)
V["NEAR"] = seq([100 * near.loc[(d, 128), "rate"] for d in ds], 1, r"\%")
bound = np.floor(10 * rank.pf.min()) / 10
V["RANKNOTE"] = (
    f"P--F exceeds ${bound:.2f}$ on all three datasets, whereas P--LOO ranges from ${rank.pl.min():.3f}$ to ${rank.pl.max():.3f}$. Change denotes the fraction of client-rounds for which P and F disagree on eligibility."
)
V["RESULT"] = (
    "At a sketch dimension of 128, rank correlations with full-dimensional cosine range from "
    + f"{rank.pf.min():.2f} to {rank.pf.max():.2f}"
    + r", yet reward eligibility changes for "
    + f"{rank.flip.min() * 100:.1f}"
    + r"\% to "
    + f"{rank.flip.max() * 100:.1f}"
    + r"\% of client updates. A separate threshold-encryption benchmark identifies proof generation and verification as the main computational costs."
)
rows = []
for l, a, c in [
    ("P--F", q, "pf"),
    ("P--LOO", q, "pl"),
    ("F--LOO", q, "fl"),
    ("FP--LOO", br, "fpL"),
    ("P--SV", br, "pS"),
    ("F--SV", br, "fS"),
    ("FP--SV", br, "fpS"),
    ("LOO--SV", br, "ls"),
    ("SV (8 vs. 16)", br, "stability"),
    ("P--exact (6)", q, "ps"),
    ("F--exact (6)", q, "fs"),
]:
    rows.append(
        [l]
        + [
            "$" + f"{a[a.data == d][c].mean():.2f}" + r"\pm" + f"{a[a.data == d][c].std():.2f}$"
            for d in ds
        ]
    )
table("BASELINES", rows)


def mean(n):
    return tab(n).groupby(["data", "k"]).mean(numeric_only=True)


u = mean("release")
last = mean("release20")
r = z.groupby(["data", "k"]).mean(numeric_only=True)
V["DELTA"] = seq([u.loc[(d, 128), "delta"] for d in ds], 4)
V["CUM"] = seq([last.loc[(d, 128), "cumdelta"] for d in ds], 4)
rows = []
for d in ds:
    for idx in [32, 64, 128, 256]:
        i = d, idx
        b = r.loc[i]
        c = u.loc[i]
        end = last.loc[i]
        dim = 49338 if d == "CIFAR-10" else 12730
        rows.append(
            [
                d if idx == 32 else "",
                idx,
                f"{100 * idx / dim:.3f}",
                f"{b.pf:.3f}",
                f"{b.pl:.3f}",
                f"{100 * b.flip:.1f}",
                f"{100 * near.loc[i, 'rate']:.1f}",
                f"{c['agg']:.4f}",
                f"{c.single:.4f}",
                f"{end.cumagg:.4f}",
                f"{end.cumboth:.4f}",
            ]
        )
table("SWEEP", rows)
rec = mean("reconstruction")
V["RECONNOTE"] = (
    "For example, on FMNIST the mean PSNR increases from "
    + f"{rec.loc[('FMNIST', 0), 'psnr']:.2f}"
    + r"~dB with the aggregate alone to "
    + f"{rec.loc[('FMNIST', 128), 'psnr']:.2f}"
    + r"~dB using the individual projection at $k=128$."
)
pt = tab("participation")
ap = tab("action_pooled")


def default(a):
    return a[(a.scale == 1) & (a.public == 0) & (a.patience == 1)]


v = default(pt).groupby(["data", "policy", "round"]).mean(numeric_only=True)
w = default(ap).set_index(["data", "policy", "action"])
rows = []
for d in ds:
    for p in ["Uniform", "PIFEL"]:
        rows.append(
            [d if p == "Uniform" else "", p]
            + [f"{v.loc[(d, p, j), c]:.1f}" for c in ["active", "private"] for j in [1, 10, 20]]
            + [f"{w.loc[(d, p, a), 'net']:.4f}" for a in ["Reuse", "Public", "Train"]]
        )
table("ACTIONS", rows)
a = (
    pt[(pt["round"] == 20) & (pt.policy == "PIFEL")]
    .groupby(["data", "scale", "patience", "public"])
    .mean(numeric_only=True)
)
V["POLICYNOTE"] = (
    "In round 20, PIFEL retains an average of "
    + seq([v.loc[(d, "PIFEL", 20), "active"] for d in ds], 1)
    + " active clients on MNIST, FMNIST and CIFAR-10, respectively. Uniform payment retains all 20."
)
rows = []
for s, h, c, l in [
    (1, 1, 0, "Default"),
    (0.5, 1, 0, "Half cost"),
    (2, 1, 0, "Double cost"),
    (1, 2, 0, "Two rounds"),
    (1, 1, 1, "Public gradient"),
]:
    rows.append(
        [l]
        + [
            f"{a.loc[(d, s, h, c), 'active']:.1f} / {100 * a.loc[(d, s, h, c), 'test']:.1f}"
            for d in ds
        ]
    )
table("SENS", rows)
import dim_report

dim = dim_report.report()
V["DIMENSION"] = dim_report.latex(dim)
V["DIMTOTALS"] = seq([r["total_s"] for r in dim if r["full"]], 1)
V["DIMPEAK"] = seq([r["peak_MiB"] for r in dim if r["full"]], 1)
for k, v in V.items():
    assert "nan" not in v.lower(), k
print(V["RANK"], V["RESULT"], V["POLICYNOTE"], V["CUM"], V["BYTES"], sep="\n")
Path("values.json").write_text(json.dumps(V, ensure_ascii=False, indent=2), encoding="utf-8")
