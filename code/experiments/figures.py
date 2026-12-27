"""Regenerate the publication figures from the tabulated runs."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import sys

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path.cwd()
out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "figures"
out.mkdir(exist_ok=True)
for f in Path("C:/Windows/Fonts").glob("times*.ttf"):
    fm.fontManager.addfont(str(f))
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 8.3,
        "axes.labelweight": "bold",
        "axes.linewidth": 0.48,
        "axes.axisbelow": True,
        "axes.labelpad": 2,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
        "hatch.linewidth": 0.24,
        "legend.frameon": False,
        "legend.fontsize": 7.2,
        "lines.linewidth": 1.1,
        "mathtext.fontset": "stix",
        "savefig.transparent": False,
    }
)
dss = ["MNIST", "FMNIST", "CIFAR-10"]
types = ["Zero", "Random", "Medium", "High"]


def frame(height=2.14, grid=True):
    f, ax = plt.subplots(figsize=(3.58, height))
    if grid:
        ax.grid(axis="y", color="#cccccc", lw=0.4, ls=":")
    return f, ax


def save(f, a, n):
    for t in a.get_xticklabels() + a.get_yticklabels():
        t.set_fontweight("bold")
    f.savefig(
        out / f"TSC-Fig{n}.pdf",
        bbox_inches="tight",
        pad_inches=0.025,
        metadata={"Creator": "PIFEL evaluation", "CreationDate": None},
    )
    plt.close(f)


def dat(n):
    return pd.read_csv(n + ".csv")


m = dat("mixed")
ds = [n for n in dss if n in set(m.data)]
g = m.groupby(["data", "type"])
x = np.arange(len(ds))
width = 0.205
f, a = frame(2.16)
for j, (t, c) in enumerate(zip(types, ["#373c40", "#b39c8b", "#c47d43", "#9f4d61"])):
    zz = g.projected.mean().unstack()[t].loc[ds].values
    err = g.projected.std().unstack()[t].loc[ds].values
    xx = x + (j - 1.5) * width
    a.bar(
        xx,
        zz,
        width * 0.95,
        color=c,
        label=t,
        edgecolor="#403c3f",
        lw=0.3,
        hatch="////" if j in [0, 2] else "..",
        yerr=err,
        capsize=1.5,
        error_kw={"elinewidth": 0.55, "capthick": 0.6},
    )
    for u, v, e in zip(xx, zz, err):
        a.text(
            u,
            max(0, v + e) + 0.019,
            (
                "0"
                if v == 0
                else (f"{v:.4f}" if abs(v) < 0.0005 else f"{v:.3f}")
                .replace("-0.", "−.")
                .replace("0.", ".")
            ),
            ha="center",
            fontsize=5.8,
        )
for j, d0 in enumerate(ds):
    vals = g.full.mean().unstack().loc[d0, types].values
    a.plot(
        j + (np.arange(4) - 1.5) * width,
        vals,
        color="#252525",
        marker="x",
        ms=3.2,
        markeredgewidth=0.58,
        lw=0.47,
        zorder=4,
        label="Full" if j == 0 else None,
    )
a.axhline(0.1, color="#6b7379", ls="--", lw=0.7)
a.set_xticks(x, ds)
a.set_ylim(-0.05, 0.88)
a.set_yticks(np.arange(0, 0.81, 0.2))
a.set_ylabel("Contribution score")
a.legend(
    ncol=5,
    loc="upper center",
    columnspacing=0.62,
    handlelength=1.3,
    handletextpad=0.24,
    borderaxespad=0.38,
)
save(f, a, 6)
cmap = LinearSegmentedColormap.from_list(
    "PIFEL", ["#fff1bf", "#f4d994", "#92d7b7", "#46b4ba", "#39789e", "#343969"]
)


def heat(z, lab, n, fmt, units, v0, v1, h):
    f, a = frame(h, False)
    im = a.imshow(
        z, cmap=cmap, aspect="auto", origin="lower", vmin=v0, vmax=v1, interpolation="nearest"
    )
    a.set_yticks(np.arange(len(ds)), ds)
    a.set_xticks(np.arange(len(lab)), lab)
    for i, row in enumerate(z):
        for j, v in enumerate(row):
            a.text(
                j,
                i,
                fmt(v),
                color="white" if im.norm(v) > 0.62 else "#282828",
                ha="center",
                va="center",
                fontsize=8.25,
                fontweight="bold",
            )
    a.set_xticks(np.arange(-0.5, len(lab) - 1), minor=True)
    a.set_yticks(np.arange(-0.5, len(ds) - 1), minor=True)
    a.grid(which="minor", color="#eeeeee", lw=0.65)
    a.tick_params(which="minor", length=0)
    cb = f.colorbar(im, ax=a, fraction=0.038, pad=0.022, aspect=13)
    cb.ax.tick_params(labelsize=7.0)
    cb.ax.set_title(units, fontsize=7.2, pad=3)
    save(f, a, n)


pay = g.payment.mean().unstack().loc[ds, types].values
heat(
    pay,
    types,
    7,
    lambda x: "0" if x == 0 else f"{x:.2f}",
    "(%)",
    0,
    max(80, np.ceil(pay.max() / 10) * 10),
    1.38,
)
tm = dat("times")
stat = tm.groupby("n").mean(numeric_only=True)
f, a = frame(2.16)
xx = np.arange(len(stat))
z = np.zeros(len(xx))
for cols, lb, c, h in [
    (["encrypt", "admission"], "Encryption and admission", "#7395a8", "////"),
    (["aggregate_certificate"], "Aggregation and certificate", "#515d7f", "..."),
    (["evaluator", "factor"], "Reference and mask setup", "#f1b363", "\\\\"),
    (["proof"], "Masking and proof", "#a5cda6", "...."),
    (["verify"], "Verification and receipt", "#448c82", "////"),
    (["scores"], "Settlement", "#c88054", "---"),
]:
    v = stat[cols].sum(axis=1).values
    a.bar(xx, v, 0.48, bottom=z, color=c, edgecolor="#25323c", lw=0.25, hatch=h, label=lb)
    z += v
for j, v in enumerate(stat.total):
    a.text(j, v + 0.018 * z.max(), f"{v:.1f}", ha="center", fontsize=7.1, fontweight="bold")
a.set_ylim(0, 1.19 * z.max())
a.set_ylabel("Computation time (s)")
a.set_xticks(xx, [str(i) for i in stat.index])
a.set_xlabel("Number of clients")
a.legend(
    loc="upper left", fontsize=6.85, handlelength=1.65, handletextpad=0.48, labelspacing=0.15
)
save(f, a, 8)
# Panel (b) measures one proof across update dimensions. The unit and stages
# differ from the sequential round in panel (a). Error bars are sample SDs.
dims = dat("dimension_summary").sort_values("d")
f, a = frame(1.84)
xx = np.arange(len(dims))
z = np.zeros(len(xx))
for cols, lb, c, h in [
    (["factor_s", "mask_s"], "Mask setup and sampling", "#f1b363", "\\\\"),
    (["prove_s"], "Proof generation", "#a5cda6", "...."),
    (["verify_s"], "Proof verification", "#448c82", "////"),
]:
    vals = dims[cols].sum(axis=1).values
    a.bar(xx, vals, 0.50, bottom=z, color=c, edgecolor="#25323c", lw=0.27, hatch=h, label=lb)
    z += vals
err = dims.total_sd_s.values
a.errorbar(xx, z, yerr=err, fmt="none", ecolor="#26333a", capsize=1.6, capthick=0.6, lw=0.65)
top = max(z + err)
for j, v in enumerate(z):
    a.text(
        j,
        v + err[j] + 0.027 * top,
        f"{v:.2f}" if v < 10 else f"{v:.1f}",
        ha="center",
        fontsize=7.1,
        fontweight="bold",
    )
a.set_ylim(0, 1.20 * top)
a.set_ylabel("Computation time (s)")
a.set_xticks(xx, [f"{u:,}" for u in dims.d])
a.set_xlabel(r"Update dimension $d$")
a.legend(
    loc="upper left", fontsize=7.05, handlelength=1.65, handletextpad=0.48, labelspacing=0.26
)
save(f, a, "8b")
# Fig. 9 uses one observation per partition. The uniform paths coincide.
v = dat("participation")
v = v[(v.scale == 1) & (v.public == 0)]
unit = ["data", "seed", "round"]
baseline = v[v.policy == "Uniform"].set_index(unit + ["patience"])
pcols = ["test", "active", "private", "pool", "spent"]
pd.testing.assert_frame_equal(
    baseline.xs(1, level="patience")[pcols].sort_index(),
    baseline.xs(2, level="patience")[pcols].sort_index(),
)
last = v[v["round"] == 20]
assert not last.duplicated(unit + ["policy", "patience"]).any()
f, a = frame(2.08)
series = [
    ("Uniform", 1, "Uniform", "#978bb6", "////"),
    ("PIFEL", 1, "PIFEL (1)", "#51927f", "...."),
    ("PIFEL", 2, "PIFEL (2)", "#f1b363", r"\\"),
]
for j, (md, p, lb, c, h) in enumerate(series):
    grouped = last[(last.policy == md) & (last.patience == p)].groupby("data").test
    assert (grouped.count().loc[ds] == 5).all()
    xx = x + (j - 1) * 0.263
    mu = grouped.mean().loc[ds].values * 100
    err = grouped.std().loc[ds].values * 100
    a.bar(
        xx,
        mu,
        0.241,
        color=c,
        edgecolor="#4a4555",
        lw=0.4,
        hatch=h,
        label=lb,
        yerr=err,
        capsize=1.8,
        error_kw={"elinewidth": 0.63, "capthick": 0.68},
    )
    for i, y, e in zip(xx, mu, err):
        a.text(i, y + e + 1.3, f"{y:.1f}", ha="center", fontsize=6.85, fontweight="bold")
a.set_ylim(0, 100)
a.set_yticks(np.arange(0, 101, 20))
a.set_xticks(x, ds)
a.set_ylabel("Test accuracy (%)")
a.legend(
    ncol=3,
    loc="upper center",
    handletextpad=0.38,
    handlelength=1.55,
    columnspacing=1.1,
    borderaxespad=0.23,
)
save(f, a, 9)
u = dat("release")
f, a = frame(2.0)
for j, (s, c, mark) in enumerate(zip(ds, ["#4b7d9a", "#bd7242", "#487e68"], ["o", "s", "^"])):
    y = u[u.data == s].groupby("k").delta
    mu = y.mean().values
    e = y.std().values
    idx = np.arange(len(mu))
    a.plot(
        idx,
        mu,
        color=c,
        marker=mark,
        ms=4.0,
        markeredgewidth=0.6,
        markeredgecolor=c,
        markerfacecolor="white",
        label=s,
    )
    a.fill_between(idx, mu - e, mu + e, color=c, alpha=0.19, edgecolor="none")
a.set_xticks(idx, [str(k) for k in sorted(set(u.k))])
a.set_xlabel(r"Sketch dimension $k$")
a.set_ylabel("Increase in cosine similarity")
a.set_ylim(bottom=0)
a.legend(loc="upper left", handlelength=1.9, labelspacing=0.32)
save(f, a, 10)
p0 = dat("reconstruction")
p0["k"] = np.where(p0.k > 256, 99999, p0.k)
ps = p0.groupby(["data", "k"]).psnr.mean().unstack().loc[ds].values
heat(
    ps,
    ["Agg.", "32", "64", "128", "256", "Full"],
    11,
    lambda x: f"{x:.1f}",
    "(dB)",
    np.floor(ps.min()),
    np.ceil(ps.max()),
    1.38,
)
