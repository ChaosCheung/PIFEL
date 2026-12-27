"""Audit the dimension sweep, then derive the two CSVs and the LaTeX rows.
No local model, compiled library or network access is needed for this report.
"""

import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path.cwd()
DIMS = (170, 1000, 5000, 12730, 49338)
TIMES = ("factor_s", "mask_s", "prove_s", "verify_s", "total_s")
MIB = 1 << 20


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(directory=ROOT):
    raw = directory / "raw"
    files = {f.name for f in raw.glob("dim_*.json")}
    expect = {f"dim_{d}_{s}.json" for d in DIMS for s in range(1, 4)}
    check(files == expect, sorted(files ^ expect))
    rows = []
    for d in DIMS:
        i = 2 if d == 49338 else 0
        for seed in (1, 2, 3):
            f = raw / f"dim_{d}_{seed}.json"
            data = f.read_bytes()
            r = json.loads(data)
            check(
                (r["d"], r["dataset"], r["seed"], r["round"], r["client"], r["full"])
                == (d, "CIFAR-10" if i == 2 else "MNIST", seed, 1, 0, d in (12730, 49338)),
                f,
            )
            check(
                (r["s"], r["k"], r["lam"], r["scale"], r["workers"]) == (4, 128, 60, 10**6, 12),
                f,
            )
            check(
                r["encrypted"] == r["verified"] == 60 * d
                and 0 < r["ones"] <= 60
                and 0 < r["rank"] <= 128
                and r["proof_bytes"] == 128 * 60 * d,
                f,
            )
            check(
                r["peak_bytes"] >= r["peak_before_bytes"] > 0
                and r["peak_bytes"] > r["proof_bytes"],
                f,
            )
            check(all(math.isfinite(r[k]) and r[k] > 0 for k in TIMES), f)
            check(math.isclose(sum(r[k] for k in TIMES[:-1]), r["total_s"], abs_tol=1e-9), f)
            check(
                r["plain_projected_hash"] == r["mask_projected_hash"]
                and r["score"] == r["direct_score"]
                and abs(r["score"]) <= 1,
                f,
            )
            if r["full"]:
                with (raw / f"{i}_honest_{seed}.csv").open(newline="") as stream:
                    rec = next(
                        a
                        for a in csv.DictReader(stream)
                        if (a["round"], a["id"], a["k"]) == ("1", "0", "128")
                    )
                check(r["score"] == r["archived_score"] == float(rec["projected"]), f)
            else:
                check(r["archived_score"] is None, f)
            r["measurement_sha256"] = hashlib.sha256(data).hexdigest()
            rows.append(r)
    for k in ("input_hash", "proof_hash", "context_hash"):
        check(len({r[k] for r in rows}) == len(rows) and all(len(r[k]) == 64 for r in rows), k)
    return rows


def aggregate(rows):
    result = []
    for d in DIMS:
        group = [r for r in rows if r["d"] == d]
        check(len(group) == 3, d)
        a = group[0]
        rec = dict(
            d=d,
            dataset=a["dataset"],
            full=a["full"],
            k=a["k"],
            lam=a["lam"],
            workers=a["workers"],
            runs=len(group),
        )
        for c in TIMES:
            rec[c] = st.mean(r[c] for r in group)
        rec["total_sd_s"] = st.stdev(r["total_s"] for r in group)
        rec["peak_MiB"] = max(r["peak_bytes"] for r in group) / MIB
        rec["proof_bytes"] = a["proof_bytes"]
        rec["proof_MiB"] = a["proof_bytes"] / MIB
        result.append(rec)
    return result


def latex(summary):
    def line(r):
        cells = [f"{r['d']:,}".replace(",", "{,}")]
        cells.extend(f"{r[c]:.3f}" for c in TIMES[:-1])
        cells.extend(
            [
                "$" + f"{r['total_s']:.2f}" + r"\pm" + f"{r['total_sd_s']:.2f}$",
                f"{r['peak_MiB']:.1f}",
                f"{r['proof_MiB']:.2f}",
            ]
        )
        return " & ".join(cells) + r"\\"

    return "\n".join(line(r) for r in summary)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.9f}" if isinstance(v, float) else v) for k, v in r.items()})


def report(directory=ROOT):
    rows = read(directory)
    summary = aggregate(rows)
    write_csv(directory / "dimension_runs.csv", rows)
    write_csv(directory / "dimension_summary.csv", summary)
    print("Checked 15 proof timing records and matched six full-model scores.")
    print(latex(summary))
    return summary


if __name__ == "__main__":
    report()
