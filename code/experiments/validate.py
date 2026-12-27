"""Independent receipt checks and file audit for this release."""

import collections
import csv
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

root = Path.cwd()
raw = Path("raw")
counts = collections.Counter()
assert (
    len(list(raw.glob("*.json"))) == 27
    and len(list(raw.glob("bench_*.json"))) == 12
    and len(list(raw.glob("*.csv"))) == 225
)
charge = 0
obs = 0
for f in sorted(raw.glob("*.csv")):
    ds, kind = f.stem.split("_")[:2]
    counts[kind] += 1
    if kind not in {"honest", "mixed", "policy", "sensitivity"}:
        continue
    r = collections.defaultdict(list)
    with f.open() as inp:
        for row in csv.DictReader(inp):
            r[row["round"], row.get("k")].append(row)
    assert len(r) == (80 if kind == "honest" else 20), f
    for key, L in r.items():
        assert len(L) == 20 and len(set(q.get("id", q.get("client")) for q in L)) == 20
        z = [Decimal(q.get("score", q.get("projected"))) for q in L]
        assert all(
            -1 <= v <= 1 and (q.get("type", q.get("action")) != "Zero" or v == 0)
            for q, v in zip(L, z)
        )
        S = [max(0, s - Decimal("0.1")) for s in z]
        if L[0].get("policy") == "Uniform":
            S = [int(q["action"] != "Idle") for q in L]
        den = Decimal(sum(S))
        for s, q in zip(S, L):
            actual = Decimal(q.get("payment", q.get("reward")))
            val = Decimal(s) / den if den else Decimal(0)
            assert abs(actual - val) < Decimal("1e-12"), (f, key, val, actual)
            if "net" in q:
                assert abs(actual - Decimal(q["cost"]) - Decimal(q["net"])) < Decimal("1e-12")
            obs += 1
        charge += 1
assert obs == 90000 and charge == 4500, (obs, charge)
from dim_report import read

read()
for f in raw.glob("bench_*.json"):
    m = json.loads(f.read_text())
    assert m["accepted"] == m["n"] and m["lam"] == 60 and m["d"] == 170 and m["k"] == 32
    assert m["t"] == math.ceil(0.6 * m["n"]) and m["beta"] == m["repeat"]
    assert f.name == f"bench_{m['n']}_{m['repeat']}.json"
    for name in ("sid", "rd", "state", "beacon", "eval_digest"):
        assert len(bytes.fromhex(m[name])) == 32
    ids = b"".join(m[key].to_bytes(32, "little") for key in ("n", "lam", "k", "repeat"))
    assert hashlib.sha256(b"PIFEL-CPU" + ids).hexdigest() == m["sid"]
    residual = m["total"] - sum(
        m[k]
        for k in [
            "encrypt",
            "admission",
            "aggregate_certificate",
            "evaluator",
            "factor",
            "proof",
            "verify",
            "scores",
        ]
    )
    assert 0 <= residual < 0.5, (f, residual)
print(
    "Verified",
    obs,
    "client credits in",
    charge,
    "round/configuration groups and 12 sequential plus 15 dimension timing records.",
)
print("CSV count by cohort", dict(counts))
