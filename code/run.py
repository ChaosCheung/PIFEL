"""Entry point for the PIFEL experiments. Run with Python 3.12."""

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "experiments"
RECORDS = ROOT / "records"
OUTPUTS = ROOT / "results"
COMMANDS = {
    "report": "rebuild all plots and tables from archived measurements",
    "check": "check the archive, individual payments and local protocol operations",
    "build": "compile the C++ trainer and the C implementation for the dimension sweep",
    "replay": "train on three datasets and compare 6,000 client records at k=128",
    "rounds": "time the sequential rounds of Fig. 8(a)",
    "dimension": "measure single-client proofs for Fig. 8(b)",
    "repeat": "run all experiments and construct a new report",
}


def run(folder, script, *args):
    print(f"\n[{script}]", flush=True)
    subprocess.run(
        [sys.executable, "-u", str(SCRIPTS / script), *map(str, args)], cwd=folder, check=True
    )


def unpack(folder, selected=None):
    """Only write validated members listed in the per-file manifest."""
    manifest = {}
    for line in (RECORDS / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if not (
            re.fullmatch(r"[a-f0-9]{64}", digest)
            and re.fullmatch(r"raw/[A-Za-z0-9_.-]+\.(csv|json)", name)
            and name not in manifest
        ):
            raise ValueError(f"Invalid measurement entry: {name}")
        manifest[name] = digest
    if len(manifest) != 252:
        raise ValueError("Expected 252 archived measurements")
    raw = folder / "raw"
    raw.mkdir(exist_ok=True)
    with ZipFile(RECORDS / "measurements.zip") as archive:
        if sorted(archive.namelist()) != sorted(manifest):
            raise ValueError("Archive and SHA256SUMS.txt disagree")
        for name, digest in manifest.items():
            content = archive.read(name)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {name}")
            if selected is None or name in selected:
                (folder / name).write_bytes(content)
    print(f"Verified {len(manifest)} SHA-256 checksums.", flush=True)


def report(folder):
    for script in ("validate.py", "summarize.py", "checks.py", "tables.py", "figures.py"):
        run(folder, script)


def check_native(mode):
    libs = {
        "replay": ["reftrainer"],
        "dimension": ["reftrainer", "proofblock"],
        "repeat": ["reftrainer", "proofblock"],
    }
    ext = ".dll" if os.name == "nt" else ".so"
    for name in libs.get(mode, []):
        if not (ROOT / "build" / (name + ext)).is_file():
            raise SystemExit(f"Missing {name}{ext}. Run 'python run.py build' first.")


def new_run(mode):
    """Keep previous results, even after an interrupted measurement."""
    OUTPUTS.mkdir(exist_ok=True)
    out = OUTPUTS / mode
    index = 1
    while out.exists():
        index += 1
        out = OUTPUTS / f"{mode}-{index}"
    out.mkdir()
    (out / "raw").mkdir()
    print(f"Output directory: {out}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  {key:11} {value}" for key, value in COMMANDS.items()),
    )
    parser.add_argument("command", choices=COMMANDS, default="report", nargs="?")
    parser.add_argument(
        "--data", type=Path, default=ROOT / "data", help="dataset cache directory"
    )
    parser.add_argument("--offline", action="store_true", help="only use cached datasets")
    args = parser.parse_args()
    mode = args.command
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
        raise SystemExit("Run without -O or PYTHONOPTIMIZE so all checks remain active.")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if mode == "build":
        run(ROOT, "build.py")
        return
    if mode == "check":
        with TemporaryDirectory() as folder:
            unpack(Path(folder))
            run(folder, "validate.py")
            run(folder, "selfcheck.py")
        return

    check_native(mode)
    if mode != "report":
        os.environ["PIFEL_DATA_DIR"] = str(args.data.resolve())
        run(ROOT, "datasets.py", mode, *(["--offline"] if args.offline else []))
    out = new_run(mode)
    if mode == "report":
        unpack(out)
        report(out)
    elif mode == "replay":
        unpack(out, {f"raw/{i}_honest_{s}.csv" for i in range(3) for s in range(1, 6)})
        run(out, "replay.py")
    elif mode == "rounds":
        run(out, "roundbench.py")
        run(out, "fifty.py")
    elif mode == "dimension":
        unpack(out, {f"raw/{i}_honest_{s}.csv" for i in (0, 2) for s in (1, 2, 3)})
        for script in ("dim_inputs.py", "dimension.py", "dim_report.py"):
            run(out, script)
    elif mode == "repeat":
        for i in range(3):
            for script in ("service_eval.py", "audit.py", "release_stats.py", "sensitivity.py"):
                run(out, script, i)
        for script in ("roundbench.py", "fifty.py", "dim_inputs.py", "dimension.py"):
            run(out, script)
        report(out)
    print(f"\nResults: {out}")


if __name__ == "__main__":
    main()
