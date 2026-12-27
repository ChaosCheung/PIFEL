"""Fetch the original image datasets or verify an existing cache."""

import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

# SHA-256 of the compressed files used in the experiments.
CHECKSUMS = {
    "cifar-10-binary.tar.gz": "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-images-idx3-ubyte.gz-fm": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    "t10k-labels-idx1-ubyte.gz-fm": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-images-idx3-ubyte.gz-fm": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "train-labels-idx1-ubyte.gz-fm": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
}


def sources(name):
    if name == "cifar-10-binary.tar.gz":
        return [
            "https://www.cs.toronto.edu/~kriz/" + name,
            "https://cave.cs.toronto.edu/kriz/" + name,
        ]
    if name.endswith("-fm"):
        original = name.removesuffix("-fm")
        return [
            "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
            + original,
            "https://fashion-mnist.s3.eu-central-1.amazonaws.com/" + original,
        ]
    return [
        "https://storage.googleapis.com/cvdf-datasets/mnist/" + name,
        "https://ossci-datasets.s3.amazonaws.com/mnist/" + name,
    ]


def matches(path, expected):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def ensure(path, checksum, offline):
    if path.is_file():
        if not matches(path, checksum):
            raise SystemExit(f"Checksum mismatch. Check the cached file: {path}")
        print("Verified", path.name)
        return
    if offline:
        raise SystemExit(f"Missing dataset file in offline mode: {path}")
    for url in sources(path.name):
        temp = None
        try:
            print("Downloading", url, flush=True)
            with urllib.request.urlopen(url, timeout=120) as response:
                with NamedTemporaryFile(dir=path.parent, delete=False) as fp:
                    temp = Path(fp.name)
                    shutil.copyfileobj(response, fp)
            if matches(temp, checksum):
                temp.replace(path)
                print("Verified", path.name)
                return
            print("Checksum mismatch:", url, file=sys.stderr)
        except OSError as exc:
            print(exc, file=sys.stderr)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    raise SystemExit(f"Download failed. See docs/experiments.md and place the file at {path}.")


if __name__ == "__main__":
    mode = sys.argv[1]
    folder = Path(os.environ["PIFEL_DATA_DIR"])
    folder.mkdir(parents=True, exist_ok=True)
    for name, checksum in CHECKSUMS.items():
        if mode in ("dimension", "rounds") and name.endswith("-fm"):
            continue
        if mode == "rounds" and name.startswith("cifar"):
            continue
        ensure(folder / name, checksum, "--offline" in sys.argv)
