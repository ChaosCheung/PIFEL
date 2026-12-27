"""Additional 50-client repetitions and process peak memory."""

import ctypes
import json
import os
import sys
from pathlib import Path

import benchlib as fl
from roundbench import one


def peak():
    if os.name == "nt":
        from ctypes import wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD)] + [
                (k, ctypes.c_size_t) for k in ["peak", "ws", "a", "b", "c", "d", "e", "f"]
            ]

        t = PMC()
        t.cb = ctypes.sizeof(t)
        assert ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(t), t.cb
        )
        return t.peak
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


if __name__ == "__main__":
    fl.N = 50
    data = fl.data(fl.load(0), 0, 1, "honest")
    assert len(data[0]) == 50
    for rep in range(1, 4):
        z = one(50, 60, 32, rep, data)
        z["peak_bytes"] = peak()
        print(json.dumps(z), flush=True)
        Path(f"raw/bench_50_{rep}.json").write_text(json.dumps(z))
