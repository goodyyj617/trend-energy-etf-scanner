"""How long lab/opportunity_study.scan takes and how much memory it needs, on MADE-UP prices of the size of group 0.

    python scripts/opportunity_cost.py [every]      # every = 1: all days; 20: one base day in 20
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import opportunity_study as op

NAMES, ROWS, SESSIONS = 1030, 1_553_698, 7553                      # C-08: names and eligible days of group 0, 1994-2023


def peak_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        import ctypes
        from ctypes import wintypes as w

        class M(ctypes.Structure):
            _fields_ = [("cb", w.DWORD), ("faults", w.DWORD)] + [(k, ctypes.c_size_t) for k in ("peak", "now", "a", "b", "c", "d", "e", "f")]
        m = M()
        m.cb = ctypes.sizeof(m)
        get = ctypes.windll.kernel32.K32GetProcessMemoryInfo
        get.argtypes = [w.HANDLE, ctypes.POINTER(M), w.DWORD]
        ctypes.windll.kernel32.GetCurrentProcess.restype = w.HANDLE
        get(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(m), m.cb)
        return m.peak / 2**20


def main(every: int) -> None:
    r = np.random.default_rng(0)
    share = r.exponential(1, NAMES)
    days = np.clip(share / share.sum() * ROWS, 5, SESSIONS - 60).astype(int)
    days = np.minimum((days * ROWS / days.sum()).astype(int), SESSIONS - 60)
    start, spent, rows, size = peak_mb(), 0.0, 0, 0
    for n in days:
        T = n + 60
        c = 20 * np.exp(np.cumsum(r.standard_t(4, T) * .021)).astype("float32")
        o = np.r_[c[:1], c[:-1]] * np.exp(r.normal(0, .005, T)).astype("float32")
        h, l = np.maximum(o, c) * 1.01, np.minimum(o, c) * .99
        a = time.perf_counter()
        x = op.scan(o, h, l, c, np.arange(0, n, every))
        for drop in (.1, .2, .3):
            op.rises(c, drop, .3)
        spent += time.perf_counter() - a
        rows += len(x["seen"])
        size += sum(v.nbytes for k, v in x.items() if k != "curve_above")
    print(f"every {every}: {rows:,} base days, {rows * op.SPAN * 3 / 1e9:.2f} billion prices read, {spent:.1f} s, one process, peak {peak_mb():.0f} MB (start {start:.0f}), "
          f"{len(x) - 1} columns, {size / 2**20:.0f} MB if every row is kept, full paths would be {rows * op.SPAN * 3 * 4 / 2**30:.1f} GB")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
