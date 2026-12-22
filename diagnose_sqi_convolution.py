"""Reproduce ABP SQI failures with a one-variable change to PythonWeb.

Run after producing validation/pressure_bench/so_parity.csv. Requires Python
3.13+ for math.fma. In PowerShell use python -B diagnose_sqi_convolution.py.
Only windows on which at least one implementation failed are selected.
The C++ reference here is the saved Windows replay, not an ARM64 run.
"""
from collections import Counter
import csv
import math
from pathlib import Path
import sys
from unittest.mock import patch
import warnings

import numpy as np

from bench_so_pressure import PYTHONWEB


OUT = Path(__file__).resolve().parent / "validation/pressure_bench"


def cpp_mean(x, width):
    """Mirror native/abp_sqi.cpp convolvedMean, including accumulation order."""
    if len(x) == 0:
        raise ValueError("v cannot be empty")
    n = len(x)
    scale = 1.0 / width
    t = np.arange(max(n, width)) + (min(n, width) - 1) // 2
    begin = np.maximum(0, t - width + 1)
    end = np.minimum(n, t + 1)
    aligned_end = begin + (end - begin) // 4 * 4
    # Vectorize over output samples only. Each sum keeps C++ operation order.
    even = np.zeros(len(t))
    odd = np.zeros(len(t))
    scaled = x * scale
    for j in range(0, min(n, width) // 4 * 4, 2):
        use = begin + j < aligned_end
        even[use] += scaled[begin[use] + j]
        odd[use] += scaled[begin[use] + j + 1]
    result = even + odd
    for i in np.flatnonzero(end > aligned_end):
        for j in range(aligned_end[i], end[i]):
            result[i] = math.fma(x[j], scale, result[i])
    return result


def test_window(sqi, signal, width):
    """Use original PythonWeb except for the one requested kernel width."""
    original = sqi._movmean_convolve

    def mean(x, win):
        return cpp_mean(x, win) if win == width else original(x, win)

    with patch.object(sqi, "_movmean_convolve", mean), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sqi.compute_sqi(signal, 1000)
        except ValueError as error:
            return str(error)
    return ""


def main():
    sys.path.insert(0, str(PYTHONWEB))
    try:
        import unified_sqi as sqi
    finally:
        sys.path.pop(0)
    if Path(sqi.__file__).resolve() != PYTHONWEB / "unified_sqi.py":
        raise ImportError(sqi.__file__)
    with (OUT / "so_parity.csv").open(encoding="utf-8-sig", newline="") as fh:
        # The two endpoints use the same SQI, so count each window once.
        rows = [r for r in csv.DictReader(fh) if r["route"] == "legacy" and
                r["status"] in ("both_failed", "status_mismatch")]
    if not rows:
        raise ValueError("No failed windows in the parity export")
    counts = Counter()
    mismatches = []
    for part in sorted({r["part"] for r in rows}):
        with np.load(OUT / f"{part}.npz") as signals:
            for r in (x for x in rows if x["part"] == part):
                if int(r["rejected_blocks"]):
                    raise ValueError("Use the host-prepared signal for rejected blocks")
                signal = signals[r["window_id"]].astype(float).tolist()
                web = r["web_error"].removeprefix("ValueError: ")
                native = r["native_error"]
                actual = tuple(test_window(sqi, signal, w) for w in (None, 50, 20))
                if actual != (web, native, web):
                    mismatches.append((r["window_id"], actual, (web, native, web)))
                counts[(bool(native), bool(web), *map(bool, actual))] += 1
    print("Failed flags in order: native, web, replay web, replace only 50, replace only 20")
    for flags, count in sorted(counts.items()):
        print(*map(int, flags), "windows", count)
    print("Selected windows", len(rows), "unexpected outcomes", len(mismatches))
    if mismatches:
        raise AssertionError(mismatches[:5])


if __name__ == "__main__":
    main()
