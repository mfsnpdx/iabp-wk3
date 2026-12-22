"""Cross-check the native CPU replay against PythonWeb on the same SO inputs.

PowerShell after bench_pressure_data.py (and --external for extra):
    $env:MKL_THREADING_LAYER='SEQUENTIAL'
    python -B bench_so_parity.py core pn extra
Pass just core if the optional external windows have not yet been prepared.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

import bench_so_native as native
import bench_so_pressure as web


OUT = Path(__file__).resolve().parent / "validation/pressure_bench"


def rows(part, shard, total):
    with (OUT / f"{part}.csv").open(encoding="utf-8-sig", newline="") as f, \
            np.load(OUT / f"{part}.npz") as data:
        for i, info in enumerate(csv.DictReader(f)):
            if i % total != shard:
                continue
            key = info["window_id"]
            codes = data[key]
            if hashlib.sha256(codes.tobytes()).hexdigest() != info["input_sha256"]:
                raise ValueError(f"Invalid pressure checksum: {key}")
            p = codes / 128.
            actual = native.run_so(p)
            prepared, rejected = native.prepare_so(p)
            # A rejected batch is never sent to PythonWeb.
            expected = web.run_so(prepared) if rejected <= 30 else None
            for branch, result in actual.items():
                ref = expected[branch] if expected else None
                row = dict(part=part, group=info["group"], record=info["record"],
                           window_id=key, route=branch, rejected_blocks=rejected,
                           native_error=result["error"], web_error=ref["error"] if ref else "",
                           web_warnings=ref["warnings"] if ref else "",
                           native_sqi=result["sqi"], web_sqi=ref["sqi"] if ref else None)
                if not ref:
                    state = "batch_rejected"
                elif result["error"] and ref["error"]:
                    state = "both_failed"
                elif result["error"] or ref["error"]:
                    state = "status_mismatch"
                else:
                    state = "paired"
                row["status"] = state
                fields = ("sys", "dia", "dn", "end")
                for k in fields:
                    row["native_" + k] = " ".join(map(str, result[k]))
                    row["web_" + k] = " ".join(map(str, ref[k])) if ref else ""
                row["same_points"] = int(all(result[k] == ref[k] for k in fields)) if state == "paired" else None
                row["same_sqi"] = int(result["sqi"] == ref["sqi"]) if state == "paired" else None
                yield row


def collect(task):
    return list(rows(*task))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", choices=("core", "extra", "pn", "holdout"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    output = OUT / "so_parity.csv"
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            output.with_suffix(".tmp").open("w", encoding="utf-8-sig", newline="") as f:
        writer = None
        for part in args.parts:
            counts = Counter()
            tasks = [(part, k, args.workers) for k in range(args.workers)]
            for collected in pool.map(collect, tasks):
                for row in collected:
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    counts[row["route"], row["status"], row["same_points"], row["same_sqi"]] += 1
                print(part, counts, flush=True)
            print(part, counts, flush=True)
    output.with_suffix(".tmp").replace(output)
