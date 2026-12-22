"""Replay both detectors with local SQI fixes. No writes to either source tree.

python -B retest_so_sqi.py [--workers 6] [--aligned]
Requires the frozen pressure_bench/verified.json, input files, original model,
PythonWeb and the SO Git objects from the original comparison.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "validation/pressure_bench"
OUT = DATA.with_name("pressure_sqi_retest")
FIX = ROOT / "sqi_fix"
SO = Path(r"E:\IABP-UI_V2.0\UI\IABP_UI_SO")
WEB = Path(r"E:\iabp\PythonWeb")
REV = "6c32a48f"
PARTS = ("core", "extra", "pn", "holdout")


def apply_patch(source: bytes, patch: Path) -> bytes:
    """Apply one unified file diff, matching exact, unambiguous hunk contexts.

    Some local SO files gained a window_shape include after the baseline.
    Allow offsets but never a fuzzy or partial match. Keep source line endings.
    """
    newline = b"\r\n" if b"\r\n" in source else b"\n"
    source = source.replace(b"\r\n", b"\n")
    hunks = re.split(rb"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@[^\n]*\n",
                     patch.read_bytes().replace(b"\r\n", b"\n"), flags=re.M)
    if len(hunks) < 2:
        raise ValueError(f"No hunks in {patch}")
    output = []
    for hunk in hunks[1:]:
        lines = hunk.splitlines(keepends=True)
        before = b"".join(s[1:] for s in lines if s[:1] in (b" ", b"-"))
        after = b"".join(s[1:] for s in lines if s[:1] in (b" ", b"+"))
        if not before or source.count(before) != 1:
            raise ValueError(f"Unmatched or ambiguous context in {patch}: {before[:100]!r}")
        prefix, source = source.split(before, 1)
        output.extend([prefix, after])
    return (b"".join(output) + source).replace(b"\n", newline)


def pinned(path, digest):
    data = path.read_bytes() if path.is_file() else b""
    if sha256(data).hexdigest() != digest and path.is_relative_to(SO):
        spec = REV + ":" + path.relative_to(SO).as_posix()
        data = subprocess.check_output(["git", "--git-dir=" + str(SO / ".git"),
                                        "cat-file", "blob", spec])
        if sha256(data).hexdigest() != digest:
            data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Original SHA-256 mismatch: {path}")
    return data


def patches(aligned):
    return [FIX, FIX / "aligned"] if aligned else [FIX]


def prepare(src, aligned=False):
    manifest = json.loads((DATA / "verified.json").read_text(encoding="utf8"))
    for name in ["so_parity.csv", "cycles.csv.gz", "scores.csv",
                 *(part + ext for part in PARTS for ext in (".csv", ".npz"))]:
        pinned(DATA / name, manifest["output_sha256"][name])
    sources = {}
    for name, digest in manifest["source_sha256"].items():
        original = Path(name)
        if original.is_relative_to(SO):
            dest = src / "SO" / original.relative_to(SO)
        elif original.is_relative_to(WEB):
            dest = src / "PythonWeb" / original.relative_to(WEB)
        elif original.name in {"bench_so_native.cpp", "bench_so_native.py",
                                "bench_so_pressure.py", "bench_so_parity.py"}:
            pinned(ROOT / original.name, digest)
            continue
        else:
            continue
        blob = pinned(original, digest)
        if dest.name in ("abp_sqi.cpp", "unified_sqi.py"):
            for folder in patches(aligned):
                blob = apply_patch(blob, folder / (dest.stem + ".patch"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
        sources[str(dest)] = sha256(blob).hexdigest()
    (src / "PythonWeb/my_django_server/__init__.py").write_bytes(b"")
    return sources


def configure(src):
    os.environ.update(WK3_SO=str(src / "SO"), WK3_PYTHONWEB=str(src / "PythonWeb"),
                      MKL_THREADING_LAYER="SEQUENTIAL", OMP_NUM_THREADS="1",
                      ABP_ANALYSIS_DEVICE="cpu", ABP_UTCN_MODEL_PATH=str(src / "PythonWeb/abp_utcn.pth"))


def replay(workers, aligned, prepare_only):
    out = OUT / "aligned" if aligned else OUT
    expected = prepare(out / "src", aligned)
    if prepare_only:
        return
    configure(out / "src")
    import bench_so_parity as bench
    bench.native._library()
    used = bench.native.provenance()
    used.pop(str(ROOT / "bench_so_native.cpp"))
    if used != expected:
        raise RuntimeError("Loaded sources differ from the verified local copies")
    target = out / "so_parity.csv"
    tmp = target.with_suffix(".tmp")
    with ProcessPoolExecutor(max_workers=workers) as pool, tmp.open(
            "w", encoding="utf-8-sig", newline="") as f:
        writer = None
        for part in PARTS:
            count = 0
            tasks = [(part, i, workers) for i in range(workers)]
            for rows in pool.map(bench.collect, tasks):
                if not rows:
                    continue
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                count += len(rows)
            print(part, count, "route results", flush=True)
    tmp.replace(target)
    inputs = [DATA / "verified.json", Path(__file__), target]
    for folder in patches(aligned):
        inputs.extend([folder / "abp_sqi.patch", folder / "unified_sqi.patch"])
    audit = dict(baseline_revision=REV, source_sha256=used, aligned=aligned,
                 sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in inputs})
    (out / "replay.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    cmd = [sys.executable, "-B", str(ROOT / "summarize_sqi_retest.py")]
    subprocess.run(cmd + (["--aligned"] if aligned else []), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--aligned", action="store_true",
                        help="Add the experimental derivative and first-turn changes in a separate replay")
    args = parser.parse_args()
    replay(args.workers, args.aligned, args.prepare_only)
