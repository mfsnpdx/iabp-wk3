"""Compare SO assessAbpQuality on the first 5,000 protocol samples of each frozen window.

PowerShell: python -B retest_sqi_5000.py [--baseline-only]
Requires x64 MSVC and the five-second SO working tree. The original and patched
translation units compile in private temporary directories. This exercises only
the native SQI, without resampling, block replacement, landmarks or SO decisions.
"""
import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
import csv
import ctypes as ct
from _ctypes import FreeLibrary
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parent
SO = Path(os.environ.get("WK3_SO", r"E:\IABP-UI_V2.0\UI\IABP_UI_SO")).resolve()
SRC = SO / "components/local_algorithm"
SOURCE = "native/abp_sqi.cpp"
FILES = (SOURCE, "native/abp_sqi.h", "native/abp_sqi_coefficients.inc", "src/window_shape.h")
BASE = ROOT / "validation/pressure_bench"
OUT = ROOT / "validation/pressure_sqi_retest/5000"
N = 5000

WRAPPER = r"""
#include "native/abp_sqi.h"
#include "src/window_shape.h"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
using namespace iabp::local_algorithm;
static_assert(shape::samples == 5000 && shape::sampleRate == 1000);
extern "C" __declspec(dllexport) int assess(
    const double* x, double* mean, double* scores, char* error) {
    try {
        const std::vector<double> signal(x, x + shape::samples);
        const auto quality = native::assessAbpQuality(signal, false);
        if (quality.scores.size() > shape::samples)
            throw std::runtime_error("unexpected number of SQI scores");
        *mean = quality.mean;
        std::copy(quality.scores.begin(), quality.scores.end(), scores);
        return static_cast<int>(quality.scores.size());
    } catch (const std::exception& e) {
        std::snprintf(error, 512, "%s", e.what());
        return -1;
    }
}
"""


def digest(raw):
    return sha256(raw).hexdigest()


def compiler_env():
    if shutil.which("cl.exe"):
        return dict(os.environ)
    try:
        from setuptools._distutils.compilers.C.msvc import _get_vc_env
    except ImportError:
        from setuptools._distutils._msvccompiler import _get_vc_env
    return {k.upper(): v for k, v in _get_vc_env("x64").items()}


@contextmanager
def build(files, env, out):
    with TemporaryDirectory(dir=out) as tmp:
        directory = Path(tmp)
        for name, source in files.items():
            path = directory / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(source)
        (directory / "bridge.cpp").write_text(WRAPPER, encoding="utf8")
        cmd = [shutil.which("cl.exe", path=env["PATH"]), "/nologo", "/std:c++20",
               "/O2", "/fp:precise", "/EHsc", "/utf-8", "/LD", SOURCE, "bridge.cpp",
               "/Fe:check.dll"]
        subprocess.run(cmd, cwd=directory, env=dict(env, TEMP=tmp, TMP=tmp), check=True)
        dll = ct.CDLL(str(directory / "check.dll"))
        try:
            arr = np.ctypeslib.ndpointer(np.float64, shape=(N,), flags="C_CONTIGUOUS")
            dll.assess.argtypes = [arr, ct.POINTER(ct.c_double), arr, ct.c_char_p]
            dll.assess.restype = ct.c_int
            yield dll.assess
        finally:
            FreeLibrary(dll._handle)


def evaluate(fn, signal):
    mean, error = ct.c_double(), ct.create_string_buffer(512)
    scores = np.empty(N, dtype=np.float64)
    count = fn(signal, ct.byref(mean), scores, error)
    if count < 0:
        return error.value.decode("utf8", errors="replace"), None, []
    values = scores[:count]
    if not np.isfinite(mean.value) or mean.value < 0 or not np.isfinite(values).all():
        raise ValueError("Nonfinite or invalid SQI")
    return "", mean.value, values.tolist()


def inputs():
    manifest = json.loads((BASE / "verified.json").read_text(encoding="utf8"))
    seen = set()
    for part in ("core", "pn", "extra", "holdout"):
        archive, table = BASE / (part + ".npz"), BASE / (part + ".csv")
        for path in (archive, table):
            if digest(path.read_bytes()) != manifest["output_sha256"][path.name]:
                raise ValueError(f"Benchmark file changed: {path}")
        with np.load(archive) as data, table.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                key = row["window_id"]
                raw = data[key]
                if key in seen or raw.shape != (6400,) or digest(raw.tobytes()) != row["input_sha256"]:
                    raise ValueError(f"Duplicate or changed input {key}")
                seen.add(key)
                # SO serializes the integer protocol words as float, received as double.
                x = raw[:N].astype(np.float32).astype(np.float64)
                if not np.array_equal(x, raw[:N]):
                    raise ValueError(f"Unexpected loss of precision on {key}")
                yield dict(part=part, group=row["group"], record=row["record"], window_id=key,
                           range_mmHg=float(np.ptp(x) / 128), sha256_5000=digest(raw[:N].tobytes())), x
    if len(seen) != manifest["inputs"]:
        raise ValueError("Unexpected number of benchmark windows")


def summarize(rows, variants):
    stats = {"windows": len(rows)}
    for name in variants:
        errors = Counter(r[name+"_error"] for r in rows if r[name+"_error"])
        means = [r[name+"_mean"] for r in rows if not r[name+"_error"]]
        stats[name] = dict(failures=sum(errors.values()), reasons=dict(errors),
                           mean_zero=means.count(0), ge05=sum(x >= 0.5 for x in means))
    if "new" in variants:
        pairs = [r for r in rows if not r["old_error"] and not r["new_error"]]
        fixed = [r for r in rows if r["old_error"] and not r["new_error"]]
        delta = [abs(r["old_mean"] - r["new_mean"]) for r in pairs]
        stats.update(paired=len(pairs), means_changed=sum(v != 0 for v in delta),
                     scores_changed=sum(r["old_scores"] != r["new_scores"] for r in pairs),
                     max_abs_delta=max(delta, default=None),
                     ge05_lost=sum(r["new_mean"] < 0.5 <= r["old_mean"] for r in pairs),
                     ge05_gained=sum(r["old_mean"] < 0.5 <= r["new_mean"] for r in pairs),
                     recovered=len(fixed), recovered_ge05=sum(r["new_mean"] >= .5 for r in fixed),
                     new_failures=sum(not r["old_error"] and bool(r["new_error"]) for r in rows))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--aligned", action="store_true")
    args = parser.parse_args()
    out = OUT.parent / "aligned/5000" if args.aligned else OUT
    out.mkdir(parents=True, exist_ok=True)
    files = {name: (SRC / name).read_bytes() for name in FILES}
    versions = {"old": files}
    if not args.baseline_only:
        from retest_so_sqi import apply_patch, patches
        fixed = files[SOURCE]
        hashes = {}
        for folder in patches(args.aligned):
            patch = folder / "abp_sqi.patch"
            fixed = apply_patch(fixed, patch)
            hashes[str(patch.relative_to(ROOT))] = digest(patch.read_bytes())
        if fixed == files[SOURCE]:
            raise ValueError("Patch did not change the five-second SQI source")
        versions["new"] = {**files, SOURCE: fixed}
    env = compiler_env()
    rows = []
    with ExitStack() as stack:
        variants = {name: stack.enter_context(build(src, env, out)) for name, src in versions.items()}
        for row, signal in inputs():
            for tag, fn in variants.items():
                error, mean, scores = evaluate(fn, signal)
                row[tag+"_error"] = error
                row[tag+"_mean"] = mean
                row[tag+"_scores"] = json.dumps(scores, separators=(",", ":"), allow_nan=False)
            rows.append(row)
    filename = "baseline.csv" if args.baseline_only else "windows.csv"
    with (out / filename).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(source=str(SRC), source_sha256={k: digest(v) for k, v in files.items()},
                  compiler=shutil.which("cl.exe", path=env["PATH"]), script_sha256=digest(Path(__file__).read_bytes()),
                  table_sha256=digest((out / filename).read_bytes()), input_samples=N, integral_input=False,
                  all=summarize(rows, versions),
                  range_lt_1_mmHg=summarize([r for r in rows if r["range_mmHg"] < 1], versions),
                  constant=summarize([r for r in rows if not r["range_mmHg"]], versions),
                  groups={k: summarize([r for r in rows if r["group"] == k], versions)
                          for k in sorted({r["group"] for r in rows})})
    if not args.baseline_only:
        result.update(patch_sha256=hashes, patched_sha256=digest(fixed))
    (out / ("baseline.json" if args.baseline_only else "summary.json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    for key in ("all", "range_lt_1_mmHg", "constant"):
        print(key, result[key])


if __name__ == "__main__":
    main()
