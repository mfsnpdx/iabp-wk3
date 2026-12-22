"""Select local external pressure windows without consulting detector outputs.

Run with python -B bench_pressure_external.py. Each WFDB II segment, IV study
(longest calibrated pressure segment, ties by segment name, ABP/ART/Ao), or
VitalDB case (FEM when listed, else ART) contributes up to three windows.
The nominal starts are at 25%, 50% and 75% of that source's duration. Search
the nearest disjoint 6.4 s grid in each slot, earlier first, up to 5 minutes.
Only an engineering screen is applied: finite, 0 < p <= 350 mmHg, range >= 5
mmHg and median >= 20 mmHg. These are unannotated, selectively sampled traces.
start is zero-based within the named source, not within the whole IV study.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys

import numpy as np
import wfdb

BASE = Path("E:/心电数据库原始版本/01_公开标准心电数据库")
HERE = Path(__file__).resolve().parent
VITAL_READER = HERE / ".repro-env/inspection/sqi-vital-reader"
SLOTS = (0.25, 0.5, 0.75)
SECONDS = 6.4


def manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def tasks(base):
    v = base / "VitalDB_ECG_ABP_Subset_v1.0.0"
    for case in manifest(v / "subset_200_manifest.csv"):
        n = case["caseid"]
        fem = "SNUADC/FEM" in case["snuadc_tracks"].split(";")
        yield "vital_fem" if fem else "vital_art", n, v / "vital_files" / f"{n}.vital", base
    m = base / "MIMIC_IV_Waveform_Subset_v0.1.0"
    for study in manifest(m / "subset_ecg_abp_manifest.csv"):
        folder = m / study["study_dir"]
        yield "mimic4", folder.name, folder, base
    for subset in ("MIMIC_II_28_Subset", "MIMIC_II_ECG_ABP_11"):
        for h in sorted((base / "MIMIC_II_Waveform_Database" / subset).rglob("*.hea")):
            yield "mimic2", h.stem, h, base


def vital_source(path, group):
    if VITAL_READER.is_dir() and str(VITAL_READER) not in sys.path:
        sys.path.insert(0, str(VITAL_READER))
    import vitaldb

    channel = "SNUADC/FEM" if group == "vital_fem" else "SNUADC/ART"
    if not path.is_file():
        raise FileNotFoundError(path)
    v = vitaldb.VitalFile(str(path), track_names=[channel])
    t = v.trks[channel]
    if t.unit != "mmHg" or t.srate != 500 or not t.recs:
        raise ValueError("missing or unexpected VitalDB track")
    data = v.to_numpy([channel], 1 / t.srate)[:, 0]
    return path, channel, float(t.srate), len(data), lambda lo, hi: data[lo:hi]


def wfdb_source(path):
    headers = sorted(path.glob(f"{path.name}_*.hea")) if path.is_dir() else [path]
    options = []
    for h in headers:
        hdr = wfdb.rdheader(str(h.with_suffix("")))
        if not hdr.sig_len:
            continue
        for channel in ("ABP", "ART", "Ao"):
            if hdr.sig_name.count(channel) != 1:
                continue
            k = hdr.sig_name.index(channel)
            if hdr.units[k] != "mmHg":
                continue
            spf = hdr.samps_per_frame[k]
            options.append((hdr.sig_len / hdr.fs, h, channel, k, hdr.fs * spf, hdr.sig_len * spf, spf))
    if not options:
        raise ValueError("no calibrated ABP/ART/Ao segment")
    _, h, channel, k, fs, length, spf = max(options, key=lambda o: o[0])

    def read(lo, hi):
        # Smooth_frames would average two pressure samples per MIMIC-IV frame.
        r = wfdb.rdrecord(str(h.with_suffix("")), channels=[k], smooth_frames=False,
                          sampfrom=lo // spf, sampto=(hi + spf - 1) // spf)
        p = r.e_p_signal[0] if r.e_p_signal is not None else r.p_signal[:, 0]
        return p[lo % spf:lo % spf + hi - lo]

    return h, channel, float(fs), length, read


def candidates(length, fs, i):
    n = round(SECONDS * fs)
    anchor = round(length * SLOTS[i])
    # Give each slot a distinct region bounded by the midpoints of anchors.
    lo = round(length * (SLOTS[i] - 0.125)) if i else 0
    hi = round(length * (SLOTS[i] + 0.125)) if i + 1 < len(SLOTS) else length
    for d in range(int(300 * fs // n) + 1):
        for step in ((-d, d) if d else (0,)):
            start = anchor + step * n
            if lo <= start and start + n <= hi:
                yield start, step


def usable(x):
    return (np.isfinite(x).all() and x.min() > 0 and x.max() <= 350
            and np.ptp(x) >= 5 and np.median(x) >= 20)


def select(task):
    group, record, path, base = task
    meta = dict(group=group, record=record, fs="", channel="", source=path.relative_to(base).as_posix())
    try:
        source, channel, fs, length, read = (vital_source(path, group) if group.startswith("vital")
                                               else wfdb_source(path))
    except Exception as e:
        return [(dict(**meta, window_id=f"{group}_{record}_error", reason=f"{type(e).__name__}: {e}"), None)]
    meta.update(channel=channel, fs=fs, source=source.relative_to(base).as_posix())
    result = []
    n = round(SECONDS * fs)
    for i, fraction in enumerate(SLOTS):
        row = dict(**meta, window_id=f"{group}_{record}_{i+1}", anchor_fraction=fraction,
                   reason="no usable window in slot", checked=0)
        x = None
        try:
            for start, step in candidates(length, fs, i):
                row["checked"] += 1
                raw = read(start, start+n)
                if len(raw) != n:
                    raise ValueError(f"short read at {start}")
                if usable(raw):
                    x = np.asarray(raw, dtype=np.float64).copy()
                    row.update(reason="", start=start, start_s=start/fs, shift_windows=step)
                    break
        except Exception as e:
            row["reason"] = f"{type(e).__name__}: {e}"
        result.append((row, x))
    return result


def verify(out):
    rows = list(manifest(out / "external.csv"))
    ok = [r for r in rows if not r["reason"]]
    seen = {}
    with np.load(out / "external.npz") as data:
        if len(ok) != len(data.files) or {r["window_id"] for r in ok} != set(data.files):
            raise ValueError("CSV and waveform inventory differ")
        for row in ok:
            key = row["window_id"]
            x = data[key]
            if x.shape != (round(SECONDS * float(row["fs"])),) or not usable(x):
                raise ValueError(f"invalid stored waveform {key}")
            start = int(row["start"])
            if start < seen.get(row["source"], 0):
                raise ValueError(f"overlapping window {key}")
            seen[row["source"]] = start + len(x)
    return len(ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=HERE / "validation/pressure_bench")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    work = list(tasks(args.base))
    if Counter(g for g, *_ in work) != Counter(mimic2=40, mimic4=63, vital_fem=88, vital_art=112):
        raise ValueError(f"unexpected inventory: {Counter(g for g, *_ in work)}")
    rows, windows = [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(select, work), 1):
            for row, x in result:
                rows.append(row)
                if x is not None:
                    windows[row["window_id"]] = x
            if i % 25 == 0:
                print(f"{i}/{len(work)} sources, {len(windows)} valid windows", flush=True)
    if len({r["window_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate window ID")
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out / "external.npz", **windows)
    columns = ["group", "record", "window_id", "fs", "start", "channel", "reason",
               "source", "anchor_fraction", "start_s", "shift_windows", "checked"]
    with (args.out / "external.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{verify(args.out)} windows verified")
    print(Counter((r["group"], r["reason"]) for r in rows))


if __name__ == "__main__":
    main()
