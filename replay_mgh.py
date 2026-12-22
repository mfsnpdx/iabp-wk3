"""Replay the existing windows in the local MGH/MF IABP subset archive."""

import argparse
from collections import defaultdict
import csv
from itertools import groupby
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb

from detect_dn import wfdb_input
from wave_dn import Config, Detector


# WFDB beat symbols; omit unclassifiable/annotation-only/nonconducted events.
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/f")
WINDOWS = "mgh_iabp/figures/by_patient/plot-windows.csv"


def save_rows(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot_window(path, p, trace, fs, start, r_indices):
    t = (np.arange(len(p)) - start) / fs
    fig, (ax, flow_ax) = plt.subplots(2, 1, figsize=(11, 5.7), sharex=True,
                                      layout="constrained")
    ax.plot(t, p, color="#83959a", lw=1, label="Recorded ART")
    ax.plot(t, trace.filtered_pressure, color="#183c4c", lw=1.2, label="Causal 15 Hz filter")
    for r in r_indices[r_indices >= start]:
        ax.axvline(t[r], color="#848484", alpha=0.35, linestyle=":")
    ax.set(ylabel="Pressure (mmHg)", title="MGH014 at 15 min | pressure-only | dotted lines: annotated beats")
    flow_ax.plot(t, trace.flow, color="#185749", lw=1.3, label="Model flow")
    flow_ax.axhline(0, color="#737373", lw=0.6)
    for kind, marker, color, label in [
        ("prediction", "^", "#c45114", "20% downcrossing"),
        ("dn", "o", "#2958a5", "First negative valley")]:
        idx = [e.sample for e in trace.events if e.kind == kind and e.sample >= start]
        flow_ax.scatter(t[idx], trace.flow[idx], marker=marker, color=color, label=label, zorder=4)
        ax.scatter(t[idx], p[idx], marker=marker, color=color, s=22, zorder=4)
    flow_ax.set(xlabel="Time in selected window (s)", ylabel="Model flow (mL/s, uncalibrated)",
                xlim=(0, t[-1]))
    for panel in (ax, flow_ax):
        panel.legend(loc="upper right", fontsize=8, ncol=3)
        panel.grid(axis="y", alpha=0.15)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def replay_window(path, channel, window, dest):
    fs = wfdb.rdheader(str(path)).fs
    begin = round(float(window["start_min"]) * 60 * fs)
    end = begin + round(float(window["duration_seconds"]) * fs)
    first = max(0, begin - round(12 * fs))
    fs, chunks = wfdb_input(path, channel, first, end)
    pressure = np.concatenate([p for p, _ in chunks])
    ann = wfdb.rdann(str(path), "ari", sampfrom=first, sampto=end - 1)
    beats = np.unique([s - first for s, kind in zip(ann.sample, ann.symbol)
                       if kind in BEAT_SYMBOLS]).astype(int)
    mask = np.zeros(len(pressure), dtype=bool)
    mask[beats] = True
    warm = begin - first
    stats, details = [], []
    for mode in ("pressure_only", "ari_gated"):
        gated = mode == "ari_gated"
        model = Detector(Config(fs, external_cycles=gated))
        trace = model.process(pressure, mask if gated else None)
        events = trace.events + model.finish()
        grouped = defaultdict(dict)
        for e in events:
            grouped[e.beat][e.kind] = e
        cohort = [row for row in grouped.values() if row["upstroke"].emitted_sample >= warm]
        intervals = []
        for row in cohort:
            if "prediction" in row and "dn" in row:
                intervals.append(1000 * (row["dn"].sample - row["prediction"].emitted_sample) / fs)
        # Count model valleys per complete annotated R-R interval, including
        # a valley belonging to an upstroke accepted just before this window.
        dn = np.array([e.sample for e in events if e.kind == "dn"], dtype=int)
        inside = beats[beats >= warm]
        counts = [np.count_nonzero((dn >= left) & (dn < right))
                  for left, right in zip(inside[:-1], inside[1:])
                  if np.isfinite(pressure[left:right]).all()]
        meta = dict(record=path.name, start_min=window["start_min"], mode=mode)
        stats.append(dict(**meta, status="processed", context=window["description"],
                          channel=channel, fs_hz=fs, seconds=(end-begin)/fs,
                          valid_samples=int(np.isfinite(pressure[warm:]).sum()),
                          accepted=len(cohort), predictions=sum("prediction" in b for b in cohort),
                          detections=sum("dn" in b for b in cohort), paired=len(intervals),
                          rp_updates_skipped=sum("rp_update_skipped" in b for b in cohort),
                          no_dn_closed=sum("no_dn" in b and b["no_dn"].reason != "end_of_record" for b in cohort),
                          right_censored=sum("no_dn" in b and b["no_dn"].reason == "end_of_record" for b in cohort),
                          rr=len(counts), rr_zero=counts.count(0), rr_one=counts.count(1),
                          rr_multiple=sum(c > 1 for c in counts)))
        for row in cohort:
            for e in row.values():
                details.append(dict(**meta, beat=e.beat, kind=e.kind, sample=first+e.sample,
                                    emitted_sample=first+e.emitted_sample, fs_hz=fs,
                                    reason=e.reason))
        if not gated and path.name == "mgh014" and window["start_min"] == "15.00":
            plot_window(dest / "mgh014.png", pressure, trace, fs, warm, beats)
    return stats, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary, details = [], []
    with ZipFile(args.archive) as z, TemporaryDirectory() as temp:
        windows = list(csv.DictReader(z.read(WINDOWS).decode("utf-8-sig").splitlines()))
        for name, series in groupby(sorted(windows, key=lambda x: x["record"]), key=lambda x: x["record"]):
            if not re.fullmatch(r"mgh[0-9]{3}", name):
                raise ValueError(f"unexpected record name {name!r}")
            if name == "mgh206":
                for w in series:
                    summary.append(dict(record=name, start_min=w["start_min"], mode="",
                                        status="excluded", context=w["description"],
                                        reason="four generic Pressure channels without declared mmHg units"))
                continue
            path = Path(temp) / name
            for suffix in (".hea", ".dat", ".ari"):
                with z.open("mgh_iabp/" + name + suffix) as src, path.with_suffix(suffix).open("wb") as dst:
                    copyfileobj(src, dst)
            # The supplied plotting manifest selects index 6 for mgh043,
            # named Pressure 3 and explicitly calibrated in mmHg in its header.
            channel = "Pressure 3" if name == "mgh043" else "ART"
            for w in series:
                stat, rows = replay_window(path, channel, w, args.out)
                summary.extend(stat)
                details.extend(rows)
    save_rows(args.out / "windows.csv", summary)
    save_rows(args.out / "events.csv", details)


if __name__ == "__main__":
    main()
