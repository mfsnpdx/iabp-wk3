"""Replay the published OkekeClean ABP models on the frozen WK pressure windows."""
import argparse
import hashlib
import json
from importlib.metadata import version
from itertools import chain
from math import gcd
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from okekeclean import ABPParams, detect_artifacts, load_model
from okekeclean import models as author_models
from okekeclean.segmentation import ABPDataset, segment_abp

from compare_pythonweb import pressure_input
from replay_wk_research import assisted_windows, mgh_windows


ROOT = Path(__file__).resolve().parent
FS = 125
REVISION = "85933eb3753ddf86506bf5ffde1a6ec9267fccfe"
HASHES = {
    "cnn-efficientnet_b0-head_only-best-v3-ab40c448fd91102b747244f445e05137.pth":
        "ef7b1abfa278a695b04798929718948c3d866fe01cbcabe4db2f3a146cafecd9",
    "cnn-resnet18-full-best-v2-6895bffcf59e0153fbae93fe7f3e0b93.pth":
        "a99d12a69a3f9e932e9845345a6b3fb9068d478aeca6c5e6532641da3cf085d5",
}
NAMES = {"ensemble": "okekeclean-abp-ensemble", "b0": "okekeclean-abp-efficientnet_b0"}


def load_verified_models(directory, device):
    local = {}
    for name, expected in HASHES.items():
        path = directory / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected weight digest for {name}")
        local[name] = path
    # Keep the published loader including weights_only and eval. Only resolve the two
    # already verified checkpoint paths locally instead of fetching a mutable revision.
    with patch.object(author_models, "_download_checkpoint", lambda modality, filename: local[filename]):
        return {key: load_model(name, device=device) for key, name in NAMES.items()}


def native_index(model_index, fs, first):
    """First native sample at or after a model boundary; segments are half open."""
    return first + (int(model_index) * fs + FS - 1) // FS


def model_input(pressure, fs):
    divisor = gcd(FS, fs)
    signal = resample_poly(pressure, FS//divisor, fs//divisor, padtype="line")
    return pd.Series(signal, index=pd.date_range("2000-01-01", periods=len(signal), freq="8ms"))


def score_segments(series, params, models, device, checked_api):
    segments = segment_abp(series, params)
    scores = {}
    if segments.empty:
        return segments, scores
    # The public API fills unsegmented edges with zero and broadcasts to both
    # endpoints. An interior sample always belongs only to its own segment.
    mid = ((segments.start_idx + segments.end_idx)//2).to_numpy(int)
    for name, model in models.items():
        opts = dict(waveform=series, modality="ABP", model=model, params=params, device=device,
                    batch_size=16)
        scores[name] = detect_artifacts(**opts, return_type="probability").iloc[mid].to_numpy()
        if name not in checked_api:
            labeled = detect_artifacts(**opts, return_type="binary").iloc[mid].to_numpy()
            np.testing.assert_array_equal(labeled, scores[name] >= model.threshold)
            checked_api.add(name)
        if not np.all(np.isfinite(scores[name]) & (scores[name] >= 0) & (scores[name] <= 1)):
            raise ValueError(f"Invalid probabilities from {name}")
    return segments, scores


def plot_model_inputs(examples, params, image_size, out):
    # Show the first segment of the documented pump-off example and the first
    # disagreement visible in the pump-on examples. Never use these to fit a threshold.
    selected = []
    for w, raw, rows, points in examples:
        if w.cohort == "documented_off" and rows:
            selected.append((w, raw, rows[0], points, 0))
        if w.cohort == "pump_on":
            for i, row in enumerate(rows):
                if row["ensemble_flag"] != row["b0_flag"]:
                    selected.append((w, raw, row, points, i))
                    break
            if len(selected) == 2:
                break
    if not selected:
        return
    fig, axes = plt.subplots(len(selected), 2, figsize=(10, 2.6*len(selected)),
                             width_ratios=[4, 1], squeeze=False, layout="constrained")
    for (ax, bx), (w, raw, row, points, i) in zip(axes, selected):
        a, b = row["start"]-w.first, row["end"]-w.first
        left, right = max(0, a-int(w.fs)), min(len(w.p), b+int(w.fs))
        t = np.arange(left, right) / w.fs
        ax.plot(t, raw[left:right], color=".68", lw=1.5, label="Recorded")
        ax.plot(t, w.p[left:right], color="#234a65", lw=1.2, label="20 Hz")
        ax.axvspan(a/w.fs, b/w.fs, color="#ffcf66", alpha=.35)
        for method, marker in [("WK2","v"), ("WK3","x")]:
            ix = points[method]-w.first
            ix = ix[(ix >= left) & (ix < right)]
            ax.scatter(ix/w.fs, w.p[ix], marker=marker, s=30, label=method+" DN", zorder=5)
        ax.set(title=f"{w.record}   |   ensemble {row['ensemble_p']:.3f}, B0 {row['b0_p']:.3f}",
               ylabel="mmHg", xlabel="Seconds from input start")
        ax.legend(ncol=4, fontsize=8, loc="best")
        seg = segment_abp(model_input(w.p, int(w.fs)), params)
        tensor = ABPDataset(seg, image_size)[i]
        bx.imshow(tensor[0].numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        bx.set_title("CNN input (224 x 224)")
        bx.axis("off")
    fig.savefig(out/"model_inputs.png", dpi=150)
    plt.close(fig)


def plot_examples(examples, out):
    fig, axes = plt.subplots(len(examples), 1, figsize=(12, 2.55 * len(examples)),
                             squeeze=False, layout="constrained")
    for ax, (w, raw, rows, points) in zip(axes[:, 0], examples):
        n = min(len(w.p), int(6 * w.fs))
        t = np.arange(n) / w.fs
        ax.plot(t, raw[:n], color="0.65", lw=1.3, label="Recorded")
        ax.plot(t, w.p[:n], color="#234a65", lw=1.1, label="20 Hz input")
        for method, marker, color in [("WK2", "v", "#773e84"), ("WK3", "x", "#225415")]:
            pos = points[method] - w.first
            pos = pos[(pos >= 0) & (pos < n)]
            ax.scatter(t[pos], w.p[pos], marker=marker, color=color, s=30, label=method+" DN", zorder=5)
        for band, method in enumerate(NAMES):
            for row in rows:
                a = (row["start"] - w.first) / w.fs
                b = min(n / w.fs, (row["end"] - w.first) / w.fs)
                if a >= b:
                    continue
                color = "#c84725" if row[method+"_flag"] else "#45a58a"
                ax.axvspan(a, b, .03+band*.075, .09+band*.075, facecolor=color, ec="white", lw=.35)
        ax.set(xlim=(0, n/w.fs), ylabel="mmHg", title=f"{w.record}   {w.first/w.fs:.1f} s")
        ax.margins(y=.22)
    axes[0, 0].legend(fontsize=8, loc="upper right", ncol=4)
    axes[-1, 0].set_xlabel("Seconds from window start")
    fig.suptitle("Lower strip: ensemble   |   Upper strip: EfficientNet-B0"
                 "     Red: flagged   Green: retained   Blank: unscored", fontsize=12)
    fig.savefig(out/"waveforms.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mgh", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT/"author_sources/okekeclean-abp")
    parser.add_argument("--out", type=Path, default=ROOT/"validation/okekeclean")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if version("okekeclean") != "1.1.0":
        raise ValueError("This replay was written for the 1.1.0 public pipeline")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cpu")
    models = load_verified_models(args.weights, device)
    params = ABPParams()
    thresholds = {name: m.threshold for name, m in models.items()}
    events = pd.read_csv(ROOT/"validation/local_wk2/events.csv.gz")
    events = events.query("history_s == 0 and kind == 'dn'")
    sqi = pd.concat(pd.read_csv(ROOT/f"validation/{folder}/windows.csv")
                    for folder in ("pythonweb", "pythonweb_lp20")).query("history_s == 0")
    sqi = sqi.set_index(["record", "score_start", "input_lowpass_hz"])
    pulses, windows, rr, examples = [], [], [], []
    raw_windows = {}
    checked_api = set()
    with ZipFile(ROOT/"对照基线/WK3_20261201.zip") as frozen:
        for w in chain(mgh_windows(args.mgh, frozen), assisted_windows(frozen)):
            if w.first != w.begin:
                continue
            fs = int(w.fs)
            segments, scores = score_segments(model_input(w.p, fs), params, models, device, checked_api)
            meta = dict(record=w.record, cohort=w.cohort, first=w.first, fs=fs, lowpass_hz=w.cutoff)
            local_events = events[(events.record == w.record) & (events.score_start == w.first)
                                  & (events.lowpass_hz == w.cutoff)]
            points = {name: local_events.loc[local_events.method == name, "sample"].to_numpy(int)
                      for name in ("WK2", "WK3")}
            rows = []
            for i, seg in enumerate(segments.itertuples()):
                start = native_index(seg.start_idx, fs, w.first)
                end = native_index(seg.end_idx, fs, w.first)
                row = dict(**meta, start=start, end=end, start_125=int(seg.start_idx), end_125=int(seg.end_idx))
                for name, prob in scores.items():
                    row[name+"_p"] = prob[i]
                    row[name+"_flag"] = bool(prob[i] >= thresholds[name])
                for method, positions in points.items():
                    row[method+"_dn"] = int(np.count_nonzero((positions >= start) & (positions < end)))
                row["annotated_r"] = (int(np.count_nonzero((w.cycles >= start) & (w.cycles < end)))
                                      if w.cohort != "pump_on" else None)
                rows.append(row)
            pulses.extend(rows)
            lookup = (w.record, w.first, w.cutoff)
            historical_sqi = sqi.loc[lookup, "iem_sqi_mean_input"] if lookup in sqi.index else np.nan
            windows.append(dict(**meta, duration_s=len(w.p)/fs, segments=len(rows),
                                covered_s=sum(r["end"]-r["start"] for r in rows)/fs,
                                sqi_mean=historical_sqi, **{k+"_flagged":sum(r[k+"_flag"] for r in rows)
                                                            for k in models}))
            # Assign the model decision at the WK3 candidate for each paired R-R. Keep uncovered
            # candidates, missing/duplicate DNs, and both algorithms' counts explicit.
            for a, b in zip(w.cycles, w.cycles[1:]):
                dn = {name: p[(p >= a) & (p < b)] for name, p in points.items()}
                paired = all(len(v) == 1 for v in dn.values())
                pos = dn["WK3"][0] if len(dn["WK3"]) == 1 else None
                quality = next((r for r in rows if pos is not None and r["start"] <= pos < r["end"]), {})
                rr.append(dict(**meta, left=a, right=b, wk2_count=len(dn["WK2"]), wk3_count=len(dn["WK3"]),
                               delta_ms=(dn["WK2"][0]-pos)*1000/fs if paired else np.nan,
                               **{k+"_flag_at_wk3":quality.get(k+"_flag") for k in models}))
            key = (w.record, w.first)
            if w.cutoff == 0:
                raw_windows[key] = w.p
            elif not any(ex[0].record == w.record for ex in examples):
                examples.append((w, raw_windows[key], rows, points))
    continuous = []
    for w, _, _, _ in examples:
        if w.cohort == "pump_on":
            continue
        chunks = sorted((first, p) for (name, first), p in raw_windows.items() if name == w.record)
        if any(first+len(p) != nxt for (first, p), (nxt, _) in zip(chunks, chunks[1:])):
            raise ValueError(f"Non-contiguous MGH inputs for {w.record}")
        fs = int(w.fs)
        raw = np.concatenate([p for _, p in chunks])
        for cutoff in (0, 20):
            s, prob = score_segments(model_input(pressure_input(raw, fs, cutoff), fs),
                                     params, models, device, checked_api)
            continuous.append(dict(record=w.record, first=chunks[0][0], lowpass_hz=cutoff,
                                   duration_s=len(raw)/fs, segments=len(s),
                                   covered_s=float((s.end_idx-s.start_idx).sum()/FS) if len(s) else 0,
                                   **{k+"_flagged":int(np.sum(prob[k] >= m.threshold)) if len(s) else 0
                                      for k,m in models.items()}))
    window_df = pd.DataFrame(windows)
    summary = window_df.groupby(["record", "cohort", "lowpass_hz"], as_index=False)[
        ["segments", "ensemble_flagged", "b0_flagged", "covered_s", "duration_s"]].sum()
    summary["coverage_pct"] = 100*summary.covered_s/summary.duration_s
    for name, frame in [("segments", pd.DataFrame(pulses)), ("windows", window_df),
                        ("rr", pd.DataFrame(rr)), ("summary", summary), ("continuous_mgh", pd.DataFrame(continuous))]:
        frame.to_csv(args.out/(name+".csv"), index=False)
    plot_examples(examples, args.out)
    plot_model_inputs(examples, params, models["ensemble"].image_size, args.out)
    provenance = dict(revision=REVISION, checkpoint_sha256=HASHES, thresholds=thresholds,
                      model_segment_params=vars(params), mgh=str(args.mgh.resolve()),
                      frozen="对照基线/WK3_20261201.zip", binary_api_checked=sorted(checked_api),
                      versions={p:version(p) for p in ("okekeclean","torch","torchvision","scipy","numpy","pandas")})
    (args.out/"run.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
