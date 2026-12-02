"""Contrast raw-input and low-pass-input replays on identical sample indices."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

from compare_pythonweb import pairs_within_rr, pressure_input
from replay_mgh import save_rows


def compare_samples(rows, keep, record, method, original, filtered, fs):
    a = list(map(int, original))
    b = list(map(int, filtered))
    pairs = pairs_within_rr(a, b, fs)
    shifts = [(j-i)*1000/fs for i, j in pairs]
    keep.extend(dict(record=record, method=method, original_sample=i, filtered_sample=j,
                     shift_ms=d) for (i, j), d in zip(pairs, shifts))
    rows.append(dict(record=record, method=method, original=len(a), filtered=len(b),
                     matched_50ms=len(shifts), raw_unmatched=len(a)-len(shifts),
                     filtered_unmatched=len(b)-len(shifts),
                     median_shift_ms=np.median(shifts) if shifts else None))


def main():
    root = Path(__file__).resolve().parent / "validation"
    out = root / "assisted_lp20"
    raw_json, filtered_json = [
        json.loads((root / folder / "responses.json").read_text(encoding="utf-8"))["records"]
        for folder in ("assisted", "assisted_lp20")]
    raw, filtered = [pd.read_csv(root / folder / "events.csv") for folder in ("assisted", "assisted_lp20")]
    rows, pair_rows, power = [], [], []
    assert raw_json.keys() == filtered_json.keys()
    for record in raw_json:
        with np.load(out / (record + ".npz")) as waves:
            fs = int(waves["fs_hz"])
            np.testing.assert_array_equal(pressure_input(waves["recorded_mmhg"], fs, 20), waves["filtered_mmhg"])
            freq, raw_psd = welch(waves["recorded_mmhg"], fs=fs, nperseg=2048)
            _, filtered_psd = welch(waves["filtered_mmhg"], fs=fs, nperseg=2048)
            band = (freq >= 30) & (freq <= 100)
            power.append(dict(record=record, fs_hz=fs, band_low_hz=30, band_high_hz=100,
                              retained_band_power_pct=100*filtered_psd[band].sum()/raw_psd[band].sum()))
            for key, field in (("InflationPoints", "inflation_samples"), ("DeflationPoints", "deflation_samples")):
                np.testing.assert_array_equal(waves[field], raw_json[record][key])
                np.testing.assert_array_equal(waves[field], filtered_json[record][key])
        for method in ("wk_dn", "wk_prediction", "iem_dn"):
            a, b = [d[(d.record==record) & (d.kind==method)]["sample"] for d in (raw, filtered)]
            compare_samples(rows, pair_rows, record, method, a, b, fs)
    save_rows(out / "filter_effect.csv", rows)
    save_rows(out / "filter_pairs.csv", pair_rows)
    save_rows(out / "band_power.csv", power)

    # For MGH use only complete, matching annotation intervals in cold windows.
    key = ["record", "left", "right"]
    a, b = [pd.read_csv(root / name / "beats.csv").query("history_s == 0").set_index(key)
            for name in ("pythonweb", "pythonweb_lp20")]
    assert a.index.equals(b.index) and a.index.is_unique
    rows, pair_rows = [], []
    for idx in a.index:
        for method in ("iem_samples", "wk_samples"):
            samples = [str(d.loc[idx, method]).split() if pd.notna(d.loc[idx, method]) else [] for d in (a, b)]
            compare_samples(rows, pair_rows, idx[0], method.removesuffix("_samples"), *samples, 360)
            rows[-1].update(left=idx[1], right=idx[2])
    save_rows(root / "pythonweb_lp20/filter_effect_by_rr.csv", rows)
    save_rows(root / "pythonweb_lp20/filter_pairs.csv", pair_rows)

    # Reproducible detail view: first two seconds of the first file by name.
    record = sorted(raw_json)[0]
    with np.load(out / (record + ".npz")) as waves:
        fs = int(waves["fs_hz"])
        p = waves["recorded_mmhg"][:2*fs]
        q = waves["filtered_mmhg"][:2*fs]
        t = np.arange(len(p))/fs
        fig, ax = plt.subplots(figsize=(10, 3.7), layout="constrained")
        ax.plot(t, p, color="#676d73", label="Recorded pressure", lw=1.5)
        ax.plot(t, q, color="#006750", label="20 Hz filtered input", lw=1.7)
        for key, color, label in (("inflation_samples","#277c33","Inflation edge"),
                                  ("deflation_samples","#934f9c","Deflation edge")):
            for i, k in enumerate(waves[key][waves[key] < len(t)]):
                ax.axvline(k/fs, color=color, ls="--", lw=1, label=label if i==0 else None)
        for method, marker, label in (("iem_dn","o","IEM"), ("wk_dn","^","WK")):
            for d, curve, color, name, size in [(raw,p,"#6f7782","raw",80), (filtered,q,"#ba4c13","filtered",32)]:
                idx = d[(d.record==record) & (d.kind==method) & (d["sample"]<len(p))]["sample"].to_numpy(int)
                ax.scatter(t[idx], curve[idx], marker=marker, s=size, edgecolors=color, facecolors="none",
                           linewidths=1.5, zorder=4, label=f"{label} DN ({name})")
        ax.set(xlim=(0,2), xlabel="Seconds from recording start", ylabel="Pressure (mmHg)",
               title=f"{record} | identical balloon timing on both inputs")
        ax.legend(loc="upper left", bbox_to_anchor=(1,1), fontsize=8)
        fig.savefig(out / "filter_detail.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
