"""OkekeClean replay on preselected elective living donor arterial lines from VitalDB."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import warnings

# Avoid loading the Anaconda MKL threaded runtime alongside CPU PyTorch's OpenMP.
if sys.platform == "win32":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.signal import find_peaks
import torch

from compare_pythonweb import pressure_input
from replay_okekeclean import ABPParams, ROOT, load_verified_models, model_input, score_segments
from wave_dn import Config
from wk_research import ResearchDetector, TwoElementControl


CACHE = ROOT/"author_sources/vitaldb-abp"
OFFSETS = (300, 600)
DURATION = 36


def fetch_indices():
    CACHE.mkdir(parents=True, exist_ok=True)
    for endpoint, filename in [("cases", "cases.csv"), ("trks", "tracks.csv")]:
        path = CACHE/filename
        if path.is_file():
            continue
        response = requests.get(f"https://api.vitaldb.net/{endpoint}", timeout=(15,120))
        response.raise_for_status()
        data = response.content
        if not data.startswith(b"\x1f\x8b"):
            data = gzip.compress(data, mtime=0)
        temp = path.with_suffix(".partial.gz")
        temp.write_bytes(data)
        temp.replace(path)


def select_cases():
    cases = pd.read_csv(CACHE/"cases.csv", compression="gzip")
    tracks = pd.read_csv(CACHE/"tracks.csv", compression="gzip")
    eligible = cases[
        cases.opname.isin(["Donor hepatectomy", "Donor nephrectomy"])
        & (cases.asa == 1) & (cases.emop == 0) & (cases.age >= 18)
        & (cases.preop_ecg == "Normal Sinus Rhythm") & (cases.preop_htn == 0) & (cases.preop_dm == 0)
        & cases.aline1.isin(["Right radial", "Left radial"]) & cases.aline2.isna()
        & (cases.opend-cases.opstart >= 900)]
    eligible = eligible.merge(tracks[tracks.tname == "SNUADC/ART"]).sort_values("caseid").drop_duplicates("subjectid")
    return eligible.head(12).copy(), len(eligible)


def fetch_track(case):
    output = CACHE/f"{case.caseid}.npz"
    if output.exists():
        return
    with requests.get(f"https://api.vitaldb.net/{case.tid}", stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        response.raw.decode_content = False
        raw = io.BufferedReader(response.raw)
        stream = gzip.GzipFile(fileobj=raw) if raw.peek(2)[:2] == b"\x1f\x8b" else raw
        header = stream.readline().decode().strip()
        if header != "Time,SNUADC/ART":
            raise ValueError(header)
        first_two = [stream.readline().decode().strip().split(",") for _ in range(2)]
        start_time, interval = (float(r[0]) for r in first_two)
        fs = round(1/interval)
        if start_time != 0 or fs != 500 or not np.isclose(fs*interval, 1):
            raise ValueError(f"Unexpected time base in case {case.caseid}: {first_two}")
        end = (int(case.opstart) + max(OFFSETS) + DURATION)*fs
        # Two waveform samples have already been read. Blank measurements in the
        # remaining CSV are retained as NaN so they never shift the time axis.
        tail = pd.read_csv(stream, header=None, names=["time","value"], usecols=["value"], nrows=end-2)
        values = np.r_[[float(r[1]) if r[1] else np.nan for r in first_two], tail.value.to_numpy(float)]
        if len(values) < end:
            raise ValueError(f"Truncated waveform for {case.caseid}")
        starts = (int(case.opstart)+np.array(OFFSETS))*fs
        pressure = np.stack([values[s:s+DURATION*fs] for s in starts])
    temp = output.with_suffix(".partial.npz")
    np.savez_compressed(temp, fs=fs, starts=starts, pressure=pressure, tid=case.tid)
    temp.replace(output)


def morphology(p, fs):
    """Describe regular pulsatile morphology independently of the quality models."""
    peaks = find_peaks(p, distance=round(.32*fs), prominence=20)[0]
    if len(peaks) < 4:
        return dict(regular=False, peaks=len(peaks))
    cycles = [p[a:b] for a,b in zip(peaks, peaks[1:])]
    rr = np.diff(peaks)/fs
    rr_rel_mad = np.median(abs(rr-np.median(rr)))/np.median(rr)
    shapes = np.stack([np.interp(np.linspace(0,len(c)-1,100), np.arange(len(c)), c) for c in cycles])
    template = np.median(shapes, axis=0)
    corr = np.median([np.corrcoef(c, template)[0,1] for c in shapes])
    sbp = np.median(p[peaks])
    dbp = np.median([c.min() for c in cycles])
    hr = 60/np.median(rr)
    return dict(regular=bool(80 <= sbp <= 160 and 45 <= dbp <= 100 and 40 <= hr <= 120
                             and rr_rel_mad <= .10 and corr >= .90),
                peaks=len(peaks), sbp=sbp, dbp=dbp, hr=hr, rr_rel_mad=rr_rel_mad, template_corr=corr)


def compare_dn(p, fs, segments, scores, thresholds, detect_iem):
    points = {}
    for name, detector in [
        ("wk2", TwoElementControl(Config(fs), min_cycle_s=1/3)),
        ("wk3", ResearchDetector(Config(fs), resistance="fixed", min_cycle_s=1/3)),
    ]:
        points[name] = np.array([e.sample for e in detector.process(p).events if e.kind == "dn"], int)
    points["iem"] = np.asarray(detect_iem(p, fs)[0], int)
    peaks = find_peaks(p, distance=round(.32*fs), prominence=20)[0]
    rows = []
    for a,b in zip(peaks, peaks[1:]):
        row = dict(left_peak=a, right_peak=b)
        for name, candidates in points.items():
            within = candidates[(candidates >= a) & (candidates < b)]
            row[name+"_count"] = len(within)
            row[name+"_dn"] = within[0] if len(within) == 1 else np.nan
        row["wk2_minus_wk3_ms"] = 1000/fs*(row["wk2_dn"]-row["wk3_dn"])
        if len(segments) and np.isfinite(row["wk3_dn"]):
            matches = np.flatnonzero((segments.start_idx*fs <= row["wk3_dn"]*125)
                                     & (row["wk3_dn"]*125 < segments.end_idx*fs))
            if len(matches):
                for k in scores:
                    row[k+"_flag_at_wk3"] = bool(scores[k][matches[0]] >= thresholds[k])
        rows.append(row)
    return rows


def plot_examples(examples, out):
    fig, axes = plt.subplots(4, 3, figsize=(13, 8), layout="constrained")
    for ax, (caseid, fs, p, segments, scores, thresholds) in zip(axes.flat, examples):
        n = 5*fs
        ax.plot(np.arange(n)/fs, p[:n], color="#244459", lw=1)
        for idx, seg in enumerate(segments.itertuples()):
            a, b = seg.start_idx/125, min(seg.end_idx/125, 5)
            if a >= b:
                break
            for band, name in enumerate(("ensemble","b0")):
                color = "#c9502d" if scores[name][idx] >= thresholds[name] else "#339879"
                ax.axvspan(a,b,.01+band*.07,.07+band*.07,facecolor=color,ec="white",lw=.3)
        ax.set(title=f"Case {caseid}", xlim=(0,5), xlabel="s", ylabel="mmHg")
        ax.margins(y=.21)
    for ax in list(axes.flat)[len(examples):]:
        ax.set_visible(False)
    fig.suptitle("Elective living donors | First 5 s at surgery +5 min | Lower band: ensemble; upper: B0"
                 "\nRed: flagged    Green: retained    White: unscored", fontsize=13)
    fig.savefig(out/"donors.png", dpi=140)
    plt.close(fig)


def plot_case_contrast(windows, pulses, dn_pairs, out):
    case_totals = windows.query("lowpass_hz == 20 and status == 'scored'").groupby("caseid")[
        ["segments", "ensemble_flagged"]].sum()
    fraction = case_totals.ensemble_flagged/case_totals.segments
    fig, axes = plt.subplots(2,1,figsize=(9,4.9),layout="constrained")
    for ax, caseid in zip(axes, [fraction.idxmax(),fraction.idxmin()]):
        with np.load(CACHE/f"{caseid}.npz") as source:
            fs = int(source["fs"])
            p = pressure_input(source["pressure"][0],fs,20)
        n = fs*5
        ax.plot(np.arange(n)/fs,p[:n],color="#244459")
        rows = dn_pairs[(dn_pairs.caseid == caseid) & (dn_pairs.offset_s == OFFSETS[0])]
        for method, marker in [("wk2","v"),("wk3","x")]:
            ix = rows[method+"_dn"].dropna().astype(int).to_numpy()
            ix = ix[ix<n]
            ax.scatter(ix/fs,p[ix],marker=marker,s=34,label=method.upper()+" DN",zorder=5)
        seg = pulses[(pulses.caseid==caseid)&(pulses.lowpass_hz==20)&(pulses.offset_s==OFFSETS[0])]
        for row in seg.itertuples():
            a,b = row.start_125/125,min(5,row.end_125/125)
            if b > a:
                ax.axvspan(a,b,.015,.09,facecolor="#c9502d" if row.ensemble_flag else "#339879",ec="white",lw=.4)
        ax.set(title=f"Case {caseid}   |   Ensemble flagged {fraction[caseid]:.0%} over both windows",
               ylabel="mmHg",xlim=(0,5))
        ax.margins(y=.24)
        ax.legend(ncol=2,fontsize=8,loc="upper right")
    axes[-1].set_xlabel("Seconds from surgery +5 min")
    fig.suptitle("Radial arterial pressure   |   Red: flagged   Green: retained   White: unscored")
    fig.savefig(out/"case_contrast.png",dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download the two frozen slices per case")
    parser.add_argument("--pythonweb", type=Path, default=Path("E:/iabp/PythonWeb"))
    parser.add_argument("--out", type=Path, default=ROOT/"validation/vitaldb_controls")
    args = parser.parse_args()
    if args.fetch:
        fetch_indices()
    cases, n_eligible = select_cases()
    if args.fetch:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(fetch_track, cases.itertuples()))
        return
    sys.path.insert(0, str(args.pythonweb))
    from my_django_server.abp_model import assess_abp_quality, detect_dicrotic_notch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cpu")
    models = load_verified_models(ROOT/"author_sources/okekeclean-abp", device)
    thresholds = {key: model.threshold for key, model in models.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    params, checked = ABPParams(), set()
    windows, pulses, examples, dn_rows = [], [], [], []
    for case in cases.itertuples():
        with np.load(CACHE/f"{case.caseid}.npz") as source:
            fs = int(source["fs"])
            assert source["tid"].item() == case.tid and fs == 500
            for offset, start, raw in zip(OFFSETS, source["starts"], source["pressure"], strict=True):
                assert start == fs*(case.opstart+offset) and len(raw) == DURATION*fs
                meta = dict(caseid=case.caseid, offset_s=offset, start_s=start/fs, fs=fs,
                            finite_fraction=np.isfinite(raw).mean())
                if not np.isfinite(raw).all():
                    windows.extend(dict(**meta, lowpass_hz=c, status="missing_samples") for c in (0,20))
                    continue
                shape = morphology(pressure_input(raw, fs, 20), fs)
                for cutoff in (0,20):
                    p = pressure_input(raw, fs, cutoff)
                    segments, scores = score_segments(model_input(p, fs), params, models, device, checked)
                    row = dict(**meta, **shape, lowpass_hz=cutoff, status="scored" if len(segments) else "no_segment",
                               segments=len(segments), covered_s=0.)
                    for model in models:
                        row[model+"_flagged"] = int(np.sum(scores[model] >= thresholds[model])) if len(segments) else 0
                    if cutoff == 20:
                        dn_rows.extend(dict(caseid=case.caseid, offset_s=offset, **r) for r in
                                       compare_dn(p, fs, segments, scores, thresholds, detect_dicrotic_notch))
                        legacy, errors = [], []
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            for block in np.split(p, DURATION//6):
                                try:
                                    result = assess_abp_quality(block, fs)
                                    if result["sqi_scores"]:
                                        legacy.append(result["sqi_mean"])
                                except (ValueError, IndexError) as exc:
                                    errors.append(str(exc))
                        row.update(sqi_6s_count=len(legacy), sqi_6s_median=np.median(legacy) if legacy else np.nan,
                                   sqi_errors=" | ".join(errors))
                    for i,s in enumerate(segments.itertuples()):
                        data = dict(caseid=case.caseid, offset_s=offset, lowpass_hz=cutoff,
                                    start_125=s.start_idx, end_125=s.end_idx)
                        for model, prob in scores.items():
                            data[model+"_p"] = prob[i]
                            data[model+"_flag"] = bool(prob[i] >= thresholds[model])
                        pulses.append(data)
                        row["covered_s"] += (s.end_idx-s.start_idx)/125
                    windows.append(row)
                    if offset == OFFSETS[0] and cutoff == 20:
                        examples.append((case.caseid, fs, p, segments, scores, thresholds))
    df = pd.DataFrame(windows)
    df.to_csv(args.out/"windows.csv",index=False)
    pd.DataFrame(pulses).to_csv(args.out/"segments.csv",index=False)
    pd.DataFrame(dn_rows).to_csv(args.out/"dn_pairs.csv",index=False)
    manifest = cases[["caseid","subjectid","dx","opname","asa","aline1","opstart","tid"]].copy()
    manifest["slice_sha256"] = [hashlib.sha256((CACHE/f"{c}.npz").read_bytes()).hexdigest() for c in cases.caseid]
    manifest.to_csv(args.out/"cohort.csv",index=False)
    (args.out/"run.json").write_text(json.dumps(dict(eligible=n_eligible, offsets=OFFSETS, seconds=DURATION,
        thresholds=thresholds, api_binary_checked=sorted(checked), dataset="VitalDB open data",
        quality_source=str(args.pythonweb.resolve())),indent=2),encoding="utf-8")
    plot_examples(examples,args.out)
    plot_case_contrast(df,pd.DataFrame(pulses),pd.DataFrame(dn_rows),args.out)
    print(df.groupby(["lowpass_hz","regular"],dropna=False)[["segments","ensemble_flagged","b0_flagged","covered_s"]].sum())
    print(df.groupby(["lowpass_hz","status"]).size())


if __name__ == "__main__":
    main()
