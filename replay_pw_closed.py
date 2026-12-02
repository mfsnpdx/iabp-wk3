"""Pair every three-beat closed-loop experiment with the existing reduced RC result."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pw_closed_loop import closed_loop_three_beats
from replay_mgh import save_rows
from replay_wk_research import mgh_windows
from wave_dn import Config
from wk_research import ResearchDetector


KEY = ["record", "first", "score_start", "lowpass_hz"]


def pump_pressure_windows(frozen):
    # Load only the pressure and sampling rate previously validated against W84.
    folder = "WK3/validation/assisted_lp20/"
    names = sorted(n for n in frozen.namelist() if n.startswith(folder) and n.endswith(".npz"))
    for name in names:
        with frozen.open(name) as src, np.load(src) as data:
            for cutoff, field in [(0, "recorded_mmhg"), (20, "filtered_mmhg")]:
                yield ((Path(name).stem, 0, 0, cutoff), float(data["fs_hz"]), data[field])


def draw_example(path, observed, estimate, fs, feet, record, reason):
    t = np.arange(len(observed))/fs
    fig, ax = plt.subplots(figsize=(8.2, 3.2), layout="constrained")
    ax.axvspan((feet[1]-feet[0])/fs, (feet[2]-feet[0])/fs, color="#e3efeb",
               label="Scored middle cycle")
    ax.plot(t, observed, color="#176b73", lw=1.8, label="Observed pressure (smoothed)")
    if estimate is not None:
        ax.plot(t, estimate, color="#af4c2d", lw=1.4, label="Circuit pressure")
    ax.set(xlabel="Time from first foot (s)", ylabel="Pressure (mmHg)",
           title=record+"  |  "+reason.replace("_", " "))
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(comparison, frozen, mgh, out):
    reduced = pd.read_csv(comparison/"offline.csv")
    events = pd.read_csv(comparison/"events.csv")
    up = events[events.kind.eq("upstroke")]
    native = up.cohort.ne("pump_on") & up.method.eq("native/feedback/linear")
    pressure = up.cohort.eq("pump_on") & up.method.eq("pressure/feedback/linear")
    # Score-window events omit the lead-in. Preserve those first feet separately
    # by replaying the detector on each full input including its 12 s history.
    scored_events = up[native | pressure].groupby(KEY)
    grouped = reduced.groupby(KEY)
    rows = []
    examples = set()
    # The clinical beat annotations are supplied by the MGH iterator. Pump bins
    # have neither external triggers nor decoded balloon markers.
    def streams():
        for w in mgh_windows(mgh, frozen):
            triggers = np.zeros(len(w.p), bool)
            triggers[w.cycles-w.first] = True
            yield (w.record,w.first,w.begin,w.cutoff),w.fs,w.p,triggers
        for key,fs,p in pump_pressure_windows(frozen):
            yield key,fs,p,None

    for key,fs,p,triggers in streams():
        if key not in grouped.groups:
            continue
        record,first,begin,cutoff = key
        tr = ResearchDetector(Config(fs,external_cycles=triggers is not None)).process(p,triggers)
        feet = [e for e in tr.events if e.kind=="upstroke"]
        check = [(first+e.sample,first+e.emitted_sample) for e in feet if first+e.emitted_sample>=begin]
        source = scored_events.get_group(key)
        if check != list(zip(source["sample"],source["emitted"])):
            raise ValueError(f"upstroke replay mismatch: {key}")
        by_middle = {e.sample+first:i for i,e in enumerate(feet)}
        for old in grouped.get_group(key).itertuples():
            j = by_middle[old.foot]
            if j<1 or j+2>=len(feet):
                raise ValueError(f"missing boundary pressure foot: {key}")
            triple = feet[j-1:j+3]
            points = [e.sample for e in triple]
            confirmation = triple[-1].emitted_sample
            if (points[2]+first!=old.end
                    or points[3]+first!=old.last_foot or confirmation+first!=old.available):
                raise ValueError(f"three-beat input or confirmation mismatch: {key}")
            result, observed, estimate = closed_loop_three_beats(p,fs,points,confirmation)
            for field in ("foot","end","last_foot","available","fit_dn","raw_dn"):
                if result.get(field) is not None:
                    result[field] += first
            rows.append(dict(zip(KEY,key),cohort=old.cohort,history_s=old.history_s,
                             segmentation=old.segmentation,fs_hz=fs,first_foot=first+points[0],
                             rc_supported_dn=old.raw_supported_dn,rc_reason=old.reason,**result))
            if (cutoff==20 and begin==first and record not in examples and
                    (record=="mgh043" or record.endswith("111614"))):
                draw_example(out/(record+".png"),observed,estimate,fs,points,record,result["reason"])
                examples.add(record)
    if len(rows)!=len(reduced):
        raise ValueError("some reduced-model controls have no corresponding closed-loop trial")
    save_rows(out/"paired.csv",rows)
    df = pd.DataFrame(rows)
    groups = ["cohort","lowpass_hz","history_s"]
    df.groupby(groups+["reason"]).size().rename("trials").to_csv(out/"reasons.csv")
    df.groupby(groups).agg(trials=("foot","size"),closed_model=("fit_dn","count"),
                           closed_supported=("raw_dn","count"),
                           reduced_supported=("rc_supported_dn","count")).to_csv(out/"summary.csv")
    df["confirmation_lag_ms"] = (df.available-df.last_foot)*1000/df.fs_hz
    df["availability_after_rc_dn_ms"] = (df.available-df.rc_supported_dn)*1000/df.fs_hz
    df.groupby(groups)[["confirmation_lag_ms","availability_after_rc_dn_ms"]].agg(
        ["count","min","median","max"]).to_csv(out/"availability.csv")
    return len(df)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mgh",required=True,type=Path)
    parser.add_argument("--comparison",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory to retain previous results")
    root=Path(__file__).resolve().parent
    baseline=root/"对照基线"
    receipt=json.loads((baseline/"核对记录.json").read_text(encoding="utf8"))
    archive=baseline/receipt["snapshot"]
    digest=lambda file:hashlib.sha256(file.read_bytes()).hexdigest()
    parent=json.loads((args.comparison/"run.json").read_text(encoding="utf8"))
    if (digest(archive)!=receipt["snapshot_sha256"] or parent["baseline_sha256"]!=receipt["snapshot_sha256"]
            or parent["pump_input"]!="W84 only" or parent["pump_timing_used"] or parent["pump_pythonweb_used"]):
        raise ValueError("expected a W84-verified pressure-only comparison")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp, ZipFile(archive) as frozen:
        out=Path(tmp)/"results"
        out.mkdir()
        trials=run(args.comparison,frozen,args.mgh,out)
        meta=dict(trials=trials,selection="all middle beats in reference offline.csv",
                  pump_input="archived W84-verified pressure only",pump_timing_used=False,
                  parent=str(args.comparison),parent_run_sha256=digest(args.comparison/"run.json"),
                  reduced_csv_sha256=digest(args.comparison/"offline.csv"),
                  baseline_sha256=receipt["snapshot_sha256"],
                  research_code_sha256={p:digest(root/p) for p in ("pw_closed_loop.py","replay_pw_closed.py")})
        (out/"run.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
        out.rename(args.out)
    print(f"{trials} closed-loop/reduced-model pairs")


if __name__=="__main__":
    main()
