"""Compare causal WK variants and an offline three-beat ablation on frozen inputs."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb

from compare_pythonweb import pairs_within_rr, pressure_input
from detect_dn import wfdb_input
from pw_offline import offline_three_beats
from replay_mgh import BEAT_SYMBOLS, save_rows
from wave_dn import Config
from wk_research import Aorta, ResearchDetector


@dataclass
class Window:
    record: str
    cohort: str
    fs: float
    first: int
    begin: int
    cutoff: int
    p: np.ndarray
    cycles: np.ndarray
    aorta: Aorta | None
    legacy_dn: list | None
    archived_dn: list
    archived_prediction: list | None


def mgh_windows(archive, frozen):
    with ZipFile(archive) as z, TemporaryDirectory() as tmp:
        for name in ("mgh043","mgh055"):
            path = Path(tmp)/name
            for suffix in (".hea",".dat",".ari"):
                with z.open(f"mgh_iabp/{name}{suffix}") as src, path.with_suffix(suffix).open("wb") as dst:
                    copyfileobj(src,dst)
            header = wfdb.rdheader(str(path))
            age, sex = re.search(r"<age>:\s*(\d+)\s*<sex>:\s*([MF])", " ".join(header.comments)).groups()
            for cutoff, folder in [(0,"pythonweb"),(20,"pythonweb_lp20")]:
                plan = pd.read_csv(frozen.open(f"WK3/validation/{folder}/windows.csv"))
                points = pd.read_csv(frozen.open(f"WK3/validation/{folder}/points.csv"))
                for w in plan[plan.record==name].itertuples():
                    fs = header.fs
                    first, begin = w.input_start,w.score_start
                    end = first+w.input_samples
                    _, blocks = wfdb_input(path,w.channel,first,end)
                    p = pressure_input(np.concatenate([x for x,_ in blocks]), fs, cutoff)
                    ann = wfdb.rdann(str(path),"ari",sampfrom=first,sampto=end-1)
                    cycles = np.unique([i for i,s in zip(ann.sample,ann.symbol) if s in BEAT_SYMBOLS]).astype(int)
                    rows = points[(points.record==name)&(points.start_min==w.start_min)&(points.history_s==w.history_s)]
                    iem = rows.loc[rows.method=="IEM","sample"].tolist() if pd.isna(w.pythonweb_error) else None
                    yield Window(name,"documented_off" if name=="mgh043" else "off_note_only",fs,first,
                                 begin,cutoff,p,cycles,Aorta(int(age),sex),
                                 iem,rows.loc[rows.method=="WK","sample"].tolist(),None)


def read_pressure_words(directory, parser_dir, workbook):
    """Read only W84 in every validated frame. No timing/status channel selectors."""
    sys.path.insert(0,str(parser_dir.resolve()))
    import iabp_bin
    fields=iabp_bin.load_channels(workbook)
    pressure=iabp_bin.resolve_channel("FIR_Blood_P",fields)
    if pressure.index!=84 or "1/128 mmHg" not in pressure.note:
        raise ValueError("expected the W84 x128 recording protocol")
    records={}
    for f in sorted(directory.glob("*.bin")):
        layout=iabp_bin.inspect_bin(f,full_validate=True)
        if layout.to_dict()["validation_ok"] is not True:
            raise ValueError(f"bad frame layout in {f.name}")
        samples=np.fromiter((v[0] for _,v in iabp_bin.iter_channel_rows(
            f,layout,[pressure],0,layout.frame_count,physical=False)),dtype=float,count=layout.frame_count)/128
        records[f.stem]=(samples,layout.sample_rate_hz)
    return records


def assisted_windows(frozen, live_pressure=None):
    for cutoff,folder,key in [(0,"assisted","recorded_mmhg"),(20,"assisted_lp20","filtered_mmhg")]:
        # Only pressure-only historical WK outputs are eligible as replay checks.
        points = pd.read_csv(frozen.open(f"WK3/validation/{folder}/events.csv"),
                             usecols=["record","kind","sample"])
        points = points[points.kind.isin(["wk_dn","wk_prediction"])]
        npzs = sorted(n for n in frozen.namelist() if n.startswith("WK3/validation/assisted_lp20/")
                      and n.endswith(".npz"))
        if live_pressure is not None and set(live_pressure)!={Path(n).stem for n in npzs}:
            raise ValueError("BIN record list differs from the archived cohort")
        for name in npzs:
            record = Path(name).stem
            with frozen.open(name) as src, np.load(src) as z:
                p = z[key]
                fs = float(z["fs_hz"])
            if live_pressure is not None:
                raw, native_fs=live_pressure[record]
                recalculated=pressure_input(raw,native_fs,cutoff)
                if native_fs!=fs or not np.array_equal(p,recalculated):
                    raise ValueError(f"W84-only extraction differs from archived pressure in {record}")
                p=recalculated
            events = points[points.record==record]
            def indices(kind):
                return events.loc[events.kind==kind,"sample"].tolist()
            yield Window(record,"pump_on",fs,0,0,cutoff,p,np.array([],int),None,
                         None,indices("wk_dn"),indices("wk_prediction"))


def variants(w):
    gates = ["pressure","pressure_333ms"]
    if w.cohort!="pump_on":
        gates.append("native")
    for gate in gates:
        for rp in ("feedback","fixed","end_match"):
            yield gate,rp,"linear"
        if w.aorta is not None:
            for wall in ("C(P)","C(P)+Z(P)"):
                yield gate,"feedback",wall


def compare_one(w, out, stats, details, intervals, offline, matched):
    history = (w.begin-w.first)/w.fs
    meta = dict(record=w.record,cohort=w.cohort,fs_hz=w.fs,first=w.first,score_start=w.begin,
                history_s=history,lowpass_hz=w.cutoff)
    cycles = np.zeros(len(w.p),bool)
    cycles[w.cycles-w.first] = True
    bounds = w.cycles[w.cycles>=w.begin]
    baseline, base_pred = [], []
    display = {}
    for gate,rp,wall in variants(w):
        detector = ResearchDetector(Config(w.fs,external_cycles=gate=="native"),
                                    resistance=rp,aorta=w.aorta if wall!="linear" else None,
                                    pressure_impedance=wall=="C(P)+Z(P)",
                                    min_cycle_s=1/3 if gate=="pressure_333ms" else 0)
        tr = detector.process(w.p,cycles if gate=="native" else None)
        events = tr.events+detector.finish()
        method = f"{gate}/{rp}/{wall}"
        pred_by_beat = {e.beat:e.emitted_sample+w.first for e in events if e.kind=="prediction"}
        dn = [w.first+e.sample for e in events if e.kind=="dn" and w.first+e.sample>=w.begin]
        pred = [s for s in pred_by_beat.values() if s>=w.begin]
        if method=="pressure/feedback/linear":
            baseline, base_pred = dn, pred
            if dn != w.archived_dn or (w.archived_prediction is not None and pred!=w.archived_prediction):
                raise RuntimeError(f"Frozen baseline mismatch {meta}")
        for e in events:
            if e.emitted_sample+w.first>=w.begin:
                details.append(dict(**meta,method=method,kind=e.kind,beat=e.beat,
                                    sample=w.first+e.sample,emitted=w.first+e.emitted_sample,reason=e.reason))
        def pair(a,b):
            if len(bounds)<2:
                return pairs_within_rr(a,b,w.fs)
            return [p for l,r in zip(bounds,bounds[1:]) for p in pairs_within_rr(
                [s for s in a if l<=s<r],[s for s in b if l<=s<r],w.fs)]
        for kind,reference,candidate in [("dn",baseline,dn),("prediction",base_pred,pred)]:
            for previous,current in pair(reference,candidate):
                matched.append(dict(**meta,method=method,kind=kind,baseline_sample=previous,
                                    variant_sample=current,shift_ms=(current-previous)*1000/w.fs))
        iem_matches = len(pair(w.legacy_dn,dn)) if w.legacy_dn is not None else None
        interval_counts = []
        for l,r in zip(bounds,bounds[1:]):
            inside = [s for s in dn if l<=s<r]
            interval_counts.append(len(inside))
            intervals.append(dict(**meta,method=method,left=l,right=r,dn=len(inside),
                                  samples=" ".join(map(str,inside))))
        scored = [e for e in events if w.first+e.emitted_sample>=w.begin]
        has_rr = w.cohort!="pump_on"
        stats.append(dict(**meta,method=method,gate=gate,resistance=rp,wall=wall,
                          dn=len(dn),prediction=len(pred),rr=len(interval_counts) if has_rr else None,
                          zero=interval_counts.count(0) if has_rr else None,
                          one=interval_counts.count(1) if has_rr else None,
                          multiple=sum(n>1 for n in interval_counts) if has_rr else None,
                          iem_dn=None if w.legacy_dn is None else len(w.legacy_dn),
                          iem_pair_50ms=iem_matches,
                          suppressed=sum(e.kind=="suppressed_upstroke" for e in scored),
                          endpoint_updates=sum(e.kind=="rp_updated" for e in scored),
                          skipped=sum(e.kind=="rp_update_skipped" for e in scored),
                          rp_min=float(min(tr.resistance[w.begin-w.first:])),
                          rp_max=float(max(tr.resistance[w.begin-w.first:]))))
        if wall=="linear" and rp=="feedback":
            display[gate] = dn
            if gate=="native" or (w.cohort=="pump_on" and gate=="pressure"):
                feet = [e for e in events if e.kind=="upstroke"]
                for i in range(len(feet)-3):
                    if feet[i+1].sample+w.first < w.begin:
                        continue
                    row=offline_three_beats(w.p,w.fs,[e.sample for e in feet[i:i+4]],
                                            confirmation=feet[i+3].emitted_sample)
                    for k in ("foot","end","last_foot","available","raw_dn","enhanced_dn","constrained_dn",
                              "raw_supported_dn","window_start","window_end"):
                        if row.get(k) is not None:
                            row[k]+=w.first
                    offline.append(dict(**meta,segmentation=gate,**row))
    if w.cutoff==20 and history==0 and (w.record.endswith("111614") or
                                       (w.record=="mgh043" and w.first==round((22*60+18)*w.fs))):
        fig,ax=plt.subplots(figsize=(10,3.0),layout="constrained")
        n = min(len(w.p),round(6*w.fs))
        t=np.arange(n)/w.fs
        ax.plot(t,w.p[:n],color="#31474e",lw=1.3,label="20 Hz pressure")
        if w.legacy_dn is not None:
            display["PythonWeb"]=w.legacy_dn
        for (label,idx),marker,color in zip(display.items(),["o","^","s","x"],["#777777","#b9510c","#39835c","#075e9a"]):
            ix=np.array([i-w.first for i in idx if 0<=i-w.first<n],int)
            ax.plot(t[ix],w.p[ix],ls="",marker=marker,markerfacecolor="none",ms=8,
                    color=color,label=label+" DN")
        ax.set(xlabel="Time from input start (s)",ylabel="mmHg",title=w.record)
        ax.legend(loc="upper left",bbox_to_anchor=(1,1),fontsize=8)
        fig.savefig(out/(w.record+".png"),dpi=135)
        plt.close(fig)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mgh",required=True,type=Path)
    cli.add_argument("--out",type=Path,required=True,help="new comparison directory")
    cli.add_argument("--pump-bins",type=Path,help="independently decode W84 from these BINs")
    cli.add_argument("--protocol",type=Path)
    cli.add_argument("--parser-dir",type=Path)
    args=cli.parse_args()
    if any((args.pump_bins,args.protocol,args.parser_dir)) and not all((args.pump_bins,args.protocol,args.parser_dir)):
        cli.error("use --pump-bins, --protocol and --parser-dir together")
    root=Path(__file__).resolve().parent
    path=root/"对照基线"
    manifest=json.loads((path/"核对记录.json").read_text(encoding="utf8"))
    archive=path/manifest["snapshot"]
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=manifest["snapshot_sha256"]:
        raise ValueError("baseline snapshot checksum mismatch")
    if args.out.exists():
        cli.error("choose a new result directory; existing runs are retained")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as staging:
        out=Path(staging)/"results"
        out.mkdir()
        run_comparison(args,archive,manifest,out)
        out.rename(args.out)


def run_comparison(args,archive,manifest,out):
    stats,events,rr,offline,matched=[],[],[],[],[]
    with ZipFile(archive) as frozen:
        raw=read_pressure_words(args.pump_bins,args.parser_dir,args.protocol) if args.pump_bins else None
        for windows in (mgh_windows(args.mgh,frozen),assisted_windows(frozen,raw)):
            for w in windows:
                compare_one(w,out,stats,events,rr,offline,matched)
    for name,rows in [("windows",stats),("events",events),("rr",rr),("offline",offline),("paired",matched)]:
        save_rows(out/(name+".csv"),rows)
    counts=["dn","prediction","rr","zero","one","multiple","suppressed","endpoint_updates","skipped"]
    df=pd.DataFrame(stats)
    df.groupby(["cohort","lowpass_hz","history_s","method"])[counts].sum(min_count=1).to_csv(out/"summary.csv")
    metadata=dict(baseline_sha256=manifest["snapshot_sha256"],pump_input="W84 only" if raw is not None else "archived pressure only",
                  pump_records=sorted(df[df.cohort=="pump_on"].record.unique()),pump_timing_used=False,
                  pump_pythonweb_used=False,minimum_cycle_seconds=1/3,
                  mgh_input=str(args.mgh),pump_source=str(args.pump_bins) if raw is not None else None)
    offline_df=pd.DataFrame(offline)
    offline_df.groupby(["cohort","lowpass_hz","history_s"])[
        ["foot","raw_dn","enhanced_dn","constrained_dn","raw_supported_dn"]].count().to_csv(out/"offline_summary.csv")
    shifts=pd.DataFrame(matched).groupby(["cohort","lowpass_hz","history_s","method","kind"]).shift_ms
    shifts.agg(["count","median","min","max"]).to_csv(out/"timing_shifts.csv")
    metadata["research_code_sha256"]={p:hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
                                      for p in ("replay_wk_research.py","wave_dn.py","wk_research.py","pw_offline.py")}
    (out/"run.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf8")
    print(f"{len(stats)} method/window rows; {len(offline)} offline middle beats; all baseline DN sequences verified")


if __name__=="__main__":
    main()
