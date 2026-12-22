"""Evaluate the frozen local DN visibility rules on archived VitalDB pressure."""
import argparse
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from compare_pythonweb import pressure_input
from dn_visibility import assess_notch


ROOT = Path(__file__).resolve().parent
DATA = ROOT/"author_sources/vitaldb-abp"
PREVIOUS = ROOT/"validation/vitaldb_controls"
OUT = ROOT/"validation/dn_visibility"
KEY = ["caseid","offset_s","left_peak"]


def pressure(caseid, offset):
    with np.load(DATA/f"{caseid}.npz") as d:
        return d["pressure"][(300,600).index(offset)], int(d["fs"])


def blind_review_sheet(beats):
    # Third complete interval in every available window, chosen before any scoring.
    subset = beats.groupby(["caseid","offset_s"], sort=False).nth(2).sample(frac=1, random_state=217)
    subset = subset.reset_index(drop=True)
    subset["item"] = np.arange(1,len(subset)+1)
    subset[["item",*KEY,"right_peak"]].to_csv(OUT/"review_key.csv",index=False)
    for page, start in enumerate(range(0,len(subset),12),1):
        fig, axes = plt.subplots(6,2,figsize=(11,12),layout="constrained")
        rows = subset.iloc[start:start+12]
        for ax,r in zip(axes.flat,rows.itertuples()):
            raw,fs = pressure(r.caseid,r.offset_s)
            a,b = r.left_peak,r.right_peak
            left = max(0,a-round(.05*fs))
            right = min(b,a+round(.62*fs))
            ax.plot((np.arange(left,right)-a)*1000/fs,raw[left:right],lw=1.3,color="#243c50")
            ax.set_title(f"Trace {r.item:02d}",fontsize=11)
            ax.set_xlim(-50,620)
            ax.xaxis.set_major_locator(MultipleLocator(100))
            ax.xaxis.set_minor_locator(MultipleLocator(25))
            ax.grid(axis="x",which="major",alpha=.5)
            ax.grid(axis="x",which="minor",alpha=.2)
        for ax in list(axes.flat)[len(rows):]:
            ax.set_visible(False)
        fig.supxlabel("Time relative to systolic peak (ms)")
        fig.supylabel("Recorded radial pressure (mmHg)")
        fig.savefig(OUT/f"review_{page}.png",dpi=125)
        plt.close(fig)


def score_all(beats, pythonweb):
    sys.path.insert(0,str(pythonweb))
    from my_django_server.abp_model import assess_abp_quality
    rows = []
    probs = pd.read_csv(PREVIOUS/"segments.csv").query("lowpass_hz == 20")
    for (caseid,offset), group in beats.groupby(["caseid","offset_s"]):
        raw,fs = pressure(caseid,offset)
        smooth = pressure_input(raw,fs,20)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sqi = [assess_abp_quality(block,fs)["sqi_mean"] for block in np.split(smooth,6)]
        segments = probs[(probs.caseid==caseid)&(probs.offset_s==offset)]
        for r in group.itertuples():
            a,b = r.left_peak,r.right_peak
            # Join whole-pulse comparators at the same fixed landmark, independently
            # of whether any local or WK detector successfully produced a candidate.
            at_peak = segments[(segments.start_125*fs <= a*125)&(a*125 < segments.end_125*fs)]
            existing = at_peak.iloc[0] if len(at_peak) else {}
            rows.append(dict(caseid=caseid,offset_s=offset,left_peak=a,fs=fs,
                             pythonweb_sqi=sqi[a//(6*fs)],ensemble_p=existing.get("ensemble_p",np.nan),
                             b0_p=existing.get("b0_p",np.nan),**assess_notch(raw,smooth,fs,a,b,b-a)))
    return beats.merge(pd.DataFrame(rows),on=KEY,validate="one_to_one")


def eval_review(beats):
    labels = pd.read_csv(ROOT/"dn_visibility_review.csv")
    key = pd.read_csv(OUT/"review_key.csv")
    rows = key.merge(labels,on=["item",*KEY,"right_peak"],validate="one_to_one").merge(
        beats,on=[*KEY,"right_peak"],validate="one_to_one")
    assert len(rows)==len(key)==len(labels)
    for point in ("wk2_dn","wk3_dn","iem_dn","candidate"):
        ms = (rows[point]-rows.left_peak)*1000/rows.fs
        rows[point+"_interval_error_ms"] = np.maximum(np.maximum(rows.left_ms-ms,ms-rows.right_ms),0)
    rows.to_csv(OUT/"review_results.csv",index=False)
    # Same WK3 position for all ranks. Count known visibility as well as interval
    # error, which is defined only for reviewed clear beats with a reference interval.
    common = rows.dropna(subset=["wk3_dn","pythonweb_sqi","ensemble_p","b0_p"])
    ranks = []
    for n in sorted(set((max(1,len(common)//4),max(1,len(common)//2),len(common)))):
        for method,ascending in [("score",False),("pythonweb_sqi",False),("ensemble_p",True),("b0_p",True)]:
            kept = common.sort_values([method,"item"],ascending=[ascending,True]).head(n)
            clear = kept[kept.visual=="clear"]
            ranks.append(dict(method=method,eligible=len(common),kept=n,visual_clear=len(clear),
                              visual_uncertain=sum(kept.visual=="uncertain"),
                              visual_absent=sum(kept.visual=="absent"),
                              wk3_median_interval_error_ms=clear.wk3_dn_interval_error_ms.median()))
    pd.DataFrame(ranks).to_csv(OUT/"matched_coverage.csv",index=False)
    return rows


def plot_review(rows):
    fig, axes = plt.subplots(2,2,figsize=(10,6),layout="constrained")
    # Include two previously discussed cases, plus the first overconfident and
    # downgraded examples in blinded review order so the failure modes are visible.
    examples = [rows[rows.caseid == 1095], rows[rows.caseid == 1809],
                rows[(rows.visual == "uncertain") & (rows.grade == "clear")],
                rows[(rows.visual == "clear") & (rows.grade == "uncertain")]]
    for ax, matches in zip(axes.flat,examples):
        if matches.empty:
            ax.set_visible(False)
            continue
        r = matches.sort_values("item").iloc[0]
        raw,fs = pressure(int(r.caseid),r.offset_s)
        filtered = pressure_input(raw,fs,20)
        a,b = int(r.left_peak),int(r.right_peak)
        ix = np.arange(max(0,a-round(.06*fs)),min(b,a+round(.53*fs)))
        t = (ix-a)*1000/fs
        ax.plot(t,raw[ix],lw=1.4,color=".65",label="Recorded")
        ax.plot(t,filtered[ix],lw=1.2,color="#234d65",label="20 Hz")
        if np.isfinite(r.left_ms):
            ax.axvspan(r.left_ms,r.right_ms,alpha=.23,color="#69ac81",label="Visual interval")
        for k,marker,color in [("wk3_dn","x","#d0671d"),("candidate","o","#4b2675")]:
            if np.isfinite(r[k]):
                j=int(r[k])
                ax.scatter((j-a)*1000/fs,raw[j],s=52,marker=marker,
                           lw=1.6,facecolors="none" if marker=="o" else color,
                           edgecolors=color if marker=="o" else None,label="WK3" if k=="wk3_dn" else "Local")
        ax.set(title=f"Case {int(r.caseid)}   |   visual: {r.visual}, rule: {r.grade}",
               xlabel="ms from systolic peak",ylabel="mmHg")
    handles = {}
    for ax in axes.flat:
        h,l = ax.get_legend_handles_labels()
        handles.update(zip(l,h))
    fig.legend(handles.values(),handles.keys(),loc="outside upper center",ncol=5,fontsize=9)
    fig.savefig(OUT/"examples.png",dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheets-only",action="store_true")
    parser.add_argument("--pythonweb",type=Path,default=Path("E:/iabp/PythonWeb"))
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    beats = pd.read_csv(PREVIOUS/"dn_pairs.csv")
    blind_review_sheet(beats)
    if args.sheets_only:
        return
    scored = score_all(beats,args.pythonweb)
    scored.to_csv(OUT/"beats.csv",index=False)
    reviewed = eval_review(scored)
    plot_review(reviewed)
    print(scored.grade.value_counts())
    print(pd.crosstab(reviewed.visual,reviewed.grade))


if __name__=="__main__":
    main()
