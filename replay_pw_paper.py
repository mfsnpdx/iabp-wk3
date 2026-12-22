"""Mayer-wave removal and published penalty-weight controls on the same three-beat windows."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from pw_closed_loop import closed_loop_three_beats
from replay_pw_closed import pump_pressure_windows
from replay_wk_research import mgh_windows
from wave_dn import Config
from wk_research import ResearchDetector


def remove_mayer(p,fs,feet):
    """Offline sinusoid fitted to diastolic minima. Exclude unresolved frequencies."""
    if len(feet)<6 or not np.isfinite(p).all():
        return p,dict(reason="insufficient_finite_feet")
    t=np.array(feet)/fs
    frequencies=np.linspace(.04,.15,111)
    frequencies=frequencies[frequencies*(t[-1]-t[0])>=2]
    if not len(frequencies):
        return p,dict(reason="less_than_two_periods")
    smooth=savgol_filter(p,max(5,2*int(.015*fs)+1),3)
    measured=smooth[feet]
    null=np.sum((measured-measured.mean())**2)
    if null<1e-12:
        return p,dict(reason="constant_minima")
    def design(tt,f):
        return np.column_stack([np.ones(len(tt)),np.sin(2*np.pi*f*tt),np.cos(2*np.pi*f*tt)])
    fits=[]
    for f in frequencies:
        design_matrix=design(t,f)
        beta=np.linalg.lstsq(design_matrix,measured,rcond=None)[0]
        fits.append((np.sum((design_matrix@beta-measured)**2),f,beta))
    error,f,beta=min(fits,key=lambda x:x[0])
    bic_gain=len(t)*np.log(null/max(1e-14,error))-3*np.log(len(t))
    report=dict(frequency_hz=f,amplitude_mmhg=np.hypot(*beta[1:]),bic_gain=bic_gain)
    if bic_gain<=0:
        return p,dict(reason="constant_preferred",**report)
    oscillation=design(np.arange(len(p))/fs,f)[:,1:]@beta[1:]
    return p-oscillation,dict(reason="removed",**report)


def vote(a,b):
    if pd.isna(a):
        return b
    if pd.isna(b):
        return a
    return .5*(a+b)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--mgh",required=True,type=Path)
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parent
    archive=root/"对照基线/WK3_20261201.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest()!="608719fceff6f3d1e1431cbc6421cbf950f629f667fd85811dc97568778ea592":
        raise ValueError("baseline archive mismatch")
    original=pd.read_csv(root/"validation/wk_dn_confirmed/offline.csv")
    # Optional voting rule from §5.5, with the SAME post-peak trough rule applied
    # to measured and reduced-RC signals. Retain model fit failures separately.
    original["illustrative_vote"]= [vote(a,b) for a,b in zip(original.raw_dn,original.enhanced_dn)]
    original[["record","first","score_start","lowpass_hz","foot","raw_dn","enhanced_dn",
              "illustrative_vote"]].to_csv(args.out/"vote.csv",index=False)
    ref=pd.read_csv(root/"validation/pw_three_beat_controls/paired.csv")
    ref=ref[(ref.lowpass_hz==20)&(ref.history_s==0)]
    rows,preprocessing=[],[]
    with ZipFile(archive) as z:
        def streams():
            for w in mgh_windows(args.mgh,z):
                if w.cutoff==20 and w.first==w.begin:
                    mask=np.zeros(len(w.p),bool)
                    mask[w.cycles-w.first]=True
                    yield w.record,w.first,w.fs,w.p,mask
            for (record,first,_,cutoff),fs,p in pump_pressure_windows(z):
                if cutoff==20:
                    yield record,first,fs,p,None
        for record,start,fs,p,mask in streams():
            tr=ResearchDetector(Config(fs,external_cycles=mask is not None)).process(p,mask)
            feet=[e.sample for e in tr.events if e.kind=="upstroke"]
            clean,info=remove_mayer(p,fs,feet)
            preprocessing.append(dict(record=record,first=start,**info))
            for r in ref[(ref.record==record)&(ref["first"]==start)].itertuples():
                points=np.array([r.first_foot,r.foot,r.end,r.last_foot],int)-start
                for prep,signal in [("original",p),("mayer",clean)]:
                    if prep=="mayer" and info["reason"]!="removed":
                        continue
                    result,_,_=closed_loop_three_beats(signal,fs,points,int(r.available)-start,paper_weights=True)
                    for key in ("foot","end","last_foot","available","fit_dn","raw_dn"):
                        if result.get(key) is not None:
                            result[key]+=start
                    if prep=="mayer":
                        result["available"]=max(result["available"],start+len(p)-1)
                    rows.append(dict(record=record,first=start,preprocessing=prep,
                                     original_status=r.reason,**result))
    pd.DataFrame(preprocessing).to_csv(args.out/"mayer.csv",index=False)
    result=pd.DataFrame(rows)
    result.to_csv(args.out/"paper_weights.csv",index=False)
    counts=result.groupby(["preprocessing","reason"]).size()
    counts.to_csv(args.out/"counts.csv",header=["windows"])
    print(counts)


if __name__=="__main__":
    main()
