"""Tricarico-inspired one-factor WK3 sensitivity on the unchanged MGH043 pressure windows."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from replay_wk_research import mgh_windows
from wave_dn import Config
from wk_research import ResearchDetector


ROOT = Path(__file__).resolve().parent
EXAMPLE_R = 482556
LARGEST_SHIFT_R = 485398  # Largest positive alpha_high shift among one-DN RR pairs in this replay.
CASES = [("base",1.,1.),("alpha_low",.75,1.),("alpha_high",1.25,1.),
         ("compliance_low",1.,.75),("compliance_high",1.,1.25)]


def measure(window, archived, rows):
    default=Config(window.fs)
    total=default.z0+default.initial_rp
    traces={}
    for name,ratio,c_factor in CASES:
        r1=default.z0*ratio
        cfg=Config(window.fs,z0=r1,initial_rp=default.initial_rp if ratio==1 else total-r1,
                   compliance=default.compliance*c_factor)
        trace=ResearchDetector(cfg,resistance="fixed",min_cycle_s=1/3).process(window.p)
        feet=[(e.sample,e.emitted_sample) for e in trace.events if e.kind=="upstroke"]
        if name=="base":
            base_feet=feet
            for kind in ("upstroke","dn","prediction"):
                actual=[e.sample+window.first for e in trace.events if e.kind==kind]
                assert actual==archived[archived.kind.eq(kind)]["sample"].tolist()
        else:
            assert feet==base_feet
        traces[name]=trace
        for left,right in zip(window.cycles,window.cycles[1:]):
            l,r=int(left-window.first),int(right-window.first)
            dn=[e.sample for e in trace.events if e.kind=="dn" and l<=e.sample<r]
            pred=[e.emitted_sample for e in trace.events if e.kind=="prediction" and l<=e.emitted_sample<r]
            rows.append(dict(case=name,first=window.first,left=left,right=right,fs=window.fs,
                             alpha=r1/total,C=cfg.compliance,kappa=total*cfg.compliance/((r-l)/window.fs),
                             dn_count=len(dn),dn_samples=" ".join(str(x+window.first) for x in dn),
                             prediction_samples=" ".join(str(x+window.first) for x in pred),
                             peak_ml_s=float(trace.flow[l:r].max()),
                             negative_valley_ml_s=float(trace.flow[dn[0]]) if len(dn)==1 else None))
    return traces


def draw(window,traces,out,r_sample):
    left=r_sample-window.first
    right=int(window.cycles[np.searchsorted(window.cycles,r_sample)+1])-window.first
    idx=np.arange(left,right)
    t=(idx-left)*1000/window.fs
    fig,ax=plt.subplots(3,1,figsize=(8.8,6.6),sharex=True,layout="constrained")
    fig.suptitle("同一压力输入，分别改变 WK3 阻力分配与顺应性",fontsize=16,fontweight="bold")
    ax[0].plot(t,window.p[idx],color="#31464b",lw=1.9)
    ax[0].set_ylabel("输入压力（mmHg）")
    colors=["#00756c","#38424e","#c05027"]
    for panel,prefix,title in [(ax[1],"alpha","近端阻力占比"),(ax[2],"compliance","顺应性")]:
        for color,case,factor in zip(colors,(prefix+"_low","base",prefix+"_high"),("0.75","1.00","1.25")):
            tr=traces[case]
            panel.plot(t,tr.flow[idx],color=color,lw=1.5,label=title+" × "+factor)
            for kind,marker in [("prediction","v"),("dn","o")]:
                pts=[e.sample for e in tr.events if e.kind==kind and left<=e.sample<right]
                panel.scatter((np.array(pts)-left)*1000/window.fs,tr.flow[pts],color=color,
                              marker=marker,s=34,zorder=4)
        panel.legend(loc="upper right",fontsize=9)
        panel.axhline(0,color="#7e8b90",ls="--",lw=.8)
        panel.set_ylabel("估算流量（mL/s）")
    for panel in ax:
        panel.spines[["right","top"]].set_visible(False)
        panel.grid(axis="y",alpha=.18)
    ax[0].set_title("MGH043 停泵记录，360 Hz  •  三角为 20% 提示，圆点为首个负谷",fontsize=10)
    ax[-1].set(xlim=(0,t[-1]),xlabel=f"距 R 标注 {r_sample} 的时间（ms）")
    filename="wk_sensitivity.png" if r_sample==EXAMPLE_R else "wk_sensitivity_largest_shift.png"
    fig.savefig(out/filename,dpi=165)
    plt.close(fig)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mgh",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    archived=pd.read_csv(ROOT/"validation/wk_dn_confirmed/events.csv")
    archived=archived[archived.record.eq("mgh043") & archived.history_s.eq(0)
                      & archived.lowpass_hz.eq(20) & archived.method.eq("pressure_333ms/fixed/linear")]
    rows=[]
    with ZipFile(ROOT/"对照基线/WK3_20261201.zip") as baseline:
        for w in mgh_windows(args.mgh,baseline):
            if w.record!="mgh043":
                break
            if w.first!=w.begin or w.cutoff!=20:
                continue
            traces=measure(w,archived[archived["first"].eq(w.first)],rows)
            for r_sample in (EXAMPLE_R,LARGEST_SHIFT_R):
                if r_sample in w.cycles:
                    draw(w,traces,args.out,r_sample)
            if LARGEST_SHIFT_R in w.cycles:
                for name,tr in traces.items():
                    print(name,"Q at base DN:",round(tr.flow[485541-w.first],2),
                          [(e.kind,e.sample+w.first,e.beat) for e in tr.events
                           if LARGEST_SHIFT_R<=e.sample+w.first<485749 and e.kind in ("dn","upstroke")])
    df=pd.DataFrame(rows)
    assert df.groupby("case").size().eq(32).all() and len(df)==160
    singly=df[df.dn_count.eq(1)].pivot(index="left",columns="case",values="dn_samples")
    shift=singly.alpha_high.dropna().astype(int)-singly.base.dropna().astype(int)
    assert shift.idxmax()==LARGEST_SHIFT_R
    df.to_csv(args.out/"wk_sensitivity_rr.csv",index=False)
    print(df[df.left.eq(EXAMPLE_R)][["case","dn_samples","prediction_samples","peak_ml_s","negative_valley_ml_s"]].to_string(index=False))
    print(df.assign(single=df.dn_count==1).groupby("case").single.sum())


if __name__=="__main__":
    main()
