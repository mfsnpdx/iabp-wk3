"""Compare fixed WK2 and WK3 on exactly the same native windows and pressure feet."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from replay_wk_research import assisted_windows, mgh_windows
from wave_dn import Config
from wk_research import ResearchDetector,TwoElementControl


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mgh",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parent
    archive=root/"对照基线/WK3_20261201.zip"
    rows,events=[],[]
    examples=set()
    with ZipFile(archive) as z:
        from itertools import chain
        for w in chain(mgh_windows(args.mgh,z),assisted_windows(z)):
            models={"WK2":TwoElementControl(Config(w.fs),min_cycle_s=1/3),
                    "WK3":ResearchDetector(Config(w.fs),resistance="fixed",min_cycle_s=1/3)}
            traces={}
            for name,detector in models.items():
                tr=detector.process(w.p)
                traces[name]=tr
                ds=[e.sample+w.first for e in tr.events if e.kind=="dn" and e.sample+w.first>=w.begin]
                bounds=w.cycles[w.cycles>=w.begin]
                counts=[sum(a<=s<b for s in ds) for a,b in zip(bounds,bounds[1:])]
                meta=dict(record=w.record,first=w.first,score_start=w.begin,lowpass_hz=w.cutoff,
                          history_s=(w.begin-w.first)/w.fs,method=name)
                rows.append(dict(**meta,dn=len(ds),rr=len(counts) if len(bounds) else None,
                                 one=counts.count(1) if len(bounds) else None,
                                 zero=counts.count(0) if len(bounds) else None,
                                 multiple=sum(n>1 for n in counts) if len(bounds) else None))
                events.extend(dict(**meta,kind=e.kind,sample=e.sample+w.first,emitted=e.emitted_sample+w.first)
                              for e in tr.events if e.kind in ("dn","prediction") and e.sample+w.first>=w.begin)
            if w.cutoff!=20 or w.begin!=w.first or w.record in examples:
                continue
            examples.add(w.record)
            fig,axes=plt.subplots(3,1,sharex=True,figsize=(9,5),layout="constrained")
            n=min(len(w.p),round(4*w.fs))
            t=np.arange(n)/w.fs
            axes[0].plot(t,w.p[:n],color=".3",label="20 Hz pressure")
            for (name,tr),ax in zip(traces.items(),axes[1:]):
                ax.plot(t,tr.flow[:n],label=name+" flow")
                idx=np.array([e.sample for e in tr.events if e.kind=="dn" and e.sample<n],int)
                ax.plot(t[idx],tr.flow[idx],"o",label=name+" DN",ms=5)
                axes[0].plot(t[idx],w.p[idx],"o" if name=="WK2" else "x",label=name+" DN",ms=6,mfc="none")
                ax.axhline(0,color=".6",lw=.5)
                ax.set_ylabel("mL/s")
            axes[0].set(ylabel="mmHg",title=w.record)
            for ax in axes:
                ax.legend(loc="upper right",fontsize=8,ncol=3)
            axes[-1].set_xlabel("Time from window start (s)")
            fig.savefig(args.out/(w.record+".png"),dpi=145)
            plt.close(fig)
    pd.DataFrame(rows).to_csv(args.out/"windows.csv",index=False)
    pd.DataFrame(events).to_csv(args.out/"events.csv.gz",index=False)
    print(pd.DataFrame(rows).query("lowpass_hz==20 and history_s==0").groupby(["record","method"])[["dn","one","zero","multiple"]].sum(min_count=1))


if __name__=="__main__":
    main()
