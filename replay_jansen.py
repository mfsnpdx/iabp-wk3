"""Run same-beat WKflow reconstruction on the frozen MGH pressure windows."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from jansen_beat import beat
from replay_wk_research import mgh_windows
from wave_dn import Config
from wk_research import ResearchDetector


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mgh",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    folder = Path(__file__).resolve().parent/"对照基线"
    manifest = json.loads((folder/"核对记录.json").read_text(encoding="utf8"))
    archive = folder/manifest["snapshot"]
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=manifest["snapshot_sha256"]:
        raise ValueError("baseline archive changed")
    rows, rr_rows, plots = [], [], set()
    with ZipFile(archive) as frozen:
        for w in mgh_windows(args.mgh,frozen):
            fs = w.fs
            for gate in ("pressure_333ms","native"):
                detector = ResearchDetector(Config(fs,external_cycles=gate=="native"),
                                            resistance="fixed",min_cycle_s=1/3 if gate=="pressure_333ms" else 0)
                mask = np.zeros(len(w.p),bool)
                mask[w.cycles-w.first] = True
                trace = detector.process(w.p,mask if gate=="native" else None)
                feet = [e for e in trace.events if e.kind=="upstroke"]
                rp,points = 1.,[]
                meta = dict(record=w.record,first=w.first,score_start=w.begin,
                            lowpass_hz=w.cutoff,history_s=(w.begin-w.first)/fs,gate=gate)
                for left,right in zip(feet,feet[1:]):
                    p = trace.filtered_pressure[left.sample:right.sample+1]
                    row,signals = beat(p,fs,w.aorta,rp,left.emitted_sample-1-left.sample)
                    previous = rp
                    rp = row.get("rp",rp)
                    if row.get("dn_index") is not None:
                        dn = w.first+left.sample+row["dn_index"]
                        points.append(dn)
                        row.update(dn=dn,available_delay_ms=(right.emitted_sample+w.first-dn)*1000/fs)
                    if right.emitted_sample+w.first<w.begin:
                        continue
                    rows.append(dict(**meta,start=w.first+left.sample,end=w.first+right.sample,
                                     available=w.first+right.emitted_sample,previous_rp=previous,**row))
                    if row["status"]=="ok" and w.cutoff==20 and meta["history_s"]==0 and gate=="pressure_333ms" and w.record not in plots:
                        plots.add(w.record)
                        t = np.arange(len(p))/fs
                        fig,axes = plt.subplots(2,1,sharex=True,figsize=(7,4),layout="constrained")
                        axes[0].plot(t,p,label="Measured (filtered)")
                        axes[0].plot(t,signals["no_augmentation_pressure"],"--",label="Zero diastolic inflow")
                        axes[1].plot(t,signals["provisional_flow"],label="Previous R")
                        axes[1].plot(t,signals["final_flow"],"--",label="Updated R")
                        for ax in axes:
                            ax.axvline(row["dn_index"]/fs,color=".35",ls=":",label="Final minimum")
                            ax.legend(fontsize=8)
                        axes[0].set(ylabel="Pressure (mmHg)",title=w.record)
                        axes[1].set(xlabel="Time from pressure foot (s)",ylabel="Model flow (mL/s)")
                        fig.savefig(args.out/(w.record+".png"),dpi=150)
                        plt.close(fig)
                        np.savez_compressed(args.out/(w.record+".npz"),t=t,pressure=p,**signals)
                bounds = w.cycles[w.cycles>=w.begin]
                for l,r in zip(bounds,bounds[1:]):
                    rr_rows.append(dict(**meta,left=l,right=r,count=sum(l<=v<r for v in points)))
    pd.DataFrame(rows).to_csv(args.out/"beats.csv",index=False)
    pd.DataFrame(rr_rows).to_csv(args.out/"rr.csv",index=False)
    print(pd.DataFrame(rows).groupby(["record","status"]).size())


if __name__=="__main__":
    main()
