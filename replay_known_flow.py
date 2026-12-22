"""Pressure-only DN replay against the original Osman simulation's independent flow trough."""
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
from scipy.signal import find_peaks

from compare_pythonweb import pressure_input
from wave_dn import Config, Detector
from wk_research import TwoElementControl


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--outer-lowpass",type=int,choices=(0,20),default=20)
    args = cli.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    source = Path(__file__).resolve().parent/"author_sources/WPINN/data/simulated_2E_PDP.zip"
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if sha!="d7726b934d62102ac72f827bfa8fcf8ad4e346496b453c849e858dec0bc49ed5":
        raise ValueError("unexpected author simulation archive")
    with ZipFile(source) as z:
        frame = pd.read_pickle(z.open("simulated_2E_PDP.pkl"))
    rows,excluded = [],[]
    fig,axes = plt.subplots(3,2,figsize=(10,7),layout="constrained")
    for subject,row in frame.iterrows():
        wall = (row.amax,row.p0,row.p1,row.l)
        for b,(time,q,pressure,rp) in enumerate(zip(row.x_time,row.x_flow,row.y_BP,row.Rp)):
            peaks = find_peaks(-q)[0]
            minima = peaks[(peaks>q.argmax()) & (q[peaks]<0)]
            ref = float(time[minima[0]]) if len(minima) else None
            reason = ""
            if not all(np.isfinite(x).all() for x in [time,q,pressure]) or np.any(np.diff(time)<=0):
                reason = "invalid_samples_or_time"
            elif (len(time)-1)/(time[-1]-time[0])<=40:
                reason = "sample_rate_too_low_for_20hz"
            if reason:
                excluded.append(dict(subject=subject,beat=b,reason=reason))
                continue
            # Source timestamps are rounded to milliseconds on an originally uniform
            # 64-point beat grid. Treat average fs as acquisition metadata, retain
            # sample order and score each output on its original native timestamp.
            t = time
            fs = (len(time)-1)/(time[-1]-time[0])
            xf = pressure_input(pressure,fs,args.outer_lowpass)
            detectors = {"WK3_linear":Detector(Config(fs)),
                         "WK2_fixed":TwoElementControl(Config(fs,gain=0)),
                         "WK2_known_parameters":TwoElementControl(Config(fs,initial_rp=rp,gain=0),wall)}
            for name,detector in detectors.items():
                trace = detector.process(xf)
                dn = [e for e in trace.events if e.kind=="dn"]
                hints = [e for e in trace.events if e.kind=="prediction"]
                row_out = dict(subject=subject,beat=b,method=name,fs_hz=fs,reference_s=ref,
                               detection_s=" ".join(f"{t[e.sample]:.9f}" for e in dn),
                               confirmed_s=" ".join(f"{t[e.emitted_sample]:.9f}" for e in dn),
                               hints_s=" ".join(f"{t[e.emitted_sample]:.9f}" for e in hints),
                               count=len(dn),hints=len(hints),matched=0)
                # At most one-to-one association to one reference. Retain additional outputs as FP.
                if ref is not None and dn:
                    select = min(dn,key=lambda e:abs(t[e.sample]-ref))
                    err = (t[select.sample]-ref)*1000
                    row_out.update(nearest_error_ms=err,matched=int(abs(err)<=50+1e-8),
                                   nearest_confirm_error_ms=(t[select.emitted_sample]-ref)*1000)
                if ref is not None and hints:
                    row_out["first_hint_lead_ms"] = (ref-t[hints[0].emitted_sample])*1000
                rows.append(row_out)
                if subject in (0,25,49) and b==0 and name=="WK3_linear":
                    ax1,ax2 = axes[(0,25,49).index(subject)]
                    ax1.plot(time,pressure,label="Pressure")
                    ax1.plot(t,trace.filtered_pressure,label="Causal filtered")
                    ax2.plot(time,q,label="Reference flow")
                    ax2.plot(t,trace.flow,"--",label="WK3 estimate")
                    for ax in (ax1,ax2):
                        if ref is not None:
                            ax.axvline(ref,color="black",label="Reference trough",lw=1)
                        for e in dn:
                            ax.axvline(t[e.sample],color="#bc4822",ls=":",label="DN")
                        for e in hints:
                            ax.axvline(t[e.emitted_sample],color="#266e72",ls="--",label="Hint")
                    ax1.set_ylabel(f"Case {subject+1} (mmHg)")
                    ax2.set_ylabel("mL/s")
                elif subject in (0,25,49) and b==0 and name=="WK2_fixed":
                    ax1,ax2=axes[(0,25,49).index(subject)]
                    ax2.plot(t,trace.flow,color="#38764f",label="WK2 estimate",lw=1.1)
                    for e in dn:
                        ax1.plot(t[e.sample],trace.filtered_pressure[e.sample],"o",mfc="none",
                                 color="#38764f",label="WK2 DN")
                        ax2.plot(t[e.sample],trace.flow[e.sample],"o",mfc="none",
                                 color="#38764f",label="WK2 DN")
    axes[0,0].legend(fontsize=7,ncol=2)
    axes[0,1].legend(fontsize=7,ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("Time from native beat onset (s)")
    fig.savefig(out/"waveforms.png",dpi=155)
    plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(out/"events.csv.gz",index=False,compression="gzip")
    pd.DataFrame(excluded,columns=["subject","beat","reason"]).to_csv(out/"excluded.csv",index=False)
    def summarize(group):
        ref = int(group.reference_s.notna().sum())
        emitted,tp = int(group["count"].sum()),int(group.matched.sum())
        hint = group.first_hint_lead_ms.dropna()
        return dict(beats=len(group),reference=ref,detected=emitted,matched_50ms=tp,
                    sensitivity=tp/ref if ref else None,ppv=tp/emitted if emitted else None,
                    median_nearest_error_ms=group.nearest_error_ms.median(),
                    median_confirmation_error_ms=group.nearest_confirm_error_ms.median(),
                    hints_with_reference=len(hint),early_hints=int((hint>0).sum()),
                    median_first_hint_lead_ms=hint.median())
    result = {m:summarize(g) for m,g in df.groupby("method")}
    individual = [dict(subject=s,method=m,**summarize(g)) for (s,m),g in df.groupby(["subject","method"])]
    pd.DataFrame(individual).to_csv(out/"by_subject.csv",index=False)
    (out/"summary.json").write_text(json.dumps(dict(input_sha256=sha,subjects=len(frame),
            excluded=len(excluded),outer_lowpass_hz=args.outer_lowpass,internal_lowpass_hz=15,
            methods=result),indent=2),encoding="utf8")
    print(result)


if __name__=="__main__":
    main()
