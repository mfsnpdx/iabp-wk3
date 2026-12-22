"""Aggregate fixed comparisons without choosing parameters from DN match rates."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    root=Path(__file__).resolve().parent
    v=root/"validation"
    out=v/"paper_comparison"
    out.mkdir(exist_ok=True)
    wp=pd.DataFrame([json.loads(p.read_text()) for p in sorted((v/"author_wpinn").glob("*.json"))])
    counts=wp.groupby(["target","percentile","model"]).size()
    if len(counts)!=8 or not counts.eq(5).all():
        raise ValueError("all 40 notebook runs must be present")
    def std_ddof0(series):
        return series.std(ddof=0)  # np.std convention in the authors' notebook
    wp.groupby(["target","percentile","model"])[["wave_rmse","endpoint_rmse"]].agg(
        ["mean",std_ddof0,"count"]).to_csv(out/"wpinn_5_seeds.csv")
    extra=pd.DataFrame([json.loads(p.read_text()) for p in (v/"author_wpinn_extra").glob("*.json")])
    seven=pd.concat([extra,wp.query("target=='SBP' and percentile==2.5 and repetition==0")])
    if len(seven)!=7:
        raise ValueError("missing extra model run")
    seven.sort_values("model").to_csv(out/"wpinn_seven.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(9,3.4),layout="constrained")
    for i,name in enumerate(["CONV","PDP2"]):
        with np.load(v/"author_wpinn"/f"SBP_2.5_{name}_e64_r0.npz") as z:
            axes[0].plot(z["prediction"][0],label=name)
            if i==0:
                axes[0].plot(z["reference"][0],"k--",label="Reference")
    axes[0].set(xlabel="Sample in held-out beat",ylabel="Pressure (mmHg)",title="Osman public example")
    for stage in ["restored","after_200_steps"]:
        with np.load(v/"author_kissas"/(stage+".npz")) as z:
            axes[1].plot(z["time_s"],z["velocity_m_s"],label=stage)
            if stage=="restored":
                axes[1].plot(z["time_s"],z["reference_velocity_m_s"],"k--",label="MRI")
    axes[1].set(xlabel="Time (s)",ylabel="Velocity (m/s)",title="Kissas Aorta3 measurement")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.savefig(out/"author_outputs.png",dpi=145)
    plt.close(fig)

    rr=pd.read_csv(v/"jansen_fullbeat/rr.csv").query("gate=='pressure_333ms' and history_s==0 and lowpass_hz==20")
    js=pd.read_csv(v/"jansen_fullbeat/beats.csv").query("gate=='pressure_333ms' and history_s==0 and lowpass_hz==20 and status=='ok'")
    ev=pd.read_csv(v/"local_wk2/events.csv.gz").query("kind=='dn' and history_s==0 and lowpass_hz==20")
    acquisition=pd.read_csv(v/"wk_dn_confirmed/windows.csv",usecols=["record","fs_hz"]).drop_duplicates()
    fs=acquisition.set_index("record").fs_hz.to_dict()
    pairs=[]
    for r in rr.itertuples():
        group=ev[(ev.record==r.record)&(ev.score_start==r.score_start)]
        candidates={m:group.loc[(group.method==m)&group["sample"].between(r.left,r.right-1),"sample"].tolist()
                    for m in ["WK2","WK3"]}
        candidates["Jansen"]=js.loc[(js.record==r.record)&(js.score_start==r.score_start)&js.dn.between(r.left,r.right-1),"dn"].tolist()
        for a,b in [("WK2","WK3"),("Jansen","WK3")]:
            p,q=candidates[a],candidates[b]
            # Single-to-single RR only; store coverage including every rejected RR.
            pairs.append(dict(record=r.record,score_start=r.score_start,left=r.left,right=r.right,
                              candidate=a,reference=b,n_candidate=len(p),n_reference=len(q),
                              delta_ms=(p[0]-q[0])/fs[r.record]*1000 if len(p)==len(q)==1 else None))
    paired=pd.DataFrame(pairs)
    paired.to_csv(out/"local_rr_pairs.csv",index=False)
    print(paired.groupby(["record","candidate"]).delta_ms.agg(["count","median","min","max"]))
    receipts={}
    for f in ["reproduce_wpinn.py","reproduce_kissas.py","reproduce_kissas_rcr.py","reproduce_tricarico.py",
              "reproduce_anagn.py","reproduce_kissas_figures.py","jansen_beat.py","replay_jansen.py","replay_jansen_figure.py","pw_closed_loop.py",
              "replay_pw_paper.py","inspect_physiowise_examples.py","replay_known_flow.py","replay_local_wk2.py","wk_research.py","detect_dn.py",
              "author_sources/WPINN/data/example_data.pkl","author_sources/WPINN/data/simulated_2E_PDP.zip",
              "author_sources/1DBloodFlowPINNs/Find_RCR/results_real.npy",
              "author_sources/1DBloodFlowPINNs/Tutorial/SavedModels/CarotidBifurcation.ckpt.data-00000-of-00001",
              "author_sources/self_scaled_algorithms_pinns/modified_optimize.py"]:
        receipts[f]=hashlib.sha256((root/f).read_bytes()).hexdigest()
    (out/"sha256.json").write_text(json.dumps(receipts,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
