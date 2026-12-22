"""Re-score the published numerical Y and pelvic benchmark arrays, by vessel and variable."""
import argparse
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    out=cli.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    repo=Path(__file__).resolve().parent/"author_sources/1DBloodFlowPINNs"
    source=repo/"Make_Figures"
    def read(path):
        # NPY contains Python objects. Verify the exact upstream blob before unpickling.
        import hashlib
        data=path.read_bytes()
        actual=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
        relative=path.relative_to(repo).as_posix()
        expected=subprocess.check_output(["git","-C",str(repo),"rev-parse",
            "da2b583efc7083a4d6bdbfc4c5deb3e92f380118:"+relative],text=True).strip()
        if actual!=expected:
            raise ValueError(f"unexpected source data: {relative}")
        return np.load(path,allow_pickle=True).item()
    yp=read(source/"Y_shaped_Bifurcation/results_bif.npy")
    reverse=read(source/"Pelvic/results_reverse.npy")
    pelvic=read(source/"Pelvic/test_data.npy")
    np.testing.assert_allclose(reverse["Time_t"].ravel(),pelvic["Time"].ravel(),atol=1e-5)
    rows=[]
    fig,axes=plt.subplots(2,2,figsize=(10,5.5),layout="constrained")
    def evaluate(case,branch,model,unit,t,pred,ref,ax):
        t,pred,ref=[np.asarray(x).ravel() for x in [t,pred,ref]]
        if not len(t)==len(pred)==len(ref) or not np.isfinite(pred).all():
            raise ValueError("unmatched source arrays")
        rows.append(dict(case=case,branch=branch,model=model,unit=unit,samples=len(t),
                         relative_l2=np.linalg.norm(pred-ref)/np.linalg.norm(ref),
                         rmse=np.sqrt(np.mean((pred-ref)**2))))
        if branch==2:
            scale=133.322 if unit=="Pa" else 1.
            if not ax.lines:
                ax.plot(t,ref/scale,"k--",label="DG reference")
            ax.plot(t,pred/scale,label=model)
            ax.set(title=f"{case} vessel {branch}",ylabel="mmHg" if unit=="Pa" else unit,xlabel="Time (s)")
    for i in range(1,4):
        for j,(a,b,unit) in enumerate([("PredPressl_","TestPress_","Pa"),("PredVel_","TestVel_","m/s")]):
            evaluate("Y",i,"PINN",unit,yp["Time_t"],yp[a+str(i)],yp[b+str(i)],axes[0,j])
    for i in range(1,8):
        dg=read(source/f"Pelvic/bif_pred_{i}.npy")
        ref_t=pelvic["Time"].ravel()
        # The DG-with-identified-RCR files use their own absolute start time.
        # Only compare synchronously sampled phases; no phase optimization.
        dg_phase=dg["Time"].ravel()-dg["Time"].ravel()[0]
        np.testing.assert_allclose(dg_phase,ref_t-ref_t[0],atol=1e-5)
        for j,(a,b,unit) in enumerate([("Pressure","TestPress","Pa"),("Velocity","TestVel","m/s")]):
            ref=pelvic[b+str(i)]
            evaluate("Pelvic",i,"PINN",unit,ref_t,reverse[a+"_vessel_"+str(i)],ref,axes[1,j])
            evaluate("Pelvic",i,"DG identified RCR",unit,ref_t,dg[a],ref,axes[1,j])
    for ax in axes.flat:
        ax.legend(fontsize=8)
    fig.savefig(out/"numerical.png",dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out/"branches.csv",index=False)
    print(pd.DataFrame(rows).groupby(["case","model","unit"]).relative_l2.agg(["min","max"]))


if __name__=="__main__":
    main()
