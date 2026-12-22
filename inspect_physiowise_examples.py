"""Compare observable pressure troughs with the five published expert markers in Fig. 3."""
import argparse
import hashlib
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pdfplumber
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks, savgol_filter


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    out=cli.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    pdf_path=Path(__file__).resolve().parent/"文献原文/2023_Saffarpour_Physiowise_DN.pdf"
    if hashlib.sha256(pdf_path.read_bytes()).hexdigest()!="0eb63fb14a61ff9cc825feeda47ae15cbe7cb1d2833b96b3eedcda0d9f2e1024":
        raise ValueError("unexpected paper for calibrated axes")
    with pdfplumber.open(pdf_path) as pdf:
        rgb=np.array(Image.open(io.BytesIO(pdf.pages[23].images[0]["stream"].get_rawdata())),float)
    blue=np.maximum(rgb[:,:,2]-rgb[:,:,0],0)
    panels=[(14,198,183,.6),(222,407,383,.5),(430,615,622,.5),
            (639,823,818,.5),(847,1033,1036,.6)]
    fig,axes=plt.subplots(1,5,figsize=(12,2.5),layout="constrained",sharey=True)
    rows=[]
    # Trace the connected blue pressure stroke by spatial continuity. The expert
    # marker is independently read from the tallest column of separated blue dots.
    for i,((left,end,tick,tick_s),ax) in enumerate(zip(panels,axes),1):
        x=np.arange(left,end+1)
        y=np.arange(7,90)
        ink=blue[np.ix_(y,x)]
        scale=(tick-left)/tick_s
        column_score=(ink>22).sum(0)
        mark=np.flatnonzero(column_score>=column_score.max()-1).mean()/scale
        strength=gaussian_filter(ink,(.6,1)).T/110
        delta=y[:,None]-y[None,:]
        penalty=np.where(np.abs(delta)<=8,.06*np.abs(delta),1e6)
        score=strength[0]-.1*np.abs(y-88)
        previous=np.zeros_like(strength,dtype=int)
        for j in range(1,len(x)):
            candidates=score[None,:]-penalty
            previous[j]=candidates.argmax(1)
            score=candidates.max(1)+strength[j]
        path=[score.argmax()]
        for j in range(len(x)-1,0,-1):
            path.append(previous[j,path[-1]])
        raw=(89-y[path[::-1]])/82
        sample_t=np.arange(0,(end-left)/scale,.01)
        shape=np.interp(sample_t,(x-left)/scale,raw)
        smooth=savgol_filter(shape,5,2)
        sys=int(smooth.argmax())
        valleys=find_peaks(-smooth)[0]
        eligible=valleys[(valleys>=sys+5)&(valleys<len(smooth)-2)]
        candidate=sample_t[eligible[0]] if len(eligible) else None
        rows.append(dict(panel=i,expert_s=mark,shape_trough_s=candidate,
                         difference_ms=(candidate-mark)*1000 if candidate is not None else None))
        ax.plot(sample_t,shape,label="Digitized ABP")
        ax.axvline(mark,ls=":",color="#265470",label="Expert")
        if candidate is not None:
            ax.plot(candidate,shape[eligible[0]],"o",color="#a34828",label="First trough")
        ax.set(title=f"Fig. 3, beat {i}",xlabel="Time (s)")
    axes[0].set_ylabel("Normalized height")
    axes[0].legend(fontsize=7)
    fig.savefig(out/"figure3.png",dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out/"figure3.csv",index=False)
    print(rows)


if __name__=="__main__":
    main()
