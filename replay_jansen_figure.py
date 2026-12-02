"""Read Jansen Fig. 1 measured-pressure traces and compare with the published model marker."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pdfplumber
from PIL import Image
from scipy.ndimage import gaussian_filter

from compare_pythonweb import pressure_input
from wave_dn import Config
from wk_research import ResearchDetector,TwoElementControl


def trace_image(rgb,left,right,top,bottom):
    # Trace only black ink. The red simulated diastolic pressure is a separate curve.
    dark=np.clip((245-rgb.max(axis=2))/210,0,1)*np.exp(-np.ptp(rgb,axis=2)/20)
    x=np.arange(left+2,round(left+(right-left)*.875)+1)
    y=np.arange(top+4,bottom-6)
    strength=gaussian_filter(dark[np.ix_(y,x)],(.7,1.)).T
    # First pressures can be read directly from the axis, ~62 and ~60 mmHg.
    score=strength[0]-.06*np.abs(y-(bottom-(bottom-top)*.41))
    previous=np.zeros_like(strength,dtype=int)
    delta=y[:,None]-y[None,:]
    penalty=np.where(abs(delta)<=8,.05*abs(delta),1e6)
    for i in range(1,len(x)):
        costs=score[None,:]-penalty
        previous[i]=costs.argmax(1)
        score=costs.max(1)+strength[i]
    path=[score.argmax()]
    for i in range(len(x)-1,0,-1):
        path.append(previous[i,path[-1]])
    yp=y[path[::-1]]
    native=np.arange(1,176)  # stay strictly within the printed black trace
    px=left+native*(right-left)/200
    p=(bottom-np.interp(px,x,yp))*150/(bottom-top)
    return native,p,x,yp


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    out=cli.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    path=Path(__file__).resolve().parent/"文献原文/2019_Jansen.pdf"
    import hashlib
    if hashlib.sha256(path.read_bytes()).hexdigest()!="06a9c32d40f0bb94eacdc7f4066ac8cae3d06e427c7eb45ca2bf52146744a3f4":
        raise ValueError("unexpected PDF for calibrated axes")
    with pdfplumber.open(path) as pdf:
        item=pdf.pages[2].images[0]
        rgb=np.array(Image.frombytes("RGB",item["srcsize"],item["stream"].get_data()),int)
    red=(rgb[:,:,0]>150)&(rgb[:,:,0]-rgb[:,:,1]>90)
    fig,axes=plt.subplots(2,2,sharex=True,figsize=(10,5),layout="constrained")
    metrics=[]
    arrays={}
    for col,(label,left,right,top,bottom) in enumerate([("Normal",145,820,706,1014),
                                                        ("Augmented",1054,1741,710,1022)]):
        ix,p,x,y=trace_image(rgb,left,right,top,bottom)
        pix=np.arange(left+2,right-2)
        counts=red[top+4:bottom-4,pix].sum(axis=0)
        mark=float(np.mean(pix[counts==counts.max()]))
        ref=(mark-left)*200/(right-left)/250
        t=ix/250
        arrays.update({label+"_t":t,label+"_p":p,label+"_marker_s":ref,
                       label+"_trace_x_pixel":x,label+"_trace_y_pixel":y})
        axes[0,col].plot(t,p,label="Digitized measured pressure",color=".25")
        for cutoff in (0,20):
            for name,model in [("WK2",TwoElementControl(Config(250),min_cycle_s=1/3)),
                               ("WK3",ResearchDetector(Config(250),resistance="fixed",min_cycle_s=1/3))]:
                tr=model.process(pressure_input(p,250,cutoff))
                points=[e for e in tr.events if e.kind=="dn"]
                hints=[e for e in tr.events if e.kind=="prediction"]
                metrics.append(dict(panel=label,outer_lowpass_hz=cutoff,method=name,author_marker_s=ref,
                                    dn_s=[t[e.sample] for e in points],
                                    confirmed_s=[t[e.emitted_sample] for e in points],
                                    dn_minus_marker_ms=[(t[e.sample]-ref)*1000 for e in points],
                                    hint_lead_ms=[(ref-t[e.emitted_sample])*1000 for e in hints]))
                if cutoff==20:
                    line,=axes[1,col].plot(t,tr.flow,label=name)
                    for e in points:
                        axes[1,col].plot(t[e.sample],tr.flow[e.sample],"o",color=line.get_color())
        for ax in axes[:,col]:
            ax.axvline(ref,color="#ab4529",ls=":",label="Paper WKflow marker")
            ax.legend(fontsize=7)
        axes[0,col].set(title=label,ylabel="Pressure (mmHg)")
        axes[1,col].set(xlabel="Time (s)",ylabel="Model flow (mL/s)")
    fig.savefig(out/"comparison.png",dpi=150)
    plt.close(fig)
    np.savez_compressed(out/"figure1.npz",**arrays)
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf8")
    print(metrics)


if __name__=="__main__":
    main()
