"""Score the published pyPPG benchmark pulses against their two reference readers."""
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import cheby2, filtfilt, find_peaks

from compare_pythonweb import pressure_input
from dn_visibility import assess_notch


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT/"author_sources/pyppg-benchmark/PPG-BP_annot.zip"
OUT = ROOT/"validation/dn_visibility"


def time_values(annotation, name):
    values = np.atleast_1d(annotation.get(name, {}).get("t", [])).astype(float)
    return values[np.isfinite(values)]


def curvature_candidate(wave, fs, start, end):
    """Exploratory shoulder candidate; this deliberately has no visibility gate."""
    peak = start+int(np.argmax(wave[start:end]))
    left = peak+round(.040*fs)
    stop = min(end-1,peak+round(.450*fs),peak+int(.60*(end-start)))
    curvature = np.gradient(np.gradient(wave))
    peaks = find_peaks(curvature[left:stop+1],height=0)[0]+left
    return int(peaks[np.argmax(curvature[peaks])]) if len(peaks) else np.nan


def main():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != "ea35c29a6afcf494c4f233e0aec94b6d9cb16f39406891e1e910b70fa1779932":
        raise ValueError("Unexpected public benchmark archive")
    OUT.mkdir(parents=True,exist_ok=True)
    rows, shoulders = [], []
    examples = {}
    with ZipFile(ARCHIVE) as z:
        def read(name):
            return loadmat(BytesIO(z.read(name)),simplify_cells=True)

        for record in read("PPG-BP_ref1.mat")["ppg_data"]:
            name, raw, fs = record["name"], record["sig"], int(record["fs"])
            ann = [read(f"{who}final_PPG-BP_annot/merged/{name}.mat")["annot"] for who in ("MG","PC")]
            # Only MG onset and offset identify the preselected pulse. Locate its
            # systolic peak from the waveform. Neither reader's DN enters scoring.
            bounds = time_values(ann[0],"os")
            if len(bounds)!=2:
                raise ValueError(f"Unexpected boundaries for {name}")
            start,end = np.rint(bounds*fs).astype(int)
            if not 0 <= start < end <= len(raw):
                raise ValueError(f"Invalid pulse bounds for {name}")
            # Separate sensitivity analysis using the published pyPPG default
            # waveform preprocessing. This is offline and suppresses acquisition noise.
            b,a = cheby2(4,20,[.5000001,12],"bandpass",fs=fs)
            win = round(.05*fs)
            prefiltered = filtfilt(np.ones(win)/win,1,filtfilt(b,a,raw))
            outputs = {}
            for key,source in [("native",raw),("prefiltered",prefiltered)]:
                smooth = pressure_input(source,fs,20)
                peak = start+int(np.argmax(smooth[start:end]))
                outputs[key] = (peak,assess_notch(source,smooth,fs,peak,end,end-start))
            shoulder = curvature_candidate(prefiltered,fs,start,end)
            labels = []
            for annotation in ann:
                t = time_values(annotation,"dn")
                if len(t)>1 or np.any((t<bounds[0])|(t>bounds[1])):
                    raise ValueError(f"Unexpected DN for {name}: {t}")
                labels.append(t[0]*1000 if len(t) else np.nan)
            nref = int(np.isfinite(labels).sum())
            reference = np.mean(labels) if nref==2 else np.nan
            shoulders.append(dict(record=name,readers=nref,candidate=shoulder,ref_ms=reference,
                                  error_ms=shoulder*1000/fs-reference))
            for key,(peak,result) in outputs.items():
                rows.append(dict(record=name,input=key,fs=fs,start=start,end=end,peak=peak,readers=nref,
                                 mg_ms=labels[0],pc_ms=labels[1],ref_ms=reference,
                                 error_ms=result["candidate"]*1000/fs-reference,**result))
            category=(nref,outputs["native"][1]["grade"])
            if category not in examples:
                examples[category]=(name,raw[start:end],prefiltered[start:end],start,fs,reference,
                                    outputs["native"][1]["candidate"],shoulder)
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"ppg_beats.csv",index=False)
    pd.DataFrame(shoulders).to_csv(OUT/"ppg_curvature.csv",index=False)
    print(pd.crosstab([df.input,df.readers],df.grade))
    for grade,g in df[df.readers==2].groupby(["input","grade"]):
        e = g.error_ms.dropna().abs()
        print(grade,len(g),len(e),e.median(),(e<=25).sum(),(e<=50).sum(),e.quantile(.90))
    fig,axes = plt.subplots(1,3,figsize=(11,3.3),layout="constrained")
    for ax,category in zip(axes,[(2,"clear"),(2,"unresolved"),(0,"unresolved")]):
        name,raw,filt,start,fs,ref,candidate,shoulder = examples[category]
        t=np.arange(len(raw))*1000/fs
        for y,c,l in [(raw,".72","Recorded"),(filt,"#234d65","pyPPG prefilter")]:
            ax.plot(t,(y-y.min())/max(np.ptp(y),1e-9),color=c,label=l,lw=1)
        if np.isfinite(ref):
            ax.axvline(ref-start*1000/fs,color="#277249",label="Two-reader mean")
        if np.isfinite(candidate):
            ax.axvline((candidate-start)*1000/fs,color="#a45718",ls="--",label="Local (native)")
        if np.isfinite(shoulder):
            ax.axvline((shoulder-start)*1000/fs,color="#62479c",ls=":",label="Curvature")
        ax.set(title=f"{name} | native: {category[1]}",xlabel="ms from pulse onset",ylabel="Scaled amplitude")
    axes[0].legend(fontsize=7)
    fig.savefig(OUT/"ppg_examples.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    main()
