"""Digitize Fig. 2 group means and replay normalized WK3 fitting and sensitivity."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pdfplumber
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares


# Axis calibrations and crop bounds in the fixed 140-dpi crop, in pixels.
# Each tuple: first x, last x, y intercept (value 0), pixels per unit,
# vertical search bounds, start y. The lower margin in SA includes reverse flow.
PANELS = {"CCA_q":(62,393,158,41,44,150,136), "SA_q":(64,395,297,3.7,250,317,295),
          "VA_q":(63,392,498,38.25,404,490,476),
          "CCA_p":(488,817,301,119.5,123,223,214), "SA_p":(487,809,494,107.4,333,424,413)}
PRIORS = {"CCA":(.10,.46), "SA":(.03,1.91), "VA":(.18,.47)}


def digitize(gray, panel):
    left,right,intercept,scale,top,bottom,start = panel
    strength = gaussian_filter1d((255-gray[top:bottom+1,left:right+1].astype(float))/255,
                                 .65, axis=1).T
    y = np.arange(top,bottom+1)
    score = strength[0]-.25*np.abs(y-start)
    previous = np.empty(strength.shape,dtype=int)
    # Vertical error bars are narrow and interrupted; a smooth dark stroke is continuous.
    step = y[:,None]-y[None,:]
    penalty = np.where(np.abs(step)<=8,.08*np.abs(step),1e6)
    for i in range(1,len(strength)):
        candidates = score[None,:]-penalty
        previous[i] = candidates.argmax(axis=1)
        score = candidates.max(axis=1)+strength[i]
    indices = [int(score.argmax())]
    for i in range(len(strength)-1,0,-1):
        indices.append(previous[i,indices[-1]])
    pixel_y = y[indices[::-1]]
    values = (intercept-pixel_y)/scale
    return pixel_y, np.interp(np.arange(100)/100,np.linspace(0,1,len(values)),values)


@njit
def periodic_rk4(q, alpha, c):
    # 10,000 substeps per normalized cycle (dt=1e-4 when T=1).
    n = len(q)
    dt = 1/n
    distal = 1-alpha
    w = 0.
    particular = np.empty(n)
    for i in range(n):
        particular[i] = w
        qa,qb = q[i],q[(i+1)%n]
        mid = .5*(qa+qb)
        k1 = (qa-w/distal)/c
        k2 = (mid-(w+.5*dt*k1)/distal)/c
        k3 = (mid-(w+.5*dt*k2)/distal)/c
        k4 = (qb-(w+dt*k3)/distal)/c
        w += dt*(k1+2*k2+2*k3+k4)/6
    h = -dt/(distal*c)
    pole = 1+h+h*h/2+h**3/6+h**4/24
    return alpha*q+particular + w/(1-pole**n)*pole**np.arange(n)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    out = cli.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    path = Path(__file__).resolve().parent/"文献原文/2023_Tricarico_WK3_TEVAR.pdf"
    if hashlib.sha256(path.read_bytes()).hexdigest()!="8888e2400b12c655544de1d22afa104091b610fe3daf101455970db1144cd070":
        raise ValueError("page calibration requires the original PDF")
    with pdfplumber.open(path) as pdf:
        img = pdf.pages[4].crop((86,92,509,370)).to_image(resolution=140).original
    gray = np.asarray(img.convert("L"))
    waves = {}
    fig,ax = plt.subplots(figsize=(10,6))
    ax.imshow(img)
    for k,panel in PANELS.items():
        pixels,waves[k] = digitize(gray,panel)
        ax.plot(np.arange(panel[0],panel[1]+1),pixels,color="red",lw=.8)
    ax.axis("off")
    fig.savefig(out/"digitization.png",dpi=140,bbox_inches="tight")
    plt.close(fig)
    fig,axes = plt.subplots(3,2,figsize=(9,7),layout="constrained")
    t = np.arange(100)/100
    fine = np.arange(10000)/10000
    omega = 2j*np.pi*np.fft.rfftfreq(100,d=.01)
    rng = np.random.default_rng(20261202)
    metrics = {}
    arrays = dict(phase=t,**waves)
    for (artery,prior),axs in zip(PRIORS.items(),axes):
        q = waves[artery+"_q"]/waves[artery+"_q"].mean()
        p = waves[("SA" if artery=="VA" else artery)+"_p"].copy()
        p /= p.mean()
        q_interp = np.interp(fine,t,q,period=1)
        def pressure(v):
            return periodic_rk4(q_interp,*v)[::100]
        def relative(v,ref):
            return float(np.linalg.norm(v-ref)/np.linalg.norm(ref))
        fit = least_squares(lambda v:pressure(v)-p,prior,method="trf",xtol=.001,ftol=.001,
                            bounds=([.001,.03],[.9,6.]))
        pairs = rng.uniform([.001,.03],[.9,6.],(1500,2))
        def transfer(alpha,c):
            return alpha+(1-alpha)/(1+omega*(1-alpha)*c)
        costs = [np.sum((np.fft.irfft(np.fft.rfft(q)*transfer(*v),n=100)-p)**2) for v in pairs]
        metrics[artery] = {}
        for label,v in (("table2",prior),("group_fit",fit.x)):
            pred = pressure(v)
            inv = np.fft.irfft(np.fft.rfft(p)/transfer(*v),n=100)
            metrics[artery][label] = dict(alpha=v[0],c_norm=v[1],p_relative_l2=relative(pred,p),
                                          q_relative_l2=relative(inv,q))
            axs[0].plot(t,pred,label=label)
            axs[1].plot(t,inv,label=label)
            arrays.update({artery+"_"+label+"_p":pred,artery+"_"+label+"_q":inv})
        axs[0].plot(t,p,"k--",label="Fig. 2 mean")
        axs[1].plot(t,q,"k--",label="Fig. 2 mean")
        axs[0].set(ylabel=artery,title="Normalized pressure")
        axs[1].set(title="Normalized flow")
        arrays.update({artery+"_MC_parameters":pairs,artery+"_MC_SSE":costs})
    axes[0,0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Cardiac phase")
    fig.savefig(out/"waveforms.png",dpi=150)
    plt.close(fig)
    np.savez_compressed(out/"curves.npz",**arrays)
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf8")
    print(metrics)


if __name__=="__main__":
    main()
