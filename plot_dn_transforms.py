"""Replay the first MGH043 study window and show the waveforms used for DN decisions."""
import argparse
from pathlib import Path
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from compare_pythonweb import pressure_input
from pw_closed_loop import closed_loop_three_beats
from pw_offline import offline_three_beats
from replay_wk_research import mgh_windows
from wave_dn import Config
from wk_research import ResearchDetector


ROOT = Path(__file__).resolve().parent
INK, MUTED, IEM, WK, GREEN = "#1e3544", "#6b7785", "#2763a0", "#ba491f", "#007762"
GATE = "pressure_333ms"
EXAMPLES = (482556, 482913)  # Adjacent annotated cycles in the fixed first 6 s window.


def decoration(ax):
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",color="#dce3e5",lw=.6)
    ax.tick_params(length=3)


def dot(ax,t,y,color,marker="o",label=None):
    style={"edgecolors":color,"facecolors":"none"} if marker=="o" else {"color":color}
    ax.scatter(t,y,s=57,marker=marker,linewidths=1.7,label=label,zorder=5,**style)


def read_rows(folder,file,first):
    rows=pd.read_csv(folder/file)
    return rows[rows.record.eq("mgh043") & rows["first"].eq(first)
                & rows.history_s.eq(0) & rows.lowpass_hz.eq(20)]


def traces_for(w,events):
    traces={}
    for gate,rp,wall in [
            ("pressure","fixed","linear"),(GATE,"fixed","linear"),
            (GATE,"feedback","linear"),(GATE,"end_match","linear"),
            (GATE,"feedback","C(P)"),(GATE,"feedback","C(P)+Z(P)")]:
        name="/".join((gate,rp,wall))
        tr=ResearchDetector(Config(w.fs),resistance=rp,min_cycle_s=1/3 if gate==GATE else 0,
                            aorta=w.aorta if wall!="linear" else None,
                            pressure_impedance=wall=="C(P)+Z(P)").process(w.p)
        saved=events[events.method.eq(name)]
        for kind in ("dn","prediction","upstroke","suppressed_upstroke"):
            want=saved[saved.kind.eq(kind)]
            assert [(e.sample+w.first,e.emitted_sample+w.first) for e in tr.events if e.kind==kind
                    ]==list(zip(want["sample"],want.emitted))
        traces[name]=tr
    return traces


def iem_and_wk(w,module,traces,out):
    y=module.preprocess_signal(w.p,w.fs)
    residual,trend=module.iem_method(y,w.fs)
    assert np.allclose(y,trend+residual)
    dn,sys_peaks,_=module.detect_dicrotic_notch(w.p,w.fs)
    assert list(w.first+np.asarray(dn))==w.legacy_dn
    tr=traces[GATE+"/feedback/linear"]
    sp=np.asarray(sys_peaks)
    min_offset=int(.15*np.diff(sp).mean())  # This 6 s window has multiple SYS.
    fig,axes=plt.subplots(4,2,figsize=(12.0,8.1),sharex="col",sharey="row",layout="constrained")
    fig.suptitle("同一段压力在 IEM 和 WK 中变成了什么",fontweight="bold",fontsize=17)
    notes=[]
    for j,absolute in enumerate(EXAMPLES):
        left=absolute-w.first
        right=w.cycles[np.searchsorted(w.cycles,absolute)+1]-w.first
        samples=np.arange(left,right)
        t=lambda i:(np.asarray(i)-left)*1000/w.fs
        (i_dn,)=[int(n) for n in dn if left<=n<right]
        (d,)=[e for e in tr.events if e.kind=="dn" and left<=e.sample<right]
        pred=next(e for e in tr.events if e.kind=="prediction" and e.beat==d.beat)
        foot=next(e for e in tr.events if e.kind=="upstroke" and e.beat==d.beat)
        sys_index=np.searchsorted(sp,i_dn,side="right")-1
        begin=sp[sys_index]+min_offset
        end=sp[sys_index+1] if sys_index+1<len(sp) else len(residual)
        troughs,properties=find_peaks(-residual[begin:end],prominence=.015)
        assert troughs[0]+begin==i_dn
        all_low,all_props=find_peaks(-residual[begin:end],prominence=0)
        near=np.argmin(np.abs(all_low+begin-d.sample))
        near_sample=all_low[near]+begin
        near_prom=all_props["prominences"][near]
        ax=axes[0,j]
        ax.set_title(f"R 样本 {absolute}　｜　两法"+("同点" if d.sample==i_dn else f"相差 {abs(t(i_dn)-t(d.sample)):.0f} ms"))
        ax.plot(t(samples),w.p[samples],color=INK)
        dot(ax,t(i_dn),w.p[i_dn],IEM,"o","IEM 候选")
        dot(ax,t(d.sample),w.p[d.sample],WK,"x","WK 候选")
        ax=axes[1,j]
        ax.plot(t(samples),y[samples],color=INK,label="归一化压力")
        ax.plot(t(samples),trend[samples],color="#966d27",ls="--",label="IEM 包络均值的累积（STS）")
        ax=axes[2,j]
        ax.axvspan(max(0,t(begin)),min(t(right-1),t(end)),color="#e8f0f8",label="对应 SYS 的搜索窗")
        ax.axhline(0,color=MUTED,lw=.8)
        ax.plot(t(samples),residual[samples],color=IEM)
        dot(ax,t(i_dn),residual[i_dn],IEM,"o","首个合格负谷")
        if near_sample!=i_dn:
            ax.annotate(f"较早负谷，窗内突出度 {near_prom:.3f}",xy=(t(near_sample),residual[near_sample]),
                        xytext=(t(near_sample)+35,.11),fontsize=9,color=INK,
                        arrowprops={"arrowstyle":"->","color":INK,"lw":1.0})
        ax=axes[3,j]
        ax.axhline(0,color=MUTED,lw=.8)
        ax.plot(t(samples),tr.flow[samples],color=WK)
        active=np.arange(foot.sample,pred.sample+1)
        threshold=.2*np.maximum.accumulate(tr.flow[active])
        valid=active>=foot.emitted_sample
        ax.plot(t(active[valid]),threshold[valid],ls="--",color=GREEN,lw=1.4,label="已见峰值的 20%")
        dot(ax,t(pred.sample),tr.flow[pred.sample],GREEN,"v","提前提示")
        dot(ax,t(d.sample),tr.flow[d.sample],WK,"x","负流量谷")
        for a in axes[:,j]:
            a.axvline(t(d.sample),color=WK,alpha=.50,lw=.85,ls=":")
            a.axvline(t(i_dn),color=IEM,alpha=.70,lw=.85,ls="--")
            a.set_xlim(0,t(right-1))
            decoration(a)
        ax.set_xlabel("距本列 R 标注的时间（ms）")
        notes.append(dict(r_sample=absolute,iem_sample=w.first+i_dn,wk_sample=w.first+d.sample,
                          prediction=w.first+pred.emitted_sample,wk_confirm=w.first+d.emitted_sample,
                          iem_value=residual[i_dn],iem_prominence=properties["prominences"][0],
                          residual_at_wk=residual[d.sample],flow_at_wk=tr.flow[d.sample],
                          flow_at_iem=tr.flow[i_dn],search_start=w.first+begin,
                          search_end_exclusive=w.first+end,threshold_at_prediction=threshold[-1],
                          residual_trough_near_wk=w.first+near_sample,
                          near_value=residual[near_sample],near_window_prominence=near_prom))
    for a,label in zip(axes[:,0],["输入压力（mmHg）","压力及趋势（归一化）","IEM 残差（无量纲）","估算流量（mL/s）"]):
        a.set_ylabel(label)
    for a in axes[:,1]:
        a.legend(loc="upper right",fontsize=8)
    fig.savefig(out/"iem_wk.png",dpi=150)
    plt.close(fig)
    return notes


def wk_variants(w,traces,out):
    t=np.arange(len(w.p))/w.fs
    fig,axes=plt.subplots(4,1,figsize=(11.6,7.6),sharex=True,layout="constrained")
    fig.suptitle("分搏、血管参数和阻力更新分别怎样影响 WK 负谷",fontsize=16,fontweight="bold")
    fixed=traces[GATE+"/fixed/linear"]
    plain=traces["pressure/fixed/linear"]
    np.testing.assert_array_equal(fixed.flow,plain.flow)
    axes[0].plot(t,w.p,color=INK,label="共同输入压力")
    for kind,color,mark,label in [("upstroke",GREEN,"^","接受的压力起点"),("suppressed_upstroke",WK,"x","间隔不足的压力起点")]:
        idx=[e.sample for e in fixed.events if e.kind==kind]
        dot(axes[0],t[idx],w.p[idx],color,mark,label)
    axes[1].plot(t,plain.flow,color=INK,label="固定阻力，两个版本流量逐样本相同")
    for tr,color,mark,label in [(plain,IEM,"o","无间隔 DN"),(fixed,WK,"x","333 ms 间隔 DN")]:
        idx=[e.sample for e in tr.events if e.kind=="dn"]
        dot(axes[1],t[idx],tr.flow[idx],color,mark,label)
    for wall,color,label in [("linear",INK,"线性"),("C(P)",IEM,"压力相关 C"),("C(P)+Z(P)",WK,"压力相关 C 与 Z")]:
        tr=traces[GATE+"/feedback/"+wall]
        axes[2].plot(t,tr.flow,color=color,label=label,lw=1.4)
        idx=[e.sample for e in tr.events if e.kind=="dn"]
        axes[2].scatter(t[idx],tr.flow[idx],color=color,s=24,zorder=4)
    for rp,color,label,ls in [("feedback",INK,"舒张末流量反馈","-"),("end_match",WK,"上一搏末压力匹配","--"),("fixed",IEM,"固定阻力",":")]:
        tr=traces[GATE+"/"+rp+"/linear"]
        axes[3].step(t,tr.resistance,color=color,label=label,where="post",ls=ls)
    for a,label in zip(axes,["输入压力（mmHg）","估算流量（mL/s）","估算流量（mL/s）","外周阻力\n（mmHg·s/mL）"]):
        decoration(a)
        a.set_ylabel(label)
        a.legend(fontsize=8,loc="upper left",bbox_to_anchor=(1.003,1))
    for a in axes[1:3]:
        a.axhline(0,color=MUTED,lw=.8,ls="--")
    axes[-1].set(xlabel="距 22 分 18 秒窗起点的时间（秒）",xlim=(0,t[-1]))
    fig.savefig(out/"wk_variants.png",dpi=150)
    plt.close(fig)


def rc_curves(p,fs,feet,confirm):
    # The frozen reduced model returns only landmarks. Observe its own arrays
    # at function return so the plot uses the exact solver and no duplicate fit.
    curves={}
    def capture(frame,event,arg):
        if event=="return" and frame.f_code is offline_three_beats.__code__:
            curves.update({name:frame.f_locals[name] for name in ("y","null","model")})
    prior=sys.getprofile()
    try:
        sys.setprofile(capture)
        row=offline_three_beats(p,fs,feet,confirmation=confirm)
    finally:
        sys.setprofile(prior)
    return row,curves


def offline(w,out):
    stored=read_rows(ROOT/"validation/pw_three_beat_controls","paired.csv",w.first)
    reduced=read_rows(ROOT/"validation/wk_dn_confirmed","offline.csv",w.first)
    fig,axes=plt.subplots(3,2,figsize=(12,7),sharex="col",sharey="row",layout="constrained")
    fig.suptitle("用三搏重建压力：模型谷与实测谷分别定位",fontweight="bold",fontsize=16)
    for j,absolute in enumerate(EXAMPLES):
        next_r=w.cycles[np.searchsorted(w.cycles,absolute)+1]
        (old,)=stored[stored.foot.between(absolute,next_r-1)].itertuples()
        feet=np.array([old.first_foot,old.foot,old.end,old.last_foot])-w.first
        confirmation=old.available-w.first
        row,curves=rc_curves(w.p,w.fs,feet,confirmation)
        checked=reduced[reduced.foot==old.foot].iloc[0]
        for k in ("raw_supported_dn","constrained_dn","window_start","window_end","available"):
            assert row[k]+w.first==checked[k]
        closed,y,estimated=closed_loop_three_beats(w.p,w.fs,feet,confirmation)
        assert closed["reason"]==old.reason and np.isclose(closed["stage1_rmse"],old.stage1_rmse)
        np.testing.assert_array_equal(curves["y"],y)
        t=lambda k:(np.asarray(k)+w.first-absolute)*1000/w.fs
        times=t(feet[0]+np.arange(len(y)))
        measured=row["raw_supported_dn"]; model=row["constrained_dn"]
        axes[0,j].set_title(f"R 样本 {absolute}　｜　两谷相距 {abs(t(measured)-t(model)):.1f} ms")
        for a in axes[:2,j]:
            a.axvspan(t(row["window_start"]),t(row["window_end"]),color="#ddeee7",label="模型限定搜索窗")
        axes[0,j].plot(times,y,color=INK,label="平滑实测压力")
        dot(axes[0,j],t(measured),y[measured-feet[0]],IEM,"o","窗内实测谷")
        axes[1,j].plot(times,curves["null"],color=MUTED,ls="--",label="只用射血脉冲")
        axes[1,j].plot(times,curves["model"],color=GREEN,label="叠加第二脉冲")
        dot(axes[1,j],t(model),curves["model"][model-feet[0]],GREEN,"v","窗内模型谷")
        axes[2,j].plot(times,y,color=INK,label="平滑实测压力")
        axes[2,j].plot(times,estimated,color=WK,label="三腔闭环第一阶段")
        for a in axes[:,j]:
            decoration(a)
            a.set_xlim(0,(next_r-absolute-1)*1000/w.fs)
        axes[-1,j].set_xlabel("距同一 R 标注的时间（ms）")
    for a,label in zip(axes[:,0],["实测（mmHg）","简化 RC（mmHg）","三腔与实测（mmHg）"]):
        a.set_ylabel(label)
    for a in axes[:,1]:
        a.legend(fontsize=8,loc="upper right")
    fig.savefig(out/"pressure_reconstruction.png",dpi=150)
    plt.close(fig)


def pump_example(out):
    record="iabp_frame_20260904_111614"
    with ZipFile(ROOT/"对照基线"/"WK3_20261201.zip") as archive:
        with archive.open("WK3/validation/assisted_lp20/"+record+".npz") as file, np.load(file) as data:
            fs=float(data["fs_hz"])
            p=pressure_input(data["recorded_mmhg"],fs,20)
            np.testing.assert_array_equal(p,data["filtered_mmhg"])
    reference=pd.read_csv(ROOT/"validation/wk_dn_confirmed/events.csv")
    reference=reference[reference.record.eq(record)&reference.lowpass_hz.eq(20)]
    fig,axes=plt.subplots(3,1,figsize=(11,5.6),sharex=True,layout="constrained")
    fig.suptitle("启泵记录的双峰压力与反算流量（仅 W84）",fontsize=16,fontweight="bold")
    n=round(4*fs)
    t=np.arange(n)/fs
    axes[0].plot(t,p[:n],color=INK,label="20 Hz 压力")
    for i,(gate,delay,color,title) in enumerate([("pressure",0,IEM,"原分搏"),
                                                (GATE,1/3,WK,"333 ms 分搏")],start=1):
        tr=ResearchDetector(Config(fs),min_cycle_s=delay).process(p)
        target=reference[reference.method.eq(gate+"/feedback/linear")]
        for kind in ("dn","prediction","upstroke","suppressed_upstroke"):
            assert [e.sample for e in tr.events if e.kind==kind]==target[target.kind.eq(kind)]["sample"].tolist()
        ax=axes[i]
        ax.plot(t,tr.flow[:n],color=color,label=title+"，流量反馈")
        ax.axhline(0,color=MUTED,lw=.8)
        for kind,c,mark,label in [("dn",color,"o","流量负谷"),("prediction",GREEN,"v","20% 提示")]:
            ix=[e.sample for e in tr.events if e.kind==kind and e.sample<n]
            dot(ax,t[ix],tr.flow[ix],c,mark,label)
        if gate==GATE:
            for kind,c,mark,label in [("upstroke",GREEN,"^","接受的压力起点"),
                                      ("suppressed_upstroke",WK,"x","间隔不足的起点")]:
                ix=[e.sample for e in tr.events if e.kind==kind and e.sample<n]
                dot(axes[0],t[ix],p[ix],c,mark,label)
    lo=min(ax.get_ylim()[0] for ax in axes[1:])
    hi=max(ax.get_ylim()[1] for ax in axes[1:])
    for ax in axes[1:]:
        ax.set_ylim(lo,hi)
    for ax,label in zip(axes,["压力（mmHg）","估算流量（mL/s）","估算流量（mL/s）"]):
        decoration(ax)
        ax.set_ylabel(label)
        ax.legend(fontsize=8,loc="upper left",bbox_to_anchor=(1.003,1))
    axes[-1].set(xlabel="距记录起点的时间（秒）",xlim=(0,t[-1]))
    fig.savefig(out/"pump_w84.png",dpi=150)
    plt.close(fig)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mgh",required=True,type=Path)
    cli.add_argument("--pythonweb",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    sys.path.insert(0,str(args.pythonweb.resolve()))
    from my_django_server import abp_model
    assert Path(abp_model.__file__).resolve()==(args.pythonweb/"my_django_server/abp_model.py").resolve()
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":10,
                         "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False})
    args.out.mkdir(parents=True,exist_ok=True)
    with ZipFile(ROOT/"对照基线"/"WK3_20261201.zip") as archive:
        stream=mgh_windows(args.mgh,archive)
        try:
            w=next(w for w in stream if w.record=="mgh043" and w.first==w.begin and w.cutoff==20)
        finally:
            stream.close()
    assert w.first==481680 and w.fs==360
    events=read_rows(ROOT/"validation/wk_dn_confirmed","events.csv",w.first)
    traces=traces_for(w,events)
    notes=iem_and_wk(w,abp_model,traces,args.out)
    wk_variants(w,traces,args.out)
    offline(w,args.out)
    pump_example(args.out)
    df=pd.DataFrame(notes)
    df.to_csv(args.out/"landmarks.csv",index=False)
    print(df.to_string(index=False))


if __name__=="__main__":
    main()
