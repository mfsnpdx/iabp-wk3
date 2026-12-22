"""Offline, pressure-only and PPG-only SQI comparison on fixed WFDB windows."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.signal import lfilter, resample_poly
from scipy.stats import skew
import wfdb

from compare_pythonweb import pressure_input


FS = 125
STARTS = (30, 120)
METHODS = ("nb", "jsqi", "fanelli", "ppg_corr", "ppg_skew")
ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = Path("E:/心电数据库原始版本/01_公开标准心电数据库")


def wabp125(pressure):
    """Port of wabp(pressure,0,1) from the PhysioNet 2015 example. Zero-based indices."""
    if len(pressure) < 1000:
        return np.array([], dtype=int)
    low = lfilter([1, 0, 0, 0, 0, -2, 0, 0, 0, 0, 1], [1, -2, 1], pressure)/24 + 30
    positive = np.maximum(np.diff(low[3:], prepend=0, append=0), 0)
    ssf = np.r_[0., 0., np.convolve(positive, np.ones(16))]
    avg = ssf[:1000].mean()
    threshold = 3 * avg
    lockout = timer = 0
    onsets = []
    for t in range(49, len(ssf)-17):
        lockout -= 1
        timer += 1
        if lockout < 1 and ssf[t] > avg + 5:
            timer = 0
            hi = max(ssf[t:t+17])
            if hi > min(ssf[t-16:t+1]) + 10:
                found = np.flatnonzero(np.diff(ssf[t-17:t+1]) < .01*hi)
                if len(found):
                    onsets.append(t + found[-1] - 18)
                threshold += .1*(hi-threshold)
                avg = threshold / 3
                lockout = 32
        if timer > 312:
            threshold -= 1
            avg = threshold / 3
    return np.array(onsets, dtype=int)


def sun_flags(p, on):
    """First eight abpfeature columns as used by jSQI; retain the 101 rule."""
    if len(on) < 30:
        return np.full(len(on[:-1]), np.nan)
    left, right = on[:-1], on[1:]
    offsets = np.arange(40)
    sbp = p[np.minimum(left[:, None]+offsets, len(p)-1)].max(axis=1)
    dbp = p[np.maximum(left[:, None]-offsets, 0)].min(axis=1)
    rr = right-left
    level = np.array([p[a:b+1].mean() for a, b in zip(left, right)])
    dp = np.diff(p)
    neg = [dp[a:b+1][dp[a:b+1]<0] for a, b in zip(left, right)]
    noise = np.array([v.mean() if len(v) else 0. for v in neg])
    hr = 60*FS/rr
    bad = ((dbp < 20) | (sbp > 300) | (level < 30) | (level > 200) | (hr < 20)
           | (hr > 200) | (sbp-dbp < 20) | (noise < -3) | (abs(np.diff(p[on])) > 20))
    bad[1:] |= (abs(np.diff(sbp)) > 20) | (abs(np.diff(rr)) > 62.5)
    bad[:-1] |= abs(np.diff(dbp)) > 20
    # The MATLAB matrix includes an extra all-zero row for the trailing onset.
    padded = np.r_[bad, False]
    bad[np.flatnonzero(np.diff(padded.astype(int), n=2)==2)+1] = True
    return bad.astype(float)


def fanelli_deviation(p, on):
    """Relative deviation of mean absolute first differences from the preceding 20 beats."""
    q = np.array([np.mean(abs(np.diff(p[a:b+1]))) for a, b in zip(on[:-1], on[1:])])
    result = np.full(len(q), np.nan)
    for i in range(20, len(q)):
        previous = q[i-20:i].mean()
        if previous > 0:
            result[i] = abs(q[i]-previous)/previous
    return result


def finite_runs(x):
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(x), False]))
    return zip(edges[::2], edges[1::2])


def score_window(abp, ppg, begin, nb, cutoff=16, errors=None):
    # Read 30 s of history, the 30-s target and 2 s to close the last beat.
    rows = []
    def add(name, start, end, scores, rate, origin, issues=None):
        for i, (a, b, s) in enumerate(zip(start, end, scores, strict=True)):
            a, b = origin + a/rate, origin + b/rate
            if begin <= a < b <= begin+30:
                rows.append((name, a, b, s, issues[i] if issues else ""))

    for first, stop in finite_runs(abp):
        raw = abp[first:stop]
        if len(raw) < FS:
            continue
        p = pressure_input(raw, FS, cutoff)
        origin = begin-30 + first/FS
        on = wabp125(p)
        if len(on) > 1:
            if on[0] < 0 or on[-1] >= len(p) or np.any(np.diff(on) <= 0):
                raise ValueError("Unexpected WABP onset order")
            add("jsqi", on[:-1], on[1:], sun_flags(p,on), FS, origin)
            add("fanelli", on[:-1], on[1:], fanelli_deviation(p,on), FS, origin)
        # PythonWeb's wavelet stage decimates by ten. Its reference rate is 1000 Hz.
        up = resample_poly(p, 8, 1, padtype="line")
        with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
            warnings.filterwarnings("ignore", message="Level value of .* is too high")
            rejected, dia = nb.check_pulse(up, 1000)
            if not rejected:
                scores, issues = [], []
                for a,b in zip(dia[:-1],dia[1:]):
                    try:
                        scores.append(nb.sqi_period(up[a:b],1000)[0])
                        issues.append("")
                    except ValueError as exc:
                        if "argmin of an empty sequence" not in str(exc):
                            raise
                        scores.append(np.nan)
                        issues.append(str(exc))
                        if errors is not None:
                            errors.append(dict(start_s=origin+a/1000,end_s=origin+b/1000,reason=str(exc)))
                add("nb", dia[:-1], dia[1:], scores, 1000, origin, issues)
    if ppg is None:
        return rows
    for first, stop in finite_runs(ppg):
        raw = ppg[first:stop]
        if len(raw) < 3*FS or np.ptp(raw) == 0:
            continue
        origin = begin-30 + first/FS
        if len(raw) >= 8*FS:
            clean = nk.ppg_clean(raw, sampling_rate=FS, method="elgendi")
            _, info = nk.ppg_peaks(clean, sampling_rate=FS, method="elgendi")
            peaks = info["PPG_Peaks"]
            if len(peaks) >= 5:
                quality = nk.ppg_quality(clean, peaks=peaks, sampling_rate=FS, method="templatematch")
                # Exclude edge beats for which the public function extends the nearest score.
                add("ppg_corr", peaks[1:-2], peaks[2:-1], quality[peaks[1:-2]], FS, origin)
    # Exact sample skewness on fixed, nonoverlapping 3 s blocks. Flat / missing blocks stay unscored.
    for a in range(30*FS, 60*FS, 3*FS):
        y = ppg[a:a+3*FS]
        s = skew(y) if np.all(np.isfinite(y)) and np.ptp(y) > 0 else np.nan
        add("ppg_skew", [a], [a+3*FS], [s], FS, begin-30)
    return rows


def summary_row(rows, x, method):
    group = rows[rows.method==method]
    scored = group.dropna(subset=["score"])
    s = scored.score
    return dict(method=method, count=len(s), median=s.median(), q10=s.quantile(.1), q90=s.quantile(.9),
                covered_s=(scored.end_s-scored.start_s).sum(),
                flagged=int((s > .3).sum()) if method=="fanelli" else int(s.sum()) if method=="jsqi" else None,
                finite_s=np.isfinite(x).sum()/FS)


def plot_window(rec, start, abp, ppg, rows, target):
    fig, ax = plt.subplots(6, 1, figsize=(11,8), sharex=True,
                           height_ratios=[1.8,1,1,1.5,1,1], layout="constrained")
    time = np.arange(30*FS)/FS + start
    for axis, wave, name in [(ax[0], abp, "ABP (mmHg)"), (ax[3], ppg, "PPG (NU)")]:
        axis.plot(time, wave, color="#254557", lw=.95)
        axis.set_ylabel(name)
    for axis, name, label, color in [(ax[1],"nb","NB-SQI (0-5)","#285a9d"),
                                      (ax[2],"fanelli","Fanelli dev.","#aa4927"),
                                      (ax[4],"ppg_corr","Template r","#177b71"),
                                      (ax[5],"ppg_skew","Skewness","#69499a")]:
        frame = rows[rows.method==name].dropna(subset=["score"])
        axis.hlines(frame.score,frame.start_s,frame.end_s,color=color,lw=2.2)
        axis.set_ylabel(label)
    for row in rows[rows.method.eq("jsqi") & rows.score.eq(1)].itertuples():
        ax[0].axvspan(row.start_s, row.end_s, color="#e99a69", alpha=.32, lw=0)
    ax[0].set_title(f"{rec}   |   Recorded waveforms and SQI   |   orange shading = jSQI flagged")
    ax[1].set_ylim(-.2,5.2)
    ax[2].axhline(.3, color="#72564b", ls="--", lw=.85)
    ax[4].set_ylim(-1.05,1.05)
    for axis in ax:
        axis.grid(axis="y", alpha=.18)
    ax[-1].set(xlabel="Seconds from record start", xlim=(start,start+30))
    fig.savefig(target, dpi=130)
    plt.close(fig)


def plot_pressure_comparison(panels, target):
    fig, axes = plt.subplots(3,2,figsize=(12,5.3), layout="constrained", sharex="col",
                             sharey="row",height_ratios=[2.5,1.0,.85])
    for col,(start,wave,rows) in enumerate(panels):
        pressure, nb, flags = axes[:,col]
        t = start+np.arange(len(wave))/FS
        pressure.plot(t,wave,lw=1.0,color="#244c61")
        pressure.set_title(f"{start}–{start+30} s")
        for r in rows[rows.method.eq("nb")].dropna(subset=["score"]).itertuples():
            nb.hlines(r.score,r.start_s,r.end_s,color="#285a9d",lw=2.3)
        for ypos,name in enumerate(["Fanelli","jSQI"]):
            for r in rows[rows.method.eq(name.lower())].dropna(subset=["score"]).itertuples():
                flag = r.score > (.3 if name=="Fanelli" else .5)
                flags.hlines(ypos,r.start_s,r.end_s,color="#b84e20" if flag else "#278676",lw=8)
        flags.set(xlim=(start,start+30),ylim=(-.5,1.5),yticks=[0,1],yticklabels=["Fanelli","jSQI"],
                  xlabel="Record time (s)")
        nb.set_ylim(-.2,5.2)
        for panel in (pressure,nb):
            panel.grid(axis="y",alpha=.18)
    axes[0,0].set_ylabel("ABP (mmHg)")
    axes[1,0].set_ylabel("NB-SQI")
    fig.suptitle("MIMIC-II 3002151_0003  |  Orange: flagged    Green: passed    Blank: unscored")
    fig.savefig(target,dpi=140)
    plt.close(fig)


def write_report(windows, out):
    import html
    main = windows[windows.abp_lowpass_hz==16]
    rows = []
    for (record,start),window in main.groupby(["record","window_s"],sort=False):
        g = window.set_index("method")
        def flags(name):
            return f"{int(g.loc[name,'flagged'])}/{int(g.loc[name,'count'])}"
        cells = [f'<a href="{record}_{start}s.png">{html.escape(record)}</a>',f"{start}–{start+30}",
                 f"{g.loc['nb','median']:.2f}",flags("jsqi"),flags("fanelli"),
                 f"{g.loc['fanelli','covered_s']:.1f}",f"{g.loc['ppg_corr','median']:.3f}",
                 f"{g.loc['ppg_skew','median']:.3f}"]
        rows.append("<tr>"+"".join(f"<td>{c}</td>" for c in cells)+"</tr>")
    report = """<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><title>动脉压和 PPG 质量实测</title>
<style>body{font:16px/1.6 'Microsoft YaHei',sans-serif;max-width:1100px;margin:36px auto;padding:0 20px;color:#24333b}img{max-width:100%}table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:5px 10px;border-bottom:1px solid #dce2e5;text-align:right}td:first-child,th:first-child{text-align:left}a{color:#176062}h2{margin-top:30px}</style>
<h1>动脉压和 PPG 的单通道质量评估</h1>
<p>8 条 MIMIC-II 记录各取两个固定时段，另取 3 例择期肺叶切除术、术前窦性心律、桡动脉置管的 VitalDB 记录，统一取手术开始后第 5 分钟。每窗 30 秒，仅用各自通道。记录无逐搏质量金标准，泵状态未经独立核实。</p>
<img src="pressure_comparison.png" alt="相同记录前后两段原始压力和逐搏结果">
<p>橙色表示算法报异常，绿色表示通过，空白表示无可报告评分。分母仅统计落在窗口内的完整可评分周期。连续的划线表示算法分出的区间，在平线等伪影片段也可能出现无生理意义的区间。</p>
<h2>逐窗结果</h2><p>点击记录号可查看原始双通道和评分。NB 为 PythonWeb NB-SQI 实现。NB、模板相关和偏度列取窗口内中位数，jSQI 和 Fanelli 列为异常数除以已评分数。Fanelli 覆盖为已评分区间的秒数。所有方法的覆盖时长和分位数见 <a href="windows.csv">窗口汇总</a>，起止时间和每个评分见 <a href="scores.csv">逐项明细</a>。</p>
<table><thead><tr><th>记录</th><th>时段（秒）</th><th>NB（0–5）</th><th>jSQI</th><th>Fanelli</th><th>Fanelli 覆盖</th><th>PPG 模板相关</th><th>PPG 偏度</th></tr></thead><tbody>
""" + "\n".join(rows) + """</tbody></table>
<h2>复现实验条件</h2>
<p>MIMIC-II 取本地 28 例子集中按记录号排序最前的 8 条符合条件的记录，要求 125 Hz、ABP 以 mmHg 标定、同时含 PLETH，且至少 152 秒。VitalDB 取本地子集中符合上述手术条件的前三个不同受试者，500 Hz 原始通道经过抗混叠降至 125 Hz。每窗读取 30 秒前文和 2 秒后文，遇缺测按通道断开。方法仅用于离线比较。</p>
<p>ABP 主结果采用共同的二阶因果 16 Hz 低通，另保留无该低通的同窗对照。NB 使用 PythonWeb 分搏与逐搏评分函数，重采样至 1000 Hz 以匹配内部小波抽取。发生单搏空切片异常时只保留缺测，另记入 <a href="nb_errors.csv">异常记录</a>。jSQI 沿用 PhysioNet 2015 例程的 WABP 分搏和原版判定规则。Fanelli 采用逐搏平均绝对一阶差分相对前 20 搏均值的绝对偏离，沿用论文 0.3 阈值。为比较两个评分，两者共用 WABP 起点，未复现 Fanelli 的前瞻起点校正和重建。30 秒内只有已评分的完整区间计入覆盖。</p>
<p>PPG 模板相关直接调用 NeuroKit2 0.2.13 的 Elgendi 预处理、分搏与 templatematch，取逐搏相关系数，排除边缘搏。模板来自所读片段，适用于离线分析。偏度直接用采集极性 PPG 按 3 秒无重叠窗计算，保留符号。两类 PPG 输出均未设置优劣阈值。所有评分未针对样本拟合。</p>
<p><a href="https://github.com/ignan1/NB-SQI">NB-SQI 作者仓库</a> · <a href="https://physionet.org/content/challenge-2015/1.0.0/">PhysioNet 例程</a> · <a href="https://pubmed.ncbi.nlm.nih.gov/25570431/">Fanelli 原文</a> · <a href="https://github.com/neuropsychology/NeuroKit/blob/master/neurokit2/ppg/ppg_quality.py">NeuroKit2</a> · <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC5597264/">PPG 偏度原文</a></p></html>"""
    (out/"index.html").write_text(report,encoding="utf-8")


def mimic_inputs(root):
    data = root/"MIMIC_II_Waveform_Database/MIMIC_II_28_Subset"
    records = []
    for h in sorted(data.glob("*.hea")):
        header = wfdb.rdheader(str(h.with_suffix("")))
        if header.fs == FS and {"ABP","PLETH"}.issubset(header.sig_name) and header.sig_len >= 152*FS:
            if header.units[header.sig_name.index("ABP")] != "mmHg":
                continue
            records.append(h)
    if len(records) < 8:
        raise ValueError("Expected at least eight matching MIMIC headers")
    for h in records[:8]:
        rec = h.stem
        for start in STARTS:
            r = wfdb.rdrecord(str(h.with_suffix("")), sampfrom=(start-30)*FS, sampto=(start+32)*FS,
                              channel_names=["ABP","PLETH"])
            yield rec, start, r.p_signal, h, FS


def vital_inputs(root):
    reader_dir = ROOT/".repro-env/inspection/sqi-vital-reader"
    if reader_dir.is_dir():
        sys.path.insert(0,str(reader_dir))
    import vitaldb
    base = root/"VitalDB_ECG_ABP_Subset_v1.0.0"
    meta = pd.read_csv(base/"clinical_data.csv")
    eligible = meta[(meta.opname=="Lung lobectomy") & (meta.emop==0) & (meta.preop_ecg=="Normal Sinus Rhythm")
                    & meta.aline1.isin(["Left radial","Right radial"]) & (pd.to_numeric(meta.age,errors="coerce")>=18)]
    local = {int(p.stem) for p in (base/"vital_files").glob("*.vital")}
    selected = eligible[eligible.caseid.isin(local)].sort_values("caseid").drop_duplicates("subjectid").head(3)
    if len(selected) != 3:
        raise ValueError("Expected three distinct lung lobectomy controls")
    tracks = ["SNUADC/ART","SNUADC/PLETH"]
    for case in selected.itertuples():
        path = base/"vital_files"/f"{case.caseid}.vital"
        v = vitaldb.VitalFile(str(path),track_names=tracks)
        if any(v.trks[t].srate != 500 for t in tracks) or v.trks[tracks[0]].unit!="mmHg":
            raise ValueError(f"Unexpected VitalDB channels: {path}")
        start = int(case.opstart)+300
        native = v.to_numpy(tracks,1/500)[(start-30)*500:(start+32)*500]
        if len(native)!=62*500:
            raise ValueError("Incomplete VitalDB read")
        both = np.full((62*FS,2),np.nan)
        for channel in (0,1):
            for a,b in finite_runs(native[:,channel]):
                a = ((a+3)//4)*4
                if b-a >= 4:
                    dec = resample_poly(native[a:b,channel],1,4,padtype="line")
                    both[a//4:a//4+len(dec),channel]=dec
        yield f"vital{case.caseid}", start, both, path, 500


def main():
    from itertools import chain
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--pythonweb", type=Path, default=Path("E:/iabp/PythonWeb/unified_sqi.py"))
    parser.add_argument("--out", type=Path, default=ROOT/"validation/waveform_sqi")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("pythonweb_nb", args.pythonweb)
    nb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nb)
    args.out.mkdir(parents=True, exist_ok=True)
    windows, details, info, panels, errors = [], [], [], [], []
    target = slice(30*FS,60*FS)
    for rec, start, wave, path, native_fs in chain(mimic_inputs(args.data),vital_inputs(args.data)):
        abp,ppg = wave.T
        info.append(dict(record=rec,start_s=start,abp_min=np.nanmin(abp[target]),abp_max=np.nanmax(abp[target]),
                         abp_lt20_s=np.sum(abp[target]<20)/FS,ppg_zero_s=np.sum(ppg[target]==0)/FS,
                         source=str(path), native_fs=native_fs))
        for cutoff in (16,0):
            period_errors = []
            data_rows = score_window(abp, ppg if cutoff else None,start,nb,cutoff,period_errors)
            frame = pd.DataFrame(data_rows,columns=["method","start_s","end_s","score","issue"])
            meta = dict(record=rec,window_s=start,abp_lowpass_hz=cutoff)
            errors.extend(dict(**meta,**e) for e in period_errors)
            details.append(frame.assign(**meta))
            for method in METHODS if cutoff else METHODS[:3]:
                source = ppg if method.startswith("ppg") else abp
                windows.append(dict(**meta,**summary_row(frame,source[target],method)))
            if cutoff:
                plot_window(rec,start,abp[target],ppg[target],frame,args.out/f"{rec}_{start}s.png")
                if rec=="3002151_0003":
                    panels.append((start,abp[target],frame))
    plot_pressure_comparison(panels,args.out/"pressure_comparison.png")
    pd.concat(details,ignore_index=True).to_csv(args.out/"scores.csv",index=False)
    windows = pd.DataFrame(windows)
    windows.to_csv(args.out/"windows.csv",index=False)
    write_report(windows,args.out)
    pd.DataFrame(errors,columns=["record","window_s","abp_lowpass_hz","start_s","end_s","reason"]).to_csv(
        args.out/"nb_errors.csv",index=False)
    pd.DataFrame(info).to_csv(args.out/"segments.csv",index=False)
    print(f"{len(info)} segments; PythonWeb SHA256 {hashlib.sha256(args.pythonweb.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
