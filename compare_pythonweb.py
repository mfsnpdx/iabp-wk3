"""Compare PythonWeb /abp_detect and WK3 on identical native-rate MGH pressure samples."""

import argparse
import base64
import hashlib
import html
import io
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, sosfilt, sosfilt_zi

from detect_dn import wfdb_input
from replay_mgh import BEAT_SYMBOLS, save_rows
from wave_dn import Config, Detector


def pressure_input(samples, fs, cutoff_hz):
    """Second-order causal low-pass, initialized at the first measured pressure."""
    samples = np.asarray(samples, dtype=float)
    if cutoff_hz == 0:
        return samples
    sos = butter(2, cutoff_hz, btype="lowpass", fs=fs, output="sos")
    filtered, _ = sosfilt(sos, samples, zi=sosfilt_zi(sos) * samples[0])
    return filtered


def pairs_within_rr(a, b, fs, tolerance_ms=50):
    """Maximum number of ordered one-to-one pairs; minimize total distance on ties."""
    @lru_cache(None)
    def best(i, j):
        if i == len(a) or j == len(b):
            return ()
        options = [best(i + 1, j), best(i, j + 1)]
        if abs(a[i] - b[j]) * 1000 <= tolerance_ms * fs:
            options.append(((a[i], b[j]),) + best(i + 1, j + 1))
        return min(options, key=lambda p: (-len(p), sum(abs(x-y) for x, y in p), p))
    return best(0, 0)


def compare_window(abp_detect, p, fs, first, begin, beats, meta):
    # Both functions see exactly p, without annotation, padding or resampling.
    with warnings.catch_warnings(record=True) as diagnostics:
        warnings.simplefilter("once")
        error = ""
        try:
            result = abp_detect(p.tolist(), fs)
        except ValueError as exc:
            error = f"{type(exc).__name__}: {exc}"
            result = None
    messages = sorted({str(item.message) for item in diagnostics})
    if result is not None and result["flag_bump"]:
        raise ValueError("unexpected assisted branch")
    model = Detector(Config(fs))
    trace = model.process(p)
    selection = begin - first
    iem = [first + i for i in result["dn_indices"] if i >= selection] if result else []
    dn = {first + e.sample: e for e in trace.events if e.kind == "dn" and e.sample >= selection}
    pred = {e.beat: first + e.emitted_sample for e in trace.events if e.kind == "prediction"}
    wk = sorted(dn)
    events = [dict(**meta, method="IEM", sample=i, available_sample=first+len(p)-1) for i in iem]
    events.extend(dict(**meta, method="WK", sample=i, available_sample=first+e.emitted_sample,
                       same_beat_prediction=pred.get(e.beat)) for i, e in dn.items())
    rows = []
    for left, right in zip(beats[:-1], beats[1:]):
        a = [i for i in iem if left <= i < right]
        b = [i for i in wk if left <= i < right]
        paired = pairs_within_rr(a, b, fs)
        row = dict(**meta, left=int(left), right=int(right), iem=len(a) if result else None, wk=len(b),
                   iem_samples=" ".join(map(str, a)), wk_samples=" ".join(map(str, b)),
                   pairs_50ms=len(paired) if result else None, pair_samples=" ".join(f"{x}/{y}" for x, y in paired))
        if len(a) == len(b) == 1:
            row["wk_minus_iem_ms"] = (b[0] - a[0]) * 1000 / fs
            prediction = pred.get(dn[b[0]].beat)
            if prediction is not None:
                row["iem_minus_wk_prediction_ms"] = (a[0] - prediction) * 1000 / fs
        rows.append(row)
    stat = dict(**meta, fs_hz=fs, input_start=first, score_start=begin,
                input_samples=len(p), score_samples=len(p)-selection, iem_dn=len(iem) if result else None,
                wk_dn=len(wk), iem_sys_scored=sum(i >= selection for i in result["sys_indices"]) if result else None,
                iem_sqi_mean_input=result["sqi_mean"] if result else None, pythonweb_error=error,
                pythonweb_warnings=" | ".join(messages), rr=len(rows),
                pairs_50ms=sum(row["pairs_50ms"] for row in rows) if result else None)
    return stat, rows, events, iem, wk


def waveform_image(p, fs, begin, beats, iem, wk, title, recorded=None):
    t = np.arange(len(p)) / fs
    fig, ax = plt.subplots(figsize=(10, 2.6), layout="constrained")
    if recorded is not None:
        ax.plot(t, recorded, color="#8f979e", lw=1.2, label="Recorded")
    ax.plot(t, p, color="#12665a", lw=1.25, label="Detector input")
    for i in beats:
        ax.axvline((i-begin)/fs, color="#747f84", ls=":", lw=.8)
    a = np.array(iem, dtype=int)-begin
    b = np.array(wk, dtype=int)-begin
    ax.scatter(t[a], p[a], s=65, facecolors="none", edgecolors="#176ba1", linewidths=1.7,
               label="IEM DN", zorder=4)
    ax.scatter(t[b], p[b], s=25, marker="^", color="#c05a19", label="Windkessel DN", zorder=5)
    ax.set(title=title, xlabel="Time in window (s)", ylabel="Pressure (mmHg)", xlim=(0, t[-1]))
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.03), fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    return buf.getvalue()


def summarize(stats, rows):
    summary = []
    for history, subset in pd.DataFrame(rows).groupby("history_s"):
        w = pd.DataFrame([s for s in stats if s["history_s"] == history])
        n_rr_scheduled = len(subset)
        subset = subset.dropna(subset=["iem"])
        common = w[w.pythonweb_error == ""]
        a, b = subset.iem, subset.wk
        differences = subset.wk_minus_iem_ms.dropna()
        lead = subset.iem_minus_wk_prediction_ms.dropna()
        summary.append(dict(history_s=int(history), windows=len(w), windows_ok=len(common), rr_scheduled=n_rr_scheduled, rr=len(a),
                            iem_all=int(common.iem_dn.sum()), wk_all=int(common.wk_dn.sum()), wk_all_scheduled=int(w.wk_dn.sum()),
                            both=int(((a > 0) & (b > 0)).sum()),
                            iem_only=int(((a > 0) & (b == 0)).sum()),
                            wk_only=int(((a == 0) & (b > 0)).sum()),
                            neither=int(((a == 0) & (b == 0)).sum()),
                            iem_zero=int((a == 0).sum()), iem_one=int((a == 1).sum()), iem_multi=int((a > 1).sum()),
                            wk_zero=int((b == 0).sum()), wk_one=int((b == 1).sum()), wk_multi=int((b > 1).sum()),
                            unique_pairs=len(differences), wk_minus_iem_median_ms=differences.median(),
                            wk_minus_iem_q25_ms=differences.quantile(.25), wk_minus_iem_q75_ms=differences.quantile(.75),
                            unique_abs_median_ms=differences.abs().median(),
                            unique_abs_le_20ms=int((differences.abs() <= 20).sum()),
                            unique_abs_le_50ms=int((differences.abs() <= 50).sum()),
                            iem_points_in_rr=int(a.sum()), wk_points_in_rr=int(b.sum()),
                            paired_points_50ms=int(subset.pairs_50ms.sum()),
                            unique_with_prediction=len(lead), prediction_before_iem=int((lead > 0).sum()),
                            iem_minus_wk_prediction_median_ms=lead.median()))
    return summary


def write_report(out, summary, figures, source, cutoff):
    s, warm = summary
    cards = []
    for title, n_iem, n_wk, sqi, png in figures:
        img = base64.b64encode(png).decode("ascii")
        display_iem = f"IEM {n_iem} 点　SQI {sqi:.3f}" if sqi is not None else "IEM 调用失败"
        label = html.escape(f"{title}　{display_iem} / WK {n_wk} 点")
        cards.append(f'<details><summary>{label}</summary><img alt="{label}" src="data:image/png;base64,{img}"></details>')
    body = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>同一压力波形上的 DN 候选</title>
<style>body{{max-width:1040px;margin:35px auto;padding:0 22px;font:16px/1.65 "Microsoft YaHei",sans-serif;color:#183839}}h1,h2{{line-height:1.3}}small{{color:#526567}}summary{{cursor:pointer;padding:7px 0}}details{{border-top:1px solid #d9e3e3}}img{{max-width:100%;height:auto}}td,th{{text-align:left;padding:4px 14px;border-bottom:1px solid #d9e3e3}}table{{border-collapse:collapse}}</style>
<h1>停泵时段的 DN 对照</h1><p>MGH043 病历记载 22 分钟停泵、23 分钟恢复；MGH055 记载 17 分钟停泵。每条仅取该分钟内停泵后第 18 至 54 秒，固定划成六个连续的 6 秒窗。每窗两法均读取同一份 360 Hz 压力。主比较从每窗起点独立运行；另一遍加入两法共享的前 12 秒停泵历史，仍只统计末 6 秒。心搏标注仅用于事后分组。窗口按时间预定，保留所有结果。</p>
<p><a href="summary.csv">汇总</a> · <a href="windows.csv">逐窗</a> · <a href="beats.csv">逐搏</a> · <a href="points.csv">逐点</a></p>
<p>共用输入低通：{cutoff:g} Hz（0 表示原始输入），二阶 Butterworth，单向，初值取本段首样本，点位保留原始时基。MGH043 有停泵、复泵双边界；MGH055 只有分钟级停泵记载，部分波形仍有显著双峰，其结果请单独核对。两条记录均无逐帧泵状态。</p>
<p>主比较两法均成功返回 {s['windows_ok']}/{s['windows']} 窗，覆盖 {s['rr']}/{s['rr_scheduled']} 个完整 R–R。表中各项均以共同成功窗口计数。加入历史后两法均成功返回 {warm['windows_ok']}/{warm['windows']} 窗。PythonWeb 异常记在逐窗表，异常窗逐搏 IEM 留空，WK 结果仍保留。</p>
<table><tr><th>主比较</th><th>PythonWeb IEM</th><th>Windkessel</th></tr><tr><td>全窗 DN 候选总数</td><td>{s['iem_all']}</td><td>{s['wk_all']}</td></tr><tr><td>{s['rr']} 个完整 R–R 区间内，0 / 1 / 多个候选</td><td>{s['iem_zero']} / {s['iem_one']} / {s['iem_multi']}</td><td>{s['wk_zero']} / {s['wk_one']} / {s['wk_multi']}</td></tr></table>
<p>{s['unique_pairs']} 个区间双方恰有一个候选。WK 减 IEM 的中位时间差为 {s['wk_minus_iem_median_ms']:.1f} ms，四分位区间为 {s['wk_minus_iem_q25_ms']:.1f} 至 {s['wk_minus_iem_q75_ms']:.1f} ms。正值表示 WK 较晚。两侧均有候选的区间共 {s['both']} 个，仅 IEM 为 {s['iem_only']} 个，仅 WK 为 {s['wk_only']} 个，双方均无为 {s['neither']} 个。将重复候选也纳入时，在同一 R–R 区间内以 ±50 ms 作一对一匹配，共配成 {s['paired_points_50ms']} 对（IEM {s['iem_points_in_rr']} 点，WK {s['wk_points_in_rr']} 点）。50 ms 仅为描述算法一致性的比较尺度。</p>
<p>加入同一段历史后，IEM / WK 在末 6 秒共给出 {warm['iem_all']} / {warm['wk_all']} 个候选，双方各一候选的 {warm['unique_pairs']} 个区间内中位差为 {warm['wk_minus_iem_median_ms']:.1f} ms。两次统计都按 DN 位置是否落入观察窗计数。R–R 仅用于事后分组，区间外的候选只计入全窗总数。没有独立 DN 标注，无法由两法一致性确定真实检出率。</p>
<h2>两个谷底的含义</h2><p>PythonWeb 对整个输入窗做四阶 10 Hz 双向低通，检查峰数，再按全窗极差归一化。IEM 用 25 点四阶 Savitzky–Golay 平滑与二阶导数构造包络，迭代减去上下包络均值。SYS 需要归一化压力峰与残差峰在 ±50 ms 内对应；多 SYS 时，从峰后全窗平均 SYS 间隔的 15% 开始找谷，只有一个 SYS 时用 100 ms。首个突出度达到 0.015 的谷若为负则输出；首谷不为负时，这个 SYS 直接无 DN。末个 SYS 搜至窗尾。SQI 随候选一起返回。</p>
<p>WK 单向 15 Hz 滤波，由压力、特征阻抗、顺应性和逐搏外周阻力递推入口流量；本次以压力上升支幅度超过 15 mmHg 分搏。流量转负后的首谷需见后续回升才能确认。球囊引起的压力上升也可能通过分搏门限。预测另取本搏流量下降穿越已见峰值 20% 的时刻。</p>
<p>在双方各报一个候选且有 WK 预测的 {s['unique_with_prediction']} 个区间，{s['prediction_before_iem']} 个区间的 WK 提示早于 IEM 回标的位置，中位提前 {s['iem_minus_wk_prediction_median_ms']:.1f} ms。对照的是离线 IEM 候选。IEM 的双向滤波和全窗取峰使用后续样本；图中 IEM 圆圈不代表该时刻已发出提示。逐点表的 available_sample 为该次调用最早拥有所需输入的样本号，不含软件调度或设备延迟。</p>
<h2>如何读图</h2><p>展开窗口查看原始压力。蓝色空心圆为 IEM 的负残差谷，橙色三角为 WK 的模型流量负谷；符号同心时表示时间接近。竖虚线为已有心搏标注。图中显示检测位置，WK 的 20% 提前提示另存于逐点表。IEM 的 SQI 为整个输入窗的返回值，本次照原接口保留全部返回的 DN。PythonWeb 的 SQI 计算出现小波边界和除法警告，逐窗表保留了警告。</p>
{''.join(cards)}<p><small>运行来源　{html.escape(str(source))}<br>SHA-256　{hashlib.sha256(source.read_bytes()).hexdigest()}</small></p></html>"""
    (out / "comparison.html").write_text(body, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--pythonweb", type=Path, required=True)
    parser.add_argument("--input-lowpass", type=float, default=0, help="causal input low-pass (Hz), 0 bypasses")
    parser.add_argument("--out", type=Path, default=Path("validation/pythonweb"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.pythonweb.resolve()))
    from my_django_server.abp_model import abp_detect
    source = Path(abp_detect.__code__.co_filename).resolve()
    if source != (args.pythonweb / "my_django_server/abp_model.py").resolve():
        raise ValueError("unexpected PythonWeb module location")
    args.out.mkdir(parents=True, exist_ok=True)
    stats, rows, events, figures = [], [], [], []
    with ZipFile(args.archive) as z, TemporaryDirectory() as temp:
        for name, off_min, channel in (("mgh043", 22, "Pressure 3"), ("mgh055", 17, "ART")):
            path = Path(temp)/name
            for suffix in (".hea", ".dat", ".ari"):
                with z.open(f"mgh_iabp/{name}{suffix}") as src, path.with_suffix(suffix).open("wb") as dst:
                    copyfileobj(src, dst)
            fs = wfdb.rdheader(str(path)).fs
            for offset_s in range(18, 54, 6):
                begin = round((off_min*60 + offset_s)*fs)
                end = begin + round(6*fs)
                first = max(0, begin-round(12*fs))
                _, chunks = wfdb_input(path, channel, first, end)
                p = np.concatenate([x for x, _ in chunks])
                ann = wfdb.rdann(str(path), "ari", sampfrom=begin, sampto=end-1)
                beats = np.unique([k for k, symbol in zip(ann.sample, ann.symbol) if symbol in BEAT_SYMBOLS]).astype(int)
                if not np.isfinite(p).all() or len(p) != end-first:
                    raise ValueError(f"data or annotation mismatch: {name} {begin}")
                for offset in (begin, first):
                    recorded = p[offset-first:]
                    arr = pressure_input(recorded, fs, args.input_lowpass)
                    history = (begin-offset)/fs
                    meta = dict(record=name, start_min=begin/fs/60, history_s=history, input_lowpass_hz=args.input_lowpass)
                    stat, rr, pts, iem, wk = compare_window(abp_detect, arr, fs, offset, begin, beats, meta)
                    stats.append(dict(**stat, channel=channel, context=f"IABP OFF at {off_min} min"))
                    rows.extend(rr)
                    events.extend(pts)
                    if history == 0:
                        title = f"{name} at {off_min}:{offset_s:02d} | pump off"
                        img = waveform_image(arr, fs, begin, beats, iem, wk, title,
                                             recorded if args.input_lowpass else None)
                        figures.append((title, len(iem), len(wk), stat["iem_sqi_mean_input"], img))
                        if offset_s == 18:
                            (args.out / f"{name}_off.png").write_bytes(img)
    summary = summarize(stats, rows)
    for name, data in (("summary", summary), ("windows", stats), ("beats", rows), ("points", events)):
        save_rows(args.out / (name + ".csv"), data)
    write_report(args.out, summary, figures, source, args.input_lowpass)


if __name__ == "__main__":
    main()
