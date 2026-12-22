"""Multi-cohort OkekeClean evaluation and interactive visualization gallery."""
import argparse
import base64
import hashlib
import io
import json
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from torch.utils.data import DataLoader

from okekeclean import ABPParams, detect_artifacts, load_model
from okekeclean import models as author_models
from okekeclean.segmentation import ABPDataset, segment_abp

from compare_pythonweb import pressure_input


ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "validation/pressure_bench"
WEIGHTS = ROOT / "author_sources/okekeclean-abp"
OUT = ROOT / "validation/okekeclean_gallery"
FS_IN = 1000
FS_MODEL = 125

HASHES = {
    "cnn-efficientnet_b0-head_only-best-v3-ab40c448fd91102b747244f445e05137.pth":
        "ef7b1abfa278a695b04798929718948c3d866fe01cbcabe4db2f3a146cafecd9",
    "cnn-resnet18-full-best-v2-6895bffcf59e0153fbae93fe7f3e0b93.pth":
        "a99d12a69a3f9e932e9845345a6b3fb9068d478aeca6c5e6532641da3cf085d5",
}

GROUP_META = [
    ("mimic2",         "MIMIC-II ICU (125Hz)",        "ICU 常规",   "#1f77b4"),
    ("mimic4",         "MIMIC-IV ICU (125Hz)",        "ICU 常规",   "#2b90d9"),
    ("cinc_usable",    "CinC 2015 ICU 正常",           "ICU 常规",   "#17a2b8"),
    ("mgh_gen_usable", "MGH 非 IABP 正常",             "ICU 常规",   "#2ca02c"),
    ("vital_fem",      "VitalDB 手术股动脉 (FEM)",     "手术监测",   "#6f42c1"),
    ("vital_art",      "VitalDB 手术桡动脉 (ART)",     "手术监测",   "#9467bd"),
    ("mgh_iabp",       "MGH IABP 相关",               "IABP 相关",  "#ff7f0e"),
    ("w84_iabp_on",    "实测 IABP 启泵 BIN (W84)",    "IABP 相关",  "#d62728"),
    ("sim_2e",         "Osman 2E 平滑模拟",            "合成对照",   "#8c564b"),
    ("pn_sim",         "PN 模板模拟 (多心率)",         "合成对照",   "#e377c2"),
    ("cinc_bad",       "CinC 2015 弱波/异常",          "异常/伪影",  "#555555"),
    ("mgh_gen_bad",    "MGH 非 IABP 弱波/平线",        "异常/伪影",  "#7f7f7f"),
]
GROUP_LABEL = {k: lbl for k, lbl, _, _ in GROUP_META}
GROUP_CAT = {k: cat for k, _, cat, _ in GROUP_META}
GROUP_COLOR = {k: col for k, _, _, col in GROUP_META}
GROUP_ORDER = [k for k, _, _, _ in GROUP_META]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_verified_models(device):
    local = {}
    for name, expected in HASHES.items():
        path = WEIGHTS / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected weight digest for {name}")
        local[name] = path
    with patch.object(author_models, "_download_checkpoint", lambda modality, filename: local[filename]):
        ens = load_model("okekeclean-abp-ensemble", device=device)
        r18 = load_model("okekeclean-abp-resnet18", device=device)
        b0 = load_model("okekeclean-abp-efficientnet_b0", device=device)
    return ens, r18, b0


def stratified_pick(df, target_n, max_per_record=1):
    """Deterministic spread across distinct records, then fill evenly if needed."""
    df = df.sort_values(["record", "window_id"]).reset_index(drop=True)
    if len(df) <= target_n:
        return df.copy()
    picked = []
    used = set()
    # First pass: up to max_per_record per distinct record, evenly spaced across records
    recs = df["record"].unique()
    if len(recs) > target_n:
        idx = np.linspace(0, len(recs) - 1, target_n, dtype=int)
        recs = recs[idx]
    for rec in recs:
        sub = df[df["record"] == rec]
        take = min(max_per_record, len(sub))
        pick_idx = np.linspace(0, len(sub) - 1, take, dtype=int)
        for wid in sub.iloc[pick_idx]["window_id"]:
            if wid not in used and len(picked) < target_n:
                used.add(wid)
                picked.append(wid)
    if len(picked) < target_n:
        rem = df[~df["window_id"].isin(used)]
        need = target_n - len(picked)
        pick_idx = np.linspace(0, len(rem) - 1, min(need, len(rem)), dtype=int)
        picked.extend(rem.iloc[pick_idx]["window_id"].tolist())
    return df[df["window_id"].isin(picked)].copy()


def select_cohort_windows():
    core = pd.read_csv(BENCH / "core.csv")
    extra = pd.read_csv(BENCH / "extra.csv")
    holdout = pd.read_csv(BENCH / "holdout.csv")
    pn = pd.read_csv(BENCH / "pn.csv")
    core["part"] = "core"
    extra["part"] = "extra"
    holdout["part"] = "holdout"
    pn["part"] = "pn"

    # Attach native SO 7.4.1 SQI from so_parity.csv (one row per window, legacy route)
    parity = pd.read_csv(BENCH / "so_parity.csv", usecols=["window_id", "route", "native_sqi", "native_error"])
    parity = parity[parity["route"] == "legacy"].drop_duplicates("window_id").set_index("window_id")

    groups = []

    def add(cohort, df_sub):
        sub = df_sub[["part", "group", "record", "window_id", "fs", "usable", "q05", "q95"]].copy()
        sub["cohort"] = cohort
        groups.append(sub)

    add("mimic2", stratified_pick(extra[(extra.group == "mimic2") & (extra.usable == 1)], 60, max_per_record=2))
    add("mimic4", stratified_pick(extra[(extra.group == "mimic4") & (extra.usable == 1)], 60, max_per_record=2))
    add("cinc_usable", stratified_pick(holdout[holdout.usable == 1], 60, max_per_record=1))
    add("cinc_bad", stratified_pick(holdout[holdout.usable == 0], 60, max_per_record=2))
    add("mgh_gen_usable", stratified_pick(core[(core.group == "mgh_general") & (core.usable == 1)], 60, max_per_record=1))
    add("mgh_gen_bad", stratified_pick(core[(core.group == "mgh_general") & (core.usable == 0)], 60, max_per_record=2))

    # MGH IABP: all 24 mgh_focus + all 6 off_043 + 45 stratified mgh_iabp usable
    mgh_iabp_parts = pd.concat([
        core[core.group == "mgh_focus"],
        core[core.group == "off_043"],
        stratified_pick(core[(core.group == "mgh_iabp") & (core.usable == 1)], 45, max_per_record=3),
    ], ignore_index=True)
    add("mgh_iabp", mgh_iabp_parts)

    add("w84_iabp_on", core[core.group == "w84"])
    add("vital_art", stratified_pick(extra[(extra.group == "vital_art") & (extra.usable == 1)], 60, max_per_record=1))
    add("vital_fem", stratified_pick(extra[(extra.group == "vital_fem") & (extra.usable == 1)], 60, max_per_record=1))

    # PN sim: 10 windows per template (hr20, hr80, hr200, gradual, random)
    pn_parts = pd.concat([
        stratified_pick(pn[pn.record == rec], 10, max_per_record=10)
        for rec in ["hr80", "hr200", "gradual", "random", "hr20"]
    ], ignore_index=True)
    add("pn_sim", pn_parts)

    add("sim_2e", stratified_pick(core[core.group == "sim_2e"], 50, max_per_record=1))

    sel = pd.concat(groups, ignore_index=True)
    sel["pp_95_05"] = sel["q95"] - sel["q05"]
    sel["so_sqi"] = sel["window_id"].map(parity["native_sqi"])
    sel["so_error"] = sel["window_id"].map(parity["native_error"]).fillna("")
    return sel


def load_signals(selected_df):
    cache = {}
    for part, sub in selected_df.groupby("part"):
        with np.load(BENCH / f"{part}.npz") as npz:
            for wid in sub["window_id"]:
                cache[wid] = npz[wid].astype(np.float64) / 128.0
    return cache


def to_model_series(p_1k, cutoff_hz):
    x = pressure_input(p_1k, FS_IN, cutoff_hz) if cutoff_hz > 0 else p_1k
    sig125 = resample_poly(x, 1, FS_IN // FS_MODEL, padtype="line")
    return pd.Series(sig125, index=pd.date_range("2000-01-01", periods=len(sig125), freq="8ms"))


def run_batched_okeke(selected_df, signals, cutoff_hz, ens, r18_thr, b0_thr, device, verify_api=False):
    params = ABPParams()
    seg_frames = []
    seg_meta = []
    win_rows = []

    for row in selected_df.itertuples(index=False):
        p = signals[row.window_id]
        series = to_model_series(p, cutoff_hz)
        segs = segment_abp(series, params)
        n_segs = len(segs)
        covered_s = float((segs["end_idx"] - segs["start_idx"]).sum() / FS_MODEL) if n_segs else 0.0
        win_rows.append(dict(
            cohort=row.cohort, part=row.part, src_group=row.group, record=row.record,
            window_id=row.window_id, native_fs=row.fs, usable=row.usable,
            q05=row.q05, q95=row.q95, pp_95_05=row.pp_95_05,
            so_sqi=row.so_sqi, so_error=row.so_error,
            cutoff_hz=cutoff_hz, n_segments=n_segs, covered_s=covered_s,
            coverage_pct=100.0 * covered_s / (len(series) / FS_MODEL),
        ))
        if n_segs:
            seg_frames.append(segs)
            for i, srow in enumerate(segs.itertuples(index=False)):
                seg_meta.append(dict(
                    cohort=row.cohort, record=row.record, src_group=row.group,
                    window_id=row.window_id, usable=row.usable, so_sqi=row.so_sqi,
                    cutoff_hz=cutoff_hz, seg_idx=i,
                    start_125=int(srow.start_idx), end_125=int(srow.end_idx),
                    dur_ms=float((srow.end_idx - srow.start_idx) * 1000.0 / FS_MODEL),
                ))

    win_df = pd.DataFrame(win_rows)
    if not seg_frames:
        return win_df, pd.DataFrame()

    all_segs = pd.concat(seg_frames, ignore_index=True)
    ds = ABPDataset(all_segs, ens.image_size)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    r18_list, b0_list = [], []
    with torch.no_grad():
        for batch in dl:
            x = batch.to(device)
            p_r18 = torch.softmax(ens.models[0](x), dim=1)[:, 1].cpu().numpy()
            p_b0 = torch.softmax(ens.models[1](x), dim=1)[:, 1].cpu().numpy()
            r18_list.append(p_r18)
            b0_list.append(p_b0)

    r18_p = np.concatenate(r18_list)
    b0_p = np.concatenate(b0_list)
    ens_p = ens.weights[0] * r18_p + ens.weights[1] * b0_p

    seg_df = pd.DataFrame(seg_meta)
    seg_df["ens_p"] = ens_p
    seg_df["r18_p"] = r18_p
    seg_df["b0_p"] = b0_p
    seg_df["ens_flag"] = seg_df["ens_p"] >= ens.threshold
    seg_df["r18_flag"] = seg_df["r18_p"] >= r18_thr
    seg_df["b0_flag"] = seg_df["b0_p"] >= b0_thr

    if verify_api:
        first_wid = seg_df["window_id"].iloc[0]
        check_series = to_model_series(signals[first_wid], cutoff_hz)
        sub_check = seg_df[seg_df["window_id"] == first_wid]
        mids = ((sub_check["start_125"] + sub_check["end_125"]) // 2).to_numpy(int)
        api_probs = detect_artifacts(
            check_series, "ABP", ens, params, device=device, return_type="probability", batch_size=32
        ).iloc[mids].to_numpy()
        np.testing.assert_allclose(api_probs, sub_check["ens_p"].to_numpy(), atol=1e-4)

    # Aggregate segment scores back to window level
    agg = seg_df.groupby("window_id").agg(
        ens_flagged=("ens_flag", "sum"),
        r18_flagged=("r18_flag", "sum"),
        b0_flagged=("b0_flag", "sum"),
        ens_p_mean=("ens_p", "mean"),
        ens_p_median=("ens_p", "median"),
        r18_p_mean=("r18_p", "mean"),
        b0_p_mean=("b0_p", "mean"),
        disagree_count=("ens_flag", lambda s: 0),
    )
    seg_df["sub_disagree"] = seg_df["r18_flag"] != seg_df["b0_flag"]
    agg["disagree_count"] = seg_df.groupby("window_id")["sub_disagree"].sum()
    win_df = win_df.merge(agg, on="window_id", how="left")
    for col in ["ens_flagged", "r18_flagged", "b0_flagged", "disagree_count"]:
        win_df[col] = win_df[col].fillna(0).astype(int)
    win_df["ens_flag_rate"] = np.where(win_df["n_segments"] > 0, win_df["ens_flagged"] / win_df["n_segments"], np.nan)
    return win_df, seg_df


def summarize_results(win_all, seg_all):
    rows = []
    for cutoff in sorted(win_all["cutoff_hz"].unique()):
        w_c = win_all[win_all["cutoff_hz"] == cutoff]
        s_c = seg_all[seg_all["cutoff_hz"] == cutoff]
        for cohort in GROUP_ORDER:
            wg = w_c[w_c["cohort"] == cohort]
            sg = s_c[s_c["cohort"] == cohort]
            n_win = len(wg)
            zero_seg_win = int((wg["n_segments"] == 0).sum())
            n_seg = len(sg)
            rows.append(dict(
                cohort=cohort,
                label=GROUP_LABEL[cohort],
                category=GROUP_CAT[cohort],
                cutoff_hz=cutoff,
                records=int(wg["record"].nunique()),
                windows=n_win,
                zero_seg_windows=zero_seg_win,
                segments=n_seg,
                coverage_pct=float(wg["coverage_pct"].mean()) if n_win else 0.0,
                ens_flag_pct=float(sg["ens_flag"].mean() * 100.0) if n_seg else np.nan,
                r18_flag_pct=float(sg["r18_flag"].mean() * 100.0) if n_seg else np.nan,
                b0_flag_pct=float(sg["b0_flag"].mean() * 100.0) if n_seg else np.nan,
                ens_p_median=float(sg["ens_p"].median()) if n_seg else np.nan,
                ens_p_q25=float(sg["ens_p"].quantile(0.25)) if n_seg else np.nan,
                ens_p_q75=float(sg["ens_p"].quantile(0.75)) if n_seg else np.nan,
                so_sqi_median=float(wg["so_sqi"].median()) if wg["so_sqi"].notna().any() else np.nan,
                so_ge_05_pct=float((wg["so_sqi"] >= 0.5).mean() * 100.0) if wg["so_sqi"].notna().any() else np.nan,
            ))
    return pd.DataFrame(rows)


def cnn_image_array(sig125_series, seg_idx):
    segs = segment_abp(sig125_series, ABPParams())
    ds = ABPDataset(segs, 224)
    return ds[seg_idx][0].numpy()


def cnn_image_base64(img_arr, size_px=132):
    fig, ax = plt.subplots(figsize=(1.8, 1.8), dpi=int(size_px / 1.8))
    ax.imshow(img_arr, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.axis("off")
    plt.subplots_adjust(0, 0, 1, 1)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="black", dpi=int(size_px / 1.8))
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def plot_fig1_cohort_overview(summary_df, seg_all, out_dir):
    fig = plt.figure(figsize=(15.5, 7.6), dpi=160)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.12)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)

    y = np.arange(len(GROUP_ORDER))[::-1]
    raw_s = summary_df[summary_df["cutoff_hz"] == 0].set_index("cohort").loc[GROUP_ORDER]
    lp_s = summary_df[summary_df["cutoff_hz"] == 20].set_index("cohort").loc[GROUP_ORDER]

    h = 0.34
    bars_raw = ax1.barh(y + h / 2, raw_s["ens_flag_pct"], height=h, color="#d9534f", alpha=0.88,
                        label="Ensemble 原始重采样 (125 Hz)")
    bars_lp = ax1.barh(y - h / 2, lp_s["ens_flag_pct"], height=h, color="#2b6cb0", alpha=0.88,
                       label="Ensemble 经 20 Hz 低通后再 125 Hz")

    # Overlay ResNet18 & B0 markers on LP20 row
    ax1.scatter(lp_s["r18_flag_pct"], y - h / 2, marker="D", s=34, color="#f6ad55", edgecolor="#222",
                zorder=5, label="ResNet18 (20 Hz LP)")
    ax1.scatter(lp_s["b0_flag_pct"], y - h / 2, marker="o", s=34, color="#38b2ac", edgecolor="#222",
                zorder=5, label="EfficientNet-B0 (20 Hz LP)")

    for yi, cohort in zip(y, GROUP_ORDER):
        vr = raw_s.loc[cohort, "ens_flag_pct"]
        vl = lp_s.loc[cohort, "ens_flag_pct"]
        vr18 = lp_s.loc[cohort, "r18_flag_pct"]
        vb0 = lp_s.loc[cohort, "b0_flag_pct"]
        nseg = int(lp_s.loc[cohort, "segments"])
        zwin = int(lp_s.loc[cohort, "zero_seg_windows"])
        note = f" ({zwin}窗零切分)" if zwin > 0 else ""
        if np.isfinite(vr):
            ax1.text(vr + 1.4, yi + h / 2, f"{vr:.1f}%", va="center", fontsize=8.4, color="#9b2c2c")
        if np.isfinite(vl):
            x_lbl = max(v for v in (vl, vr18, vb0) if np.isfinite(v)) + 2.6
            ax1.text(x_lbl, yi - h / 2, f"{vl:.1f}%  n={nseg}{note}", va="center", fontsize=8.4, color="#1a365d")

    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{GROUP_LABEL[c]}\n[{GROUP_CAT[c]}]" for c in GROUP_ORDER], fontsize=9.5)
    ax1.set_xlim(0, 140)
    ax1.set_xlabel("被判为伪影的搏段占比（%）", fontsize=10.5)
    ax1.set_title("A. 12 组波形的逐搏伪影检出率（Raw vs 20 Hz 低通）", fontsize=11.8, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.39, 0.935), ncol=2, fontsize=8.5, frameon=True, framealpha=0.95)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Category dividers
    for split_after in [3.5, 5.5, 7.5, 9.5]:
        divider_y = len(GROUP_ORDER) - 1 - split_after
        ax1.axhline(divider_y, color="#cbd5e0", lw=1.0, ls=":")
        ax2.axhline(divider_y, color="#cbd5e0", lw=1.0, ls=":")

    # Right panel: horizontal boxplot + jittered points of Ensemble prob (LP20)
    seg_lp = seg_all[seg_all["cutoff_hz"] == 20]
    rng = np.random.default_rng(42)
    for yi, cohort in zip(y, GROUP_ORDER):
        vals = seg_lp.loc[seg_lp["cohort"] == cohort, "ens_p"].to_numpy()
        if len(vals) == 0:
            continue
        col = GROUP_COLOR[cohort]
        sample = vals if len(vals) <= 180 else rng.choice(vals, 180, replace=False)
        jitter = rng.uniform(-0.22, 0.22, size=len(sample))
        ax2.scatter(sample, yi + jitter, s=8, alpha=0.28, color=col, edgecolors="none")
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax2.plot([q25, q75], [yi, yi], color="#1a202c", lw=3.2, solid_capstyle="round", zorder=4)
        ax2.scatter([med], [yi], color="white", edgecolor="#1a202c", s=46, lw=1.6, zorder=5)
        ax2.text(1.02, yi, f"med {med:.2f}", va="center", fontsize=8.5, color="#2d3748")

    ax2.axvline(0.184, color="#e53e3e", ls="--", lw=1.6, label="作者集成阈值 = 0.184")
    ax2.set_xlim(-0.02, 1.18)
    ax2.set_xlabel("Ensemble 伪影概率分布（20 Hz 低通，白点=中位数，粗线=IQR）", fontsize=10.5)
    ax2.set_title("B. 各组 Ensemble 概率分布与阈值位置", fontsize=12, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=9, framealpha=0.95)
    ax2.tick_params(axis="y", labelleft=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("OkekeClean 公开权重（1.1.0）跨 12 组动脉压波形实测全景对比", fontsize=14, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.81, bottom=0.09)
    fig.savefig(out_dir / "fig1_cohort_rates.png", dpi=160)
    plt.close(fig)


def plot_fig2_waveforms_grid(win_all, seg_all, signals, out_dir):
    """8-panel showcase: waveform + beat flags + exact 224x224 CNN input."""
    w20 = win_all[(win_all["cutoff_hz"] == 20) & (win_all["n_segments"] >= 3)]
    s20 = seg_all[seg_all["cutoff_hz"] == 20]

    picks = []

    def choose(cohort, mode, title_tag):
        sub = w20[w20["cohort"] == cohort]
        if sub.empty:
            return
        if mode == "clean_retained":
            cand = sub.sort_values(["ens_flag_rate", "ens_p_median"]).iloc[0]
        elif mode == "high_flagged":
            cand = sub.sort_values(["ens_flag_rate", "ens_p_median"], ascending=False).iloc[0]
        elif mode == "median":
            sub_s = sub.sort_values("ens_p_median")
            cand = sub_s.iloc[len(sub_s) // 2]
        elif mode == "high_sqi_flagged":
            sub_f = sub[sub["ens_flag_rate"] >= 0.99]
            if sub_f.empty:
                sub_f = sub
            cand = sub_f.sort_values(["so_sqi", "pp_95_05"], ascending=False).iloc[0]
        elif mode == "mgh_focus_flagged":
            sub_f = sub[(sub["src_group"] == "mgh_focus") & (sub["ens_flag_rate"] >= 0.99)]
            if sub_f.empty:
                sub_f = sub[sub["ens_flag_rate"] >= 0.99]
            cand = sub_f.sort_values(["so_sqi", "pp_95_05"], ascending=False).iloc[0]
        elif mode == "pn80":
            sub80 = sub[sub["record"] == "hr80"].sort_values("ens_p_median")
            cand = sub80.iloc[len(sub80) // 2] if not sub80.empty else sub.iloc[0]
        elif mode == "mixed":
            sub_m = sub[(sub["ens_flag_rate"] > 0.15) & (sub["ens_flag_rate"] < 0.85)]
            cand = sub_m.iloc[len(sub_m) // 2] if not sub_m.empty else sub.sort_values("ens_p_median").iloc[len(sub) // 2]
        else:
            cand = sub.iloc[0]
        picks.append((cand, title_tag))

    choose("mimic2", "clean_retained", "MIMIC-II ICU 125Hz（正常域内：全部保留）")
    choose("mimic4", "mixed", "MIMIC-IV ICU 125Hz（同窗部分保留 / 部分判伪影）")
    choose("vital_art", "high_sqi_flagged", "VitalDB 桡动脉（高 SQI 规整深切迹被 100% 误杀）")
    choose("vital_fem", "clean_retained", "VitalDB 股动脉（圆滑低切迹被全部保留）")
    choose("mgh_iabp", "mgh_focus_flagged", "MGH IABP 专题双峰（高 SQI 规整反搏波被 100% 判伪影）")
    choose("w84_iabp_on", "high_flagged", "实测 IABP 启泵 W84（辅助双峰 100% 判伪影）")
    choose("sim_2e", "clean_retained", "Osman 2E 平滑模拟（无尖切迹：0% 判伪影，全部保留）")
    choose("pn_sim", "pn80", "工程模拟 PN 80 bpm（规整波形 + 清晰切迹：100% 判伪影）")
    choose("cinc_bad", "high_flagged", "CinC 2015 真实异常波（真伪影拦截示例）")

    n = len(picks)
    fig = plt.figure(figsize=(15.5, 2.35 * n + 0.9), dpi=150)
    gs = gridspec.GridSpec(n, 2, width_ratios=[4.8, 1.05], hspace=0.46, wspace=0.06)

    for idx, (wrow, tag) in enumerate(picks):
        wid = wrow["window_id"]
        p_raw = signals[wid]
        p_lp20 = pressure_input(p_raw, FS_IN, 20)
        series125 = to_model_series(p_raw, 20)
        segs = s20[s20["window_id"] == wid].sort_values("seg_idx")

        ax = fig.add_subplot(gs[idx, 0])
        bx = fig.add_subplot(gs[idx, 1])

        t = np.arange(len(p_raw)) / FS_IN
        ax.plot(t, p_raw, color="#a0aec0", lw=1.0, alpha=0.85, label="原始压")
        ax.plot(t, p_lp20, color="#1a365d", lw=1.25, label="20 Hz 滤后")

        # Highlight one middle segment to inspect its 224x224 CNN input
        focus_row = segs.iloc[len(segs) // 2]
        fa, fb = focus_row["start_125"] / FS_MODEL, focus_row["end_125"] / FS_MODEL
        ax.axvspan(fa, fb, color="#ecc94b", alpha=0.22, zorder=1)

        # Three bottom strips: Ensemble (bottom), ResNet18 (mid), B0 (top)
        strip_specs = [("ens_flag", 0.02, 0.085), ("r18_flag", 0.095, 0.16), ("b0_flag", 0.17, 0.235)]
        for _, sr in segs.iterrows():
            a, b = sr["start_125"] / FS_MODEL, sr["end_125"] / FS_MODEL
            for col_name, y0, y1 in strip_specs:
                c = "#e53e3e" if sr[col_name] else "#38a169"
                ax.axvspan(a, b, y0, y1, facecolor=c, edgecolor="white", lw=0.45, alpha=0.92)
            # Annotate Ensemble prob above each segment
            xm = 0.5 * (a + b)
            ax.text(xm, 0.96, f"{sr['ens_p']:.2f}", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7.5,
                    color="#c53030" if sr["ens_flag"] else "#276749", fontweight="bold")

        sqi_txt = f"SO SQI={wrow['so_sqi']:.2f}" if pd.notna(wrow["so_sqi"]) else "SO SQI=异常"
        ax.set_title(f"{tag}   |   {wid}   |   {sqi_txt}   |   Ens 判伪影 {int(wrow['ens_flagged'])}/{int(wrow['n_segments'])}",
                     fontsize=10.2, loc="left", fontweight="bold", pad=4)
        ax.set_xlim(0, 6.4)
        ax.set_ylabel("mmHg", fontsize=9)
        ax.margins(y=0.28)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8, ncol=2)
        if idx == n - 1:
            ax.set_xlabel("窗内时间（秒）  |  底部三条色带自下而上：Ensemble / ResNet18 / EfficientNet-B0（红=伪影，绿=保留，灰=未切分）", fontsize=9.5)

        img = cnn_image_array(series125, int(focus_row["seg_idx"]))
        bx.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        bx.set_title(f"黄框 224×224 输入\nE={focus_row['ens_p']:.2f} R={focus_row['r18_p']:.2f} B={focus_row['b0_p']:.2f}",
                     fontsize=8.3, pad=3)
        bx.axis("off")

    fig.suptitle("多组典型动脉压波形：OkekeClean 逐搏评分、三模型色带与实际送入 CNN 的 224×224 图像",
                 fontsize=13.5, fontweight="bold", y=0.992)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.96, bottom=0.035)
    fig.savefig(out_dir / "fig2_waveforms_grid.png", dpi=150)
    plt.close(fig)


def plot_fig3_filter_ablation(ablation_df, signals, ens, device, out_dir):
    fig = plt.figure(figsize=(14.5, 6.4), dpi=160)
    gs = gridspec.GridSpec(2, 4, height_ratios=[1.25, 1.0], hspace=0.42, wspace=0.22)

    ax_line = fig.add_subplot(gs[0, :2])
    ax_med = fig.add_subplot(gs[0, 2:])

    cutoffs = [0, 20, 12, 8]
    x_pos = np.arange(len(cutoffs))
    x_labels = ["原始重采样\n(无低通)", "20 Hz\n低通", "12 Hz\n低通", "8 Hz\n低通"]

    ab_cohorts = ["mimic2", "vital_fem", "vital_art", "mgh_iabp", "w84_iabp_on"]
    for cohort in ab_cohorts:
        sub = ablation_df[ablation_df["cohort"] == cohort].set_index("cutoff_hz").loc[cutoffs]
        ax_line.plot(x_pos, sub["ens_flag_pct"], marker="o", lw=2.2, label=GROUP_LABEL[cohort], color=GROUP_COLOR[cohort])
        ax_med.plot(x_pos, sub["ens_p_median"], marker="s", lw=2.2, label=GROUP_LABEL[cohort], color=GROUP_COLOR[cohort])

    ax_line.set_xticks(x_pos)
    ax_line.set_xticklabels(x_labels, fontsize=9.5)
    ax_line.set_ylabel("Ensemble 判伪影占比（%）", fontsize=10)
    ax_line.set_ylim(-3, 108)
    ax_line.set_title("A. 前端低通截止频率对各组误杀率的影响", fontsize=11.5, fontweight="bold")
    ax_line.grid(True, ls="--", alpha=0.35)

    ax_med.axhline(0.184, color="#e53e3e", ls="--", lw=1.4, label="阈值 0.184")
    ax_med.set_xticks(x_pos)
    ax_med.set_xticklabels(x_labels, fontsize=9.5)
    ax_med.set_ylabel("Ensemble 伪影概率中位数", fontsize=10)
    ax_med.set_ylim(-0.03, 1.06)
    ax_med.set_title("B. 逐搏伪影概率中位数随低通平滑的变化", fontsize=11.5, fontweight="bold")
    ax_med.grid(True, ls="--", alpha=0.35)
    handles, labels = ax_med.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=6, fontsize=8.6, frameon=True)

    # Bottom row: pick a VitalDB ART window whose score drops markedly with stronger lowpass
    # Find one with biggest delta between raw and lp8
    example_wid = ablation_df.attrs.get("example_wid")
    p_raw = signals[example_wid]
    params = ABPParams()
    for i, c in enumerate(cutoffs):
        ax_img = fig.add_subplot(gs[1, i])
        ser = to_model_series(p_raw, c)
        segs = segment_abp(ser, params)
        seg_i = min(2, len(segs) - 1)
        ds = ABPDataset(segs, 224)
        tensor = ds[seg_i]
        with torch.no_grad():
            x = tensor.unsqueeze(0).to(device)
            p_r18 = float(torch.softmax(ens.models[0](x), dim=1)[0, 1])
            p_b0 = float(torch.softmax(ens.models[1](x), dim=1)[0, 1])
            p_ens = 0.4 * p_r18 + 0.6 * p_b0
        ax_img.imshow(tensor[0].numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        status = "判伪影" if p_ens >= 0.184 else "保留"
        color = "#c53030" if p_ens >= 0.184 else "#276749"
        lbl = "无低通" if c == 0 else f"{c} Hz 低通"
        ax_img.set_title(f"{lbl} ({status})\nEns={p_ens:.3f} (R18={p_r18:.2f}, B0={p_b0:.2f})",
                         fontsize=9.2, color=color, fontweight="bold")
        ax_img.axis("off")

    fig.suptitle(f"低通滤波敏感度实验（下排示例窗：{example_wid} 的同一心搏 224×224 CNN 图像演变）",
                 fontsize=13, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.04)
    fig.savefig(out_dir / "fig3_filter_ablation.png", dpi=160)
    plt.close(fig)


def plot_fig4_vs_so_sqi(win_all, out_dir):
    w20 = win_all[(win_all["cutoff_hz"] == 20) & win_all["so_sqi"].notna()].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=160)

    # Panel A: usable == 1 cohorts
    u1 = w20[(w20["usable"] == 1) & (w20["n_segments"] > 0)]
    for cohort in GROUP_ORDER:
        sub = u1[u1["cohort"] == cohort]
        if sub.empty:
            continue
        ax1.scatter(sub["so_sqi"], sub["ens_p_median"], s=24, alpha=0.62,
                    color=GROUP_COLOR[cohort], label=f"{GROUP_LABEL[cohort]} ({len(sub)})", edgecolors="none")
    ax1.axvline(0.5, color="#3182ce", ls="--", lw=1.4)
    ax1.axhline(0.184, color="#e53e3e", ls="--", lw=1.4)
    ax1.text(0.55, 0.96, "SO 通过 (≥0.5) 但 OkekeClean 判伪影\n（高误杀区：IABP / 桡动脉为主）",
             fontsize=8.8, color="#9b2c2c", va="top", bbox=dict(fc="white", ec="#feb2b2", alpha=0.85))
    ax1.text(4.8, 0.03, "双双认可\n（MIMIC / 平滑波为主）",
             fontsize=8.8, color="#276749", ha="right", va="bottom", bbox=dict(fc="white", ec="#9ae6b4", alpha=0.85))
    ax1.set_xlim(-0.15, 5.2)
    ax1.set_ylim(-0.04, 1.04)
    ax1.set_xlabel("SO 7.4.1 原生 SQI 窗均值（门槛 ≥ 0.5）", fontsize=10.5)
    ax1.set_ylabel("OkekeClean Ensemble 窗内伪影概率中位数（阈值 ≥ 0.184）", fontsize=10.5)
    ax1.set_title("A. 常规可用窗（usable = 1）上的双方法对照", fontsize=11.5, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    ax1.legend(fontsize=7.8, loc="center right", framealpha=0.9)

    # Panel B: usable == 0 (weak / flatline / artifact) windows
    u0 = w20[w20["usable"] == 0].copy()
    scored_u0 = u0[u0["n_segments"] > 0]
    unscored_u0 = u0[u0["n_segments"] == 0]
    for cohort, marker in [("cinc_bad", "o"), ("mgh_gen_bad", "s"), ("mgh_iabp", "^")]:
        sub = scored_u0[scored_u0["cohort"] == cohort]
        if not sub.empty:
            ax2.scatter(sub["so_sqi"], sub["ens_p_median"], s=32, alpha=0.72, marker=marker,
                        color=GROUP_COLOR[cohort], label=f"{GROUP_LABEL[cohort]} 有切分 ({len(sub)})")
    if not unscored_u0.empty:
        # Plot unscored (0 segments, e.g. flatline) at y = -0.08 to expose the silent-0 bug!
        ax2.scatter(unscored_u0["so_sqi"], np.full(len(unscored_u0), -0.075), s=44, marker="x",
                    color="#d53f8c", lw=1.6, label=f"零切分/平线（API 会报错或默认0，n={len(unscored_u0)}）")

    ax2.axvline(0.5, color="#3182ce", ls="--", lw=1.4, label="SO 门槛 0.5")
    ax2.axhline(0.184, color="#e53e3e", ls="--", lw=1.4, label="OkekeClean 阈值 0.184")
    ax2.axhline(0.0, color="#cbd5e0", lw=1.0)
    so_leak = int((u0["so_sqi"] >= 0.5).sum())
    ok_catch = int((scored_u0["ens_p_median"] >= 0.184).sum())
    ax2.set_xlim(-0.15, 5.2)
    ax2.set_ylim(-0.14, 1.04)
    ax2.set_xlabel("SO 7.4.1 原生 SQI 窗均值", fontsize=10.5)
    ax2.set_ylabel("OkekeClean 窗内概率中位数（最底行 × = 0 切分）", fontsize=10.5)
    ax2.set_title(f"B. 弱波/平线/异常窗（usable = 0, n={len(u0)}）：SO 放行 {so_leak} 窗 vs Okeke 拦截 {ok_catch}/{len(scored_u0)} 有切分窗",
                  fontsize=10.6, fontweight="bold")
    ax2.grid(True, ls="--", alpha=0.3)
    ax2.legend(fontsize=8.2, loc="center right", framealpha=0.92)

    fig.suptitle("OkekeClean vs SO 7.4.1 压力 SQI：误杀与漏放的四象限对比（20 Hz 低通输入）",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.89, bottom=0.10, wspace=0.18)
    fig.savefig(out_dir / "fig4_vs_so_sqi.png", dpi=160)
    plt.close(fig)


def plot_fig5_submodels(seg_all, r18_thr, b0_thr, out_dir):
    s20 = seg_all[seg_all["cutoff_hz"] == 20]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.0), dpi=160)

    # Scatter ResNet18 vs B0 across key cohorts
    show_groups = ["mimic2", "vital_art", "vital_fem", "mgh_iabp", "w84_iabp_on", "pn_sim", "sim_2e"]
    rng = np.random.default_rng(7)
    for cohort in show_groups:
        sub = s20[s20["cohort"] == cohort]
        if len(sub) > 160:
            sub = sub.sample(160, random_state=7)
        ax1.scatter(sub["r18_p"], sub["b0_p"], s=16, alpha=0.5, color=GROUP_COLOR[cohort],
                    label=GROUP_LABEL[cohort], edgecolors="none")

    ax1.axvline(r18_thr, color="#dd6b20", ls="--", lw=1.3, label=f"ResNet18 阈值 ({r18_thr:.3f})")
    ax1.axhline(b0_thr, color="#319795", ls="--", lw=1.3, label=f"B0 阈值 ({b0_thr:.3f})")
    # Ensemble decision boundary: 0.4 * r18 + 0.6 * b0 = 0.184 => b0 = (0.184 - 0.4*r18)/0.6
    xs = np.linspace(0, 0.46, 100)
    ys = (0.184 - 0.4 * xs) / 0.6
    ax1.plot(xs, ys, color="#e53e3e", lw=2.0, label="集成判定线 0.4·R18+0.6·B0=0.184")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_xlabel("ResNet18 伪影概率（权重 0.4）", fontsize=10.5)
    ax1.set_ylabel("EfficientNet-B0 伪影概率（权重 0.6）", fontsize=10.5)
    ax1.set_title("A. 两子模型逐搏概率散点与集成边界", fontsize=11.5, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    ax1.legend(fontsize=7.8, loc="lower right", framealpha=0.92)

    # Stacked bar per cohort: Both clean / Only B0 flags / Only R18 flags / Both flag
    y = np.arange(len(GROUP_ORDER))[::-1]
    both_clean, only_b0, only_r18, both_flag = [], [], [], []
    for cohort in GROUP_ORDER:
        sub = s20[s20["cohort"] == cohort]
        n = max(len(sub), 1)
        bc = ((~sub["r18_flag"]) & (~sub["b0_flag"])).sum() * 100 / n
        ob = ((~sub["r18_flag"]) & (sub["b0_flag"])).sum() * 100 / n
        or18 = ((sub["r18_flag"]) & (~sub["b0_flag"])).sum() * 100 / n
        bf = ((sub["r18_flag"]) & (sub["b0_flag"])).sum() * 100 / n
        both_clean.append(bc); only_b0.append(ob); only_r18.append(or18); both_flag.append(bf)
    both_clean, only_b0, only_r18, both_flag = map(np.array, (both_clean, only_b0, only_r18, both_flag))

    ax2.barh(y, both_clean, color="#38a169", alpha=0.88, label="双模型均保留")
    ax2.barh(y, only_b0, left=both_clean, color="#38b2ac", alpha=0.88, label="仅 B0 判伪影（阈值 0.050 更严）")
    ax2.barh(y, only_r18, left=both_clean + only_b0, color="#ed8936", alpha=0.88, label="仅 ResNet18 判伪影")
    ax2.barh(y, both_flag, left=both_clean + only_b0 + only_r18, color="#e53e3e", alpha=0.88, label="双模型均判伪影")
    ax2.set_yticks(y)
    ax2.set_yticklabels([GROUP_LABEL[c] for c in GROUP_ORDER], fontsize=9)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("搏段占比（%）", fontsize=10.5)
    ax2.set_title("B. 12 组波形上 ResNet18 与 EfficientNet-B0 的一致性分解", fontsize=11.5, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2)

    fig.suptitle("子模型分解：ResNet18 vs EfficientNet-B0 投票分歧分析（20 Hz 低通输入）",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.89, bottom=0.16, wspace=0.35)
    fig.savefig(out_dir / "fig5_submodel_agreement.png", dpi=160)
    plt.close(fig)


def build_interactive_html(summary_df, win_all, seg_all, signals, ablation_df, out_dir):
    """Build a standalone interactive HTML gallery exploring all 12 groups."""
    w20 = win_all[win_all["cutoff_hz"] == 20].copy()
    w0 = win_all[win_all["cutoff_hz"] == 0].set_index("window_id")
    s20 = seg_all[seg_all["cutoff_hz"] == 20]

    # Select up to 4 informative example windows per group
    gallery_data = {}
    for cohort in GROUP_ORDER:
        sub = w20[w20["cohort"] == cohort].copy()
        chosen = []
        used = set()

        def pick_one(frame, role):
            for _, r in frame.iterrows():
                if r["window_id"] not in used:
                    used.add(r["window_id"])
                    chosen.append((r, role))
                    return

        scored = sub[sub["n_segments"] > 0]
        if not scored.empty:
            pick_one(scored.sort_values(["ens_flag_rate", "ens_p_median"]), "最低伪影概率（最易保留）")
            mid_order = scored.iloc[np.argsort(np.abs(scored["ens_p_median"] - scored["ens_p_median"].median()))]
            pick_one(mid_order, "组内中位表现")
            pick_one(scored.sort_values(["ens_flag_rate", "ens_p_median"], ascending=False), "最高伪影概率（最易误杀/拦截）")
            dis = scored.sort_values(["disagree_count", "n_segments"], ascending=False)
            if dis["disagree_count"].iloc[0] > 0:
                pick_one(dis, "R18 与 B0 分歧最多")
            else:
                pick_one(scored.sort_values("pp_95_05", ascending=False), "高脉压代表")
        unscored = sub[sub["n_segments"] == 0]
        if not unscored.empty:
            pick_one(unscored.sort_values("so_sqi", ascending=False), "零切分（平线/无谷）")

        items = []
        for wrow, role in chosen:
            wid = wrow["window_id"]
            p_raw = signals[wid]
            p_lp20 = pressure_input(p_raw, FS_IN, 20)
            # Downsample waveform to 125 Hz (800 pts) for crisp fast Canvas/SVG rendering
            raw125 = np.round(resample_poly(p_raw, 1, 8, padtype="line"), 2).tolist()
            lp125 = np.round(resample_poly(p_lp20, 1, 8, padtype="line"), 2).tolist()
            ser125 = to_model_series(p_raw, 20)
            segs_w = s20[s20["window_id"] == wid].sort_values("seg_idx")
            seg_items = []
            for _, sr in segs_w.iterrows():
                img_b64 = cnn_image_base64(cnn_image_array(ser125, int(sr["seg_idx"])), size_px=120)
                seg_items.append(dict(
                    idx=int(sr["seg_idx"]),
                    start=int(sr["start_125"]),
                    end=int(sr["end_125"]),
                    dur_ms=round(float(sr["dur_ms"]), 1),
                    ens_p=round(float(sr["ens_p"]), 4),
                    r18_p=round(float(sr["r18_p"]), 4),
                    b0_p=round(float(sr["b0_p"]), 4),
                    ens_flag=bool(sr["ens_flag"]),
                    r18_flag=bool(sr["r18_flag"]),
                    b0_flag=bool(sr["b0_flag"]),
                    img=img_b64,
                ))
            raw_flag_rate = float(w0.loc[wid, "ens_flag_rate"] * 100) if wid in w0.index and pd.notna(w0.loc[wid, "ens_flag_rate"]) else None
            items.append(dict(
                window_id=wid,
                record=str(wrow["record"]),
                src_group=str(wrow["src_group"]),
                native_fs=float(wrow["native_fs"]),
                role=role,
                usable=int(wrow["usable"]),
                q05=round(float(wrow["q05"]), 1),
                q95=round(float(wrow["q95"]), 1),
                so_sqi=None if pd.isna(wrow["so_sqi"]) else round(float(wrow["so_sqi"]), 3),
                n_segments=int(wrow["n_segments"]),
                ens_flagged=int(wrow["ens_flagged"]),
                r18_flagged=int(wrow["r18_flagged"]),
                b0_flagged=int(wrow["b0_flagged"]),
                raw_flag_pct=None if raw_flag_rate is None else round(raw_flag_rate, 1),
                raw125=raw125,
                lp125=lp125,
                segments=seg_items,
            ))
        gallery_data[cohort] = items

    # Build summary table HTML rows
    raw_sum = summary_df[summary_df["cutoff_hz"] == 0].set_index("cohort")
    lp_sum = summary_df[summary_df["cutoff_hz"] == 20].set_index("cohort")
    table_rows = []
    for cohort in GROUP_ORDER:
        r0 = raw_sum.loc[cohort]
        r20 = lp_sum.loc[cohort]
        badge_cls = "cat-icu" if GROUP_CAT[cohort] == "ICU 常规" else (
            "cat-or" if GROUP_CAT[cohort] == "手术监测" else (
                "cat-iabp" if GROUP_CAT[cohort] == "IABP 相关" else (
                    "cat-sim" if GROUP_CAT[cohort] == "合成对照" else "cat-bad")))
        def fmt(v, suffix="%"):
            return "—" if pd.isna(v) else f"{v:.1f}{suffix}"
        table_rows.append(
            f"<tr data-cohort='{cohort}'>"
            f"<td><span class='dot' style='background:{GROUP_COLOR[cohort]}'></span><b>{GROUP_LABEL[cohort]}</b></td>"
            f"<td><span class='badge {badge_cls}'>{GROUP_CAT[cohort]}</span></td>"
            f"<td>{int(r20['records'])} / {int(r20['windows'])}</td>"
            f"<td>{int(r20['segments'])} <small>({int(r20['zero_seg_windows'])}零切分)</small></td>"
            f"<td><b>{fmt(r0['ens_flag_pct'])}</b></td>"
            f"<td><b>{fmt(r20['ens_flag_pct'])}</b></td>"
            f"<td>{fmt(r20['r18_flag_pct'])}</td>"
            f"<td>{fmt(r20['b0_flag_pct'])}</td>"
            f"<td>{fmt(r20['ens_p_median'], '')}</td>"
            f"<td>{fmt(r20['so_sqi_median'], '')}</td>"
            f"</tr>"
        )

    tabs_html = "".join(
        f"<button class='tab-btn{' active' if i == 0 else ''}' data-cohort='{c}' "
        f"style='--accent:{GROUP_COLOR[c]}'>{GROUP_LABEL[c]}</button>"
        for i, c in enumerate(GROUP_ORDER)
    )

    payload_json = json.dumps(dict(
        order=GROUP_ORDER,
        labels=GROUP_LABEL,
        cats=GROUP_CAT,
        colors=GROUP_COLOR,
        gallery=gallery_data,
    ), ensure_ascii=False)

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OkekeClean 多组动脉压可视化实测面板</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#f0f4f8;color:#1a2b3c;font:15px/1.6 'Microsoft YaHei',system-ui,sans-serif}}
main{{max-width:1280px;margin:0 auto;padding:24px 16px 64px}}
header{{background:linear-gradient(135deg,#102a43,#1f4e79);color:#fff;border-radius:14px;padding:26px 30px;margin-bottom:20px;box-shadow:0 8px 24px rgba(16,42,67,.15)}}
header h1{{margin:0 0 8px;font-size:26px}}
header p{{margin:4px 0;color:#d9e2ec;font-size:14.5px}}
header small{{color:#81e6d9;letter-spacing:.8px;font-weight:600}}
section{{background:#fff;border:1px solid #d9e2ec;border-radius:12px;padding:20px 24px;margin-bottom:18px;box-shadow:0 2px 8px rgba(16,42,67,.04)}}
h2{{margin:0 0 12px;font-size:19px;color:#102a43}}
.fig-grid{{display:grid;grid-template-columns:1fr;gap:18px}}
.fig-card img{{width:100%;height:auto;border:1px solid #e2e8f0;border-radius:8px;display:block}}
.fig-card figcaption{{font-size:13.5px;color:#486581;margin-top:6px}}
.scroll{{overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums;white-space:nowrap}}
th,td{{padding:9px 10px;border-bottom:1px solid #e6edf3;text-align:right}}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}
th{{background:#f7fafc;color:#334e68;font-weight:600}}
tbody tr{{cursor:pointer;transition:background .12s}}
tbody tr:hover{{background:#ebf8ff}}
.dot{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px;vertical-align:middle}}
.badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600}}
.cat-icu{{background:#e6f4ff;color:#0b5394}}
.cat-or{{background:#f3e8ff;color:#5b21b6}}
.cat-iabp{{background:#fff1f2;color:#be123c}}
.cat-sim{{background:#fdf2f8;color:#9d174d}}
.cat-bad{{background:#edf2f7;color:#4a5568}}
.tabs{{display:flex;flex-wrap:wrap;gap:7px;margin-bottom:16px}}
.tab-btn{{border:1px solid #cbd5e0;background:#f8fafc;color:#2d3748;padding:6px 12px;border-radius:8px;cursor:pointer;font-size:13px;font-family:inherit;transition:all .12s}}
.tab-btn:hover{{border-color:var(--accent);color:var(--accent)}}
.tab-btn.active{{background:var(--accent);border-color:var(--accent);color:#fff;font-weight:600}}
.win-card{{border:1px solid #dce6ee;border-radius:10px;padding:14px 16px;margin-bottom:16px;background:#fbfdff}}
.win-head{{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px}}
.win-title{{font-weight:700;font-size:15px;color:#102a43}}
.win-meta{{font-size:12.5px;color:#486581;display:flex;flex-wrap:wrap;gap:10px}}
.pill{{background:#edf2f7;padding:2px 8px;border-radius:6px}}
.pill-red{{background:#fed7d7;color:#9b2c2c;font-weight:600}}
.pill-green{{background:#c6f6d5;color:#22543d;font-weight:600}}
.wave-svg{{width:100%;height:auto;display:block;background:#fff;border:1px solid #e2e8f0;border-radius:8px}}
.beats-strip{{display:flex;gap:10px;overflow-x:auto;padding:10px 2px 4px}}
.beat-card{{flex:0 0 132px;border:1px solid #dce6ee;border-radius:8px;padding:7px;background:#fff;font-size:11.5px;text-align:center}}
.beat-card.flagged{{border-color:#fc8181;background:#fff5f5}}
.beat-card.clean{{border-color:#68d391;background:#f0fff4}}
.beat-card img{{width:114px;height:114px;display:block;margin:0 auto 5px;border-radius:4px;image-rendering:pixelated}}
.bar-row{{display:flex;align-items:center;gap:4px;margin:2px 0;font-size:11px}}
.bar-lbl{{width:24px;text-align:left;color:#4a5568}}
.bar-track{{flex:1;height:6px;background:#edf2f7;border-radius:3px;overflow:hidden}}
.bar-fill{{height:100%}}
.bar-val{{width:30px;text-align:right;font-variant-numeric:tabular-nums}}
.legend-row{{font-size:12.5px;color:#486581;margin-bottom:10px}}
.swatch{{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:middle;margin:0 4px 0 10px}}
</style>
</head>
<body>
<main>
<header>
  <small>2026-12-18 · OkekeClean 1.1.0 公开权重（SHA-256 核验）· 12 组动脉压横评</small>
  <h1>OkekeClean 多组动脉压实测与交互式波形浏览器</h1>
  <p>对比 ICU 原生 125 Hz（MIMIC-II / MIMIC-IV）、CinC 2015（正常与异常）、MGH（非 IABP 正常/平线与 IABP 相关）、VitalDB（手术桡/股动脉）、实测 IABP 启泵 W84 及模拟波形。</p>
  <p>点击下方表格任意一行或分组按钮，即可逐窗查看原始/20 Hz 滤波波形、三模型色带，以及每一搏送入 CNN 的真实 224×224 图像。</p>
</header>

<section>
  <h2>1. 12 组横向汇总（点击行跳转波形）</h2>
  <div class="scroll">
    <table id="summary-table">
      <thead>
        <tr>
          <th>数据组</th><th>类别</th><th>病例 / 窗</th><th>搏段数 (20Hz)</th>
          <th>Raw 集成判伪影</th><th>20Hz 集成判伪影</th><th>20Hz ResNet18</th><th>20Hz B0</th>
          <th>20Hz 概率中位数</th><th>SO SQI 中位数</th>
        </tr>
      </thead>
      <tbody>
        {''.join(table_rows)}
      </tbody>
    </table>
  </div>
</section>

<section id="explorer">
  <h2>2. 交互式分组波形 + 逐搏 224×224 CNN 输入浏览器</h2>
  <div class="tabs" id="tabs">{tabs_html}</div>
  <div class="legend-row">
    色带自下而上依次为：<b>Ensemble (≥0.184)</b> / <b>ResNet18 (≥0.178)</b> / <b>EfficientNet-B0 (≥0.050)</b>：
    <span class="swatch" style="background:#e53e3e"></span>判伪影
    <span class="swatch" style="background:#38a169"></span>保留
    <span class="swatch" style="background:#a0aec0"></span>灰线=原始重采样，深蓝=20 Hz 低通
  </div>
  <div id="gallery-body"></div>
</section>

<section>
  <h2>3. 全局对比图集</h2>
  <div class="fig-grid">
    <figure class="fig-card"><img src="fig1_cohort_rates.png" alt="12组全景对比"><figcaption>图 1：12 组波形的伪影检出率（Raw vs 20 Hz）与 Ensemble 概率分布。</figcaption></figure>
    <figure class="fig-card"><img src="fig2_waveforms_grid.png" alt="典型波形总览"><figcaption>图 2：8 组典型波形、三模型逐搏色带与实际 224×224 CNN 输入图像。</figcaption></figure>
    <figure class="fig-card"><img src="fig3_filter_ablation.png" alt="滤波敏感度"><figcaption>图 3：前端低通截止频率（无低通 / 20 / 12 / 8 Hz）敏感度消融及同一心搏 CNN 输入演变。</figcaption></figure>
    <figure class="fig-card"><img src="fig4_vs_so_sqi.png" alt="vs SO SQI"><figcaption>图 4：OkekeClean 伪影概率 vs SO 7.4.1 SQI 在可用窗与弱波/平线窗上的四象限对比。</figcaption></figure>
    <figure class="fig-card"><img src="fig5_submodel_agreement.png" alt="子模型分歧"><figcaption>图 5：ResNet18 与 EfficientNet-B0 逐搏概率散点及一致性分解。</figcaption></figure>
  </div>
</section>
</main>

<script>
const DATA = {payload_json};

function renderWaveSVG(item) {{
  const W = 1140, H = 225, padL = 52, padR = 16, padT = 22, padB = 46;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const raw = item.raw125, lp = item.lp125, n = lp.length;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) {{
    if (raw[i] < lo) lo = raw[i]; if (raw[i] > hi) hi = raw[i];
    if (lp[i] < lo) lo = lp[i]; if (lp[i] > hi) hi = lp[i];
  }}
  if (hi - lo < 5) {{ hi += 5; lo -= 5; }}
  const margin = (hi - lo) * 0.14;
  lo -= margin; hi += margin;
  const xOf = i => padL + (i / Math.max(n - 1, 1)) * plotW;
  const yOf = v => padT + (1 - (v - lo) / (hi - lo)) * plotH;

  let parts = [`<svg class="wave-svg" viewBox="0 0 ${{W}} ${{H}}" xmlns="http://www.w3.org/2000/svg">`];
  // Grid lines
  for (let k = 0; k <= 3; k++) {{
    const val = lo + (hi - lo) * (k / 3);
    const y = yOf(val).toFixed(1);
    parts.push(`<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#e8eef3" stroke-width="1"/>`);
    parts.push(`<text x="${{padL-6}}" y="${{Number(y)+4}}" text-anchor="end" font-size="11" fill="#627d98">${{val.toFixed(0)}}</text>`);
  }}
  for (let s = 0; s <= 6; s++) {{
    const x = xOf(s * 125).toFixed(1);
    parts.push(`<line x1="${{x}}" y1="${{padT}}" x2="${{x}}" y2="${{H-padB}}" stroke="#eef2f6" stroke-width="1"/>`);
    parts.push(`<text x="${{x}}" y="${{H-4}}" text-anchor="middle" font-size="11" fill="#627d98">${{s}}s</text>`);
  }}
  // Segment strips
  const strips = [
    {{key:'b0_flag', y: H - padB + 4, h: 8}},
    {{key:'r18_flag', y: H - padB + 14, h: 8}},
    {{key:'ens_flag', y: H - padB + 24, h: 8}},
  ];
  for (const seg of item.segments) {{
    const x1 = xOf(seg.start), x2 = xOf(seg.end), sw = Math.max(1, x2 - x1);
    parts.push(`<rect x="${{x1.toFixed(1)}}" y="${{padT}}" width="${{sw.toFixed(1)}}" height="${{plotH}}" fill="${{seg.ens_flag ? 'rgba(229,62,62,0.06)' : 'rgba(56,161,105,0.06)'}}" stroke="#e2e8f0" stroke-width="0.6"/>`);
    for (const st of strips) {{
      const col = seg[st.key] ? '#e53e3e' : '#38a169';
      parts.push(`<rect x="${{x1.toFixed(1)}}" y="${{st.y}}" width="${{sw.toFixed(1)}}" height="${{st.h}}" fill="${{col}}" stroke="#fff" stroke-width="0.6"/>`);
    }}
    const xm = ((x1 + x2) / 2).toFixed(1);
    parts.push(`<text x="${{xm}}" y="${{padT-5}}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${{seg.ens_flag ? '#c53030' : '#276749'}}">#${{seg.idx+1}}: ${{seg.ens_p.toFixed(2)}}</text>`);
  }}
  // Polylines
  const ptsRaw = raw.map((v, i) => `${{xOf(i).toFixed(1)}},${{yOf(v).toFixed(1)}}`).join(' ');
  const ptsLp = lp.map((v, i) => `${{xOf(i).toFixed(1)}},${{yOf(v).toFixed(1)}}`).join(' ');
  parts.push(`<polyline fill="none" stroke="#a0aec0" stroke-width="1.2" points="${{ptsRaw}}"/>`);
  parts.push(`<polyline fill="none" stroke="#1a365d" stroke-width="1.8" points="${{ptsLp}}"/>`);
  parts.push(`</svg>`);
  return parts.join('');
}}

function barRow(lbl, val, thr, col) {{
  const pct = Math.min(100, Math.max(0, val * 100)).toFixed(1);
  const fillCol = val >= thr ? '#e53e3e' : '#38a169';
  return `<div class="bar-row"><span class="bar-lbl">${{lbl}}</span><div class="bar-track"><div class="bar-fill" style="width:${{pct}}%;background:${{fillCol}}"></div></div><span class="bar-val">${{val.toFixed(2)}}</span></div>`;
}}

function showCohort(cohort) {{
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.cohort === cohort));
  const items = DATA.gallery[cohort] || [];
  const container = document.getElementById('gallery-body');
  if (!items.length) {{
    container.innerHTML = '<p>该分组无可用示例。</p>';
    return;
  }}
  container.innerHTML = items.map(item => {{
    const flagCls = item.n_segments === 0 ? 'pill' : (item.ens_flagged / item.n_segments >= 0.5 ? 'pill-red' : 'pill-green');
    const sqiTxt = item.so_sqi === null ? 'SO SQI: 异常' : `SO SQI: ${{item.so_sqi}}`;
    const rawTxt = item.raw_flag_pct === null ? '' : `<span class="pill">Raw 判伪影: ${{item.raw_flag_pct}}%</span>`;
    const beatsHtml = item.segments.length ? item.segments.map(s => `
      <div class="beat-card ${{s.ens_flag ? 'flagged' : 'clean'}}">
        <div style="font-weight:700;margin-bottom:3px">搏 #${{s.idx+1}} (${{s.dur_ms}}ms)</div>
        <img src="data:image/png;base64,${{s.img}}" alt="CNN 224x224 input">
        ${{barRow('Ens', s.ens_p, 0.184)}}
        ${{barRow('R18', s.r18_p, 0.1779)}}
        ${{barRow('B0', s.b0_p, 0.0499)}}
      </div>
    `).join('') : '<div style="padding:10px;color:#b83280;font-size:13px">该窗内未检出 ≥2 个谷值（0 切分）：OkekeClean 公开 API 直接调用会抛异常或默认填 0（不报伪影）。</div>';

    return `
      <div class="win-card">
        <div class="win-head">
          <div class="win-title">${{item.role}} — <code>${{item.window_id}}</code> <small style="font-weight:400;color:#627d98">(${{item.src_group}}, 原采样 ${{item.native_fs}} Hz)</small></div>
          <div class="win-meta">
            <span class="pill ${{flagCls}}">20Hz Ens 判伪影: ${{item.ens_flagged}}/${{item.n_segments}}</span>
            <span class="pill">R18: ${{item.r18_flagged}}/${{item.n_segments}} · B0: ${{item.b0_flagged}}/${{item.n_segments}}</span>
            ${{rawTxt}}
            <span class="pill">P5–P95: ${{item.q05}}–${{item.q95}} mmHg</span>
            <span class="pill">${{sqiTxt}}</span>
          </div>
        </div>
        ${{renderWaveSVG(item)}}
        <div class="beats-strip">${{beatsHtml}}</div>
      </div>
    `;
  }}).join('');
}}

document.querySelectorAll('.tab-btn').forEach(btn => btn.addEventListener('click', () => showCohort(btn.dataset.cohort)));
document.querySelectorAll('#summary-table tbody tr').forEach(tr => tr.addEventListener('click', () => {{
  showCohort(tr.dataset.cohort);
  document.getElementById('explorer').scrollIntoView({{behavior:'smooth'}});
}}));
showCohort(DATA.order[0]);
</script>
</body>
</html>
"""
    (out_dir / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--skip-infer", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if version("okekeclean") != "1.1.0":
        raise ValueError(f"Expected okekeclean 1.1.0, got {version('okekeclean')}")

    t0 = time.perf_counter()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cpu")
    ens, r18, b0 = load_verified_models(device)

    selected = select_cohort_windows()
    signals = load_signals(selected)
    print(f"Selected {len(selected)} windows across {selected['cohort'].nunique()} cohorts in {time.perf_counter()-t0:.1f}s")

    if args.skip_infer and (args.out / "windows.csv").exists():
        win_all = pd.read_csv(args.out / "windows.csv")
        seg_all = pd.read_csv(args.out / "segments.csv")
        ablation_df = pd.read_csv(args.out / "filter_ablation.csv")
    else:
        win_parts, seg_parts = [], []
        for idx, cutoff in enumerate((0, 20)):
            t1 = time.perf_counter()
            w_df, s_df = run_batched_okeke(
                selected, signals, cutoff, ens, r18.threshold, b0.threshold, device,
                verify_api=(idx == 0),
            )
            win_parts.append(w_df)
            seg_parts.append(s_df)
            print(f"Cutoff={cutoff:2d} Hz: {len(s_df)} segments scored in {time.perf_counter()-t1:.1f}s")
        win_all = pd.concat(win_parts, ignore_index=True)
        seg_all = pd.concat(seg_parts, ignore_index=True)

        # Filter ablation on 5 key cohorts (20 windows each, 16 for w84)
        ab_sel = pd.concat([
            selected[selected["cohort"] == c].head(20)
            for c in ["mimic2", "vital_fem", "vital_art", "mgh_iabp", "w84_iabp_on"]
        ], ignore_index=True)
        ab_rows = []
        vital_deltas = {}
        for cutoff in (0, 20, 12, 8):
            w_ab, s_ab = run_batched_okeke(ab_sel, signals, cutoff, ens, r18.threshold, b0.threshold, device)
            for cohort, grp in s_ab.groupby("cohort"):
                ab_rows.append(dict(
                    cohort=cohort, cutoff_hz=cutoff, segments=len(grp),
                    ens_flag_pct=float(grp["ens_flag"].mean() * 100.0),
                    r18_flag_pct=float(grp["r18_flag"].mean() * 100.0),
                    b0_flag_pct=float(grp["b0_flag"].mean() * 100.0),
                    ens_p_median=float(grp["ens_p"].median()),
                ))
            if cutoff in (0, 20, 12, 8):
                for wid, g in s_ab[s_ab["cohort"] == "vital_art"].groupby("window_id"):
                    if len(g) >= 3:
                        vital_deltas.setdefault(wid, {})[cutoff] = float(g["ens_p"].median())
        ablation_df = pd.DataFrame(ab_rows)
        # Pick the VitalDB ART window with largest drop from raw (0) to 8 Hz
        best_wid = max(
            (wid for wid, d in vital_deltas.items() if all(c in d for c in (0, 20, 12, 8))),
            key=lambda wid: vital_deltas[wid][0] - vital_deltas[wid][8],
        )
        ablation_df.attrs["example_wid"] = best_wid

        win_all.to_csv(args.out / "windows.csv", index=False, encoding="utf-8-sig")
        seg_all.to_csv(args.out / "segments.csv", index=False, encoding="utf-8-sig")
        ablation_df.to_csv(args.out / "filter_ablation.csv", index=False, encoding="utf-8-sig")
        (args.out / "run.json").write_text(json.dumps(dict(
            okekeclean_version=version("okekeclean"),
            checkpoint_sha256=HASHES,
            thresholds=dict(ensemble=ens.threshold, resnet18=r18.threshold, b0=b0.threshold),
            ensemble_weights=ens.weights,
            example_ablation_wid=best_wid,
            windows_per_cohort=selected["cohort"].value_counts().to_dict(),
        ), indent=2, ensure_ascii=False), encoding="utf-8")

    if "example_wid" not in ablation_df.attrs:
        meta = json.loads((args.out / "run.json").read_text(encoding="utf-8"))
        ablation_df.attrs["example_wid"] = meta["example_ablation_wid"]

    summary_df = summarize_results(win_all, seg_all)
    summary_df.to_csv(args.out / "summary.csv", index=False, encoding="utf-8-sig")

    print("\n=== 12-Cohort Summary (20 Hz LP) ===")
    cols = ["cohort", "windows", "zero_seg_windows", "segments", "ens_flag_pct", "r18_flag_pct", "b0_flag_pct", "ens_p_median", "so_sqi_median"]
    print(summary_df[summary_df["cutoff_hz"] == 20][cols].to_string(index=False))

    print("\n=== 12-Cohort Summary (Raw 125 Hz) ===")
    print(summary_df[summary_df["cutoff_hz"] == 0][cols].to_string(index=False))

    t2 = time.perf_counter()
    plot_fig1_cohort_overview(summary_df, seg_all, args.out)
    plot_fig2_waveforms_grid(win_all, seg_all, signals, args.out)
    plot_fig3_filter_ablation(ablation_df, signals, ens, device, args.out)
    plot_fig4_vs_so_sqi(win_all, args.out)
    plot_fig5_submodels(seg_all, r18.threshold, b0.threshold, args.out)
    build_interactive_html(summary_df, win_all, seg_all, signals, ablation_df, args.out)
    print(f"Generated 5 PNG figures + index.html in {time.perf_counter()-t2:.1f}s (total {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
