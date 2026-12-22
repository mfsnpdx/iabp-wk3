"""Preselect windows without using the output of any pressure detector."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import os

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import find_peaks

from detect_dn import wfdb_input
from replay_mgh import BEAT_SYMBOLS
from replay_wk_research import read_pressure_words

ROOT = Path(__file__).resolve().parent
DB = Path(os.getenv("PRESSURE_DB", "E:/心电数据库原始版本"))
PUBLIC = DB / "01_公开标准心电数据库"
OUT = ROOT / "validation/pressure_bench"
PARSER = Path(os.getenv("IABP_PARSER", str(Path.home()/".codex/skills/iabp-bin-parser/scripts")))
PROTOCOL = Path(os.getenv("IABP_PROTOCOL",
    "E:/IABP-UI_V2.0/MVVM修改/sdk/v7.0.14/docs/V2.1_202609_IABP报文协议.xlsx"))
N = 6400


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mgh():
    folder = PUBLIC/"MGHMF_Waveform_Database_v1.0.0"
    plan = pd.read_csv(PUBLIC/"MGH_IABP_Subset_16/figures/by_patient/plot-windows.csv")
    for path in sorted(folder.glob("mgh*.hea")):
        record = path.stem
        special = plan[plan.record == record]
        group = "mgh_general" if special.empty else "mgh_iabp"
        channel = "Pressure 3" if record == "mgh043" else "ART"
        base = dict(record=record, group=group, channel=channel)
        try:
            h = wfdb.rdheader(str(path.with_suffix("")))
        except ValueError as e:
            yield dict(base, reason=str(e)), None
            continue
        if h.sig_name.count(channel) != 1 or h.units[h.sig_name.index(channel)].lower() != "mmhg":
            yield dict(base, reason="no_unique_calibrated_channel"), None
            continue
        fs = h.fs
        count = round(fs*6.4)
        length = h.sig_len or path.with_suffix(".dat").stat().st_size // (3*h.n_sig//2)
        ann = wfdb.rdann(str(path.with_suffix("")), "ari")
        r = np.unique([s for s,k in zip(ann.sample, ann.symbol) if k in BEAT_SYMBOLS])
        # Precedence: documented OFF, available curated windows, then distributed samples.
        windows = []
        if record == "mgh043":
            windows += [(int((22*60+10)*fs)+i*count, "off_043") for i in range(6)]
        for start in special.start_min:
            windows.append((round(start*60*fs), "mgh_focus"))
        number = 12 if special.empty else 30
        windows += [(round(length*i/(number+1)), group) for i in range(1,number+1)]
        covered = []
        for start, name in windows:
            meta = dict(base, group=name, fs=fs, start=start, window_id=f"{record}_{start}")
            end = start + count
            if end > length or any(start < high and end > low for low,high in covered):
                yield dict(meta, reason="overlap_or_short"), None
                continue
            covered.append((start,end))
            _, blocks = wfdb_input(path, channel, start, end)
            pressure = np.concatenate([p for p,_ in blocks])
            beats = np.rint((r[(r>=start)&(r<end)]-start)*1000/fs).astype(int)
            yield dict(meta, beats=beats.tolist()), pressure


def assisted(out):
    folder = DB/"02_IABP设备与模拟器原始帧_BIN/02_辅助数据_assisted_data"
    if sha(PROTOCOL) != "369eac81b320079221ba05a5631606245995bc6a750b54b977af352b8eae76eb":
        raise ValueError("Unexpected W84 workbook")
    audit = dict(workbook=str(PROTOCOL), workbook_sha256=sha(PROTOCOL),
                 parser_sha256=sha(PARSER/"iabp_bin.py"), channel="W84/128", files=[])
    for name,(p,fs) in read_pressure_words(folder, PARSER, PROTOCOL).items():
        assert fs == 1000
        # read_pressure_words requires full structural validation and explicitly scales raw W84.
        audit["files"].append(dict(record=name, source_sha256=sha(folder/(name+".bin")),
            validated_frames=len(p), unused_tail=len(p)%N, low=p.min(), high=p.max()))
        for start in range(0,len(p)-N+1,N):
            yield dict(record=name, group="w84", window_id=f"{name}_{start}", fs=fs,
                       start=start, channel="W84"), p[start:start+N]
    (out/"w84.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding="utf8")


def review():
    # Previously frozen, non-expert visual ranges. Never use these to set detector parameters.
    for row in pd.read_csv(ROOT/"dn_visibility_review.csv").itertuples():
        with np.load(ROOT/f"author_sources/vitaldb-abp/{row.caseid}.npz") as data:
            fs = int(data["fs"])
            assert fs == 500
            x = data["pressure"][(300,600).index(row.offset_s),:3200]
        yield dict(group="review", record=str(row.caseid), window_id=f"review_{row.item}",
                   fs=fs, start=0, channel="ART", item=row.item), x


def simulation():
    """Ten equally spaced original model beats/subject; periodic extension, score once."""
    archive = ROOT/"author_sources/WPINN/data/simulated_2E_PDP.zip"
    if sha(archive) != "d7726b934d62102ac72f827bfa8fcf8ad4e346496b453c849e858dec0bc49ed5":
        raise ValueError("Unexpected simulation source")
    with ZipFile(archive) as z:
        frame = pd.read_pickle(z.open("simulated_2E_PDP.pkl"))
    for s,row in frame.iterrows():
        for j in np.linspace(0,len(row.x_time)-1,10,dtype=int):
            t, q, p = row.x_time[j], row.x_flow[j], row.y_BP[j]
            mins = find_peaks(-q)[0]
            k = mins[(mins > q.argmax()) & (q[mins]<0)][0]
            period = round(t[-1]*1000)
            ref = 2600 + round(t[k]*1000)
            x = np.interp((np.arange(N)-2600)%period, t*1000, p)
            yield dict(group="sim_2e",record=str(s),window_id=f"sim_{s}_{j}",fs=1000,start=0,
                channel="y_BP", ref=ref, period=period), x


def external(out):
    records = pd.read_csv(out/"external.csv", dtype=str, keep_default_na=False)
    with np.load(out/"external.npz") as d:
        for r in records.to_dict("records"):
            if r["reason"]:
                yield r, None
            else:
                r["fs"] = float(r["fs"])
                yield r, d[r["window_id"]]


def save_windows(items, out, name):
    rows, rejected, signals = [], [], {}
    for info, x in items:
        if x is None or not np.isfinite(x).all():
            info.setdefault("reason","nonfinite")
            rejected.append(info)
            continue
        key, fs = info["window_id"], info["fs"]
        assert key not in signals and x.ndim==1 and len(x)==round(6.4*fs) and fs<=1000
        # Only upsample, no extra averaging or ringing. The last fractional sample holds.
        y = np.interp(np.arange(N)*fs/1000,np.arange(len(x)),x)
        codes = np.rint(y*128).astype("<i4")
        lo,hi = np.percentile(y,[5,95])
        info.update(beats=" ".join(map(str,info.get("beats",[]))), q05=lo,q95=hi,
                    usable=int(20<=lo<hi<=250 and hi-lo>=10),
                    input_sha256=hashlib.sha256(codes.tobytes()).hexdigest())
        signals[key] = codes
        rows.append(info)
    pd.DataFrame(rejected).to_csv(out/(name+"_excluded.csv"),index=False,encoding="utf-8-sig")
    df = pd.DataFrame(rows)
    df.to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig")
    np.savez_compressed(out/(name+".npz"),**signals)
    print(df.groupby("group").agg({"record":"nunique","window_id":"size","usable":"sum"}))
    if rejected:
        print(pd.DataFrame(rejected).groupby(["group","reason"]).size())


if __name__=="__main__":
    import argparse
    from itertools import chain
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external",action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.external:
        save_windows(external(OUT),OUT,"extra")
    else:
        save_windows(chain(mgh(),assisted(OUT),review(),simulation()),OUT,"core")
