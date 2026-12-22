"""Extract the 2025-02-27 synthetic pressure/PN benchmark from the local archive.

PN marks the clean template peak and post-peak trough, inferred from the
fixed phases, paired RT stream and the measured pressure on both sides of
each mark. This is a simulated waveform reference, not a valve measurement.
All positions use the original 1000 Hz sample clock, without phase fitting.
"""
import json
import struct

import numpy as np

from bench_pressure_data import DB, N, OUT, save_windows, sha


FOLDER = DB / "04_工程测试与算法对比数据/测试2025-02-27_梯度与随机心率"
RECORDS = (
    ("hr20", "HR20", 20),
    ("hr80", ".", 80),
    ("hr200", "HR200", 200),
    ("gradual", "HR_jianbian", None),
    ("random", "HR_suiji", None),
)


def read_pairs(path):
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    indices = np.asarray(obj[path.stem])
    if indices.ndim != 1 or indices.dtype.kind not in "iu" or np.any(np.diff(indices) <= 0):
        raise ValueError(f"Bad landmark order in {path}")
    return indices.reshape(-1, 2)


def read_pressure(path, constant):
    if constant:
        # Headerless interleaved ECG + pressure. Verify calibration and rate
        # against the fixed periods and pressure landmarks below.
        return np.memmap(path, dtype="<f8", mode="r").reshape(-1, 2)[:, 1]
    # E:/00-测试-IABP/MATLAB/generate_file/generate_h20_file.m lines 2-15,
    # shujuchuli.m lines 25-26: code = 200 + pressure / 270 * 2000.
    with path.open("rb") as f:
        fs, count, zero, channels, padding = struct.unpack("<HIHB11s", f.read(20))
    if (fs, zero, channels, padding) != (1000, 2048, 9, bytes(11)):
        raise ValueError(f"Unexpected H20 header in {path}")
    raw = np.memmap(path, dtype="<u2", offset=20, mode="r").reshape(count, channels)
    return (raw[:, 8].astype(float) - 200) * (270 / 2000)


def verify_marks(pressure, pn, rt, bpm):
    """Check that the PN template landmarks describe a peak and a trough."""
    if pn.shape != rt.shape or pn.min() < 0 or pn.max() >= len(pressure):
        raise ValueError("Reference length/extent mismatch")
    peak, notch = pn.T
    r, t = rt.T
    if not np.all((r < peak) & (peak < t) & (t < notch)):
        raise ValueError("Expected R, pressure peak, T, pressure notch order")
    if bpm is not None:
        period = 60000 // bpm
        expected = np.arange(len(pn))[:, None] * period + [0.56 * period, 0.70 * period]
        if not np.allclose(pn, expected, atol=1e-6, rtol=0):
            raise ValueError("Fixed-rate PN reference has drifted")
    gap = notch - peak
    delta = np.rint(0.4 * gap).astype(int)
    if (peak - delta).min() < 0 or (notch + delta).max() >= len(pressure):
        raise ValueError("Template audit exceeds recording boundaries")
    summit = pressure[peak] > np.maximum(pressure[peak-delta], pressure[peak+delta])
    valley = pressure[notch] < np.minimum(pressure[notch-delta], pressure[notch+delta])
    median = np.median(pressure[pn], axis=0)
    if not np.all(summit & valley) or not np.allclose(median, [120, 100], atol=1):
        raise ValueError("Pressure calibration or PN morphology mismatch")
    return dict(pairs=len(pn), matched_shape=int(sum(summit & valley)),
                peak_median=float(median[0]), trough_median=float(median[1]),
                peak_to_notch_samples=[int(gap.min()), int(gap.max())])


def windows(audit):
    for name, directory, bpm in RECORDS:
        folder = FOLDER / directory
        src, = folder.glob("*_Src_*.dat")
        pn_file, = folder.glob("*_PN_*.json")
        rt_file, = folder.glob("*_RT_*.json")
        pressure = read_pressure(src, bpm is not None)
        pn, rt = read_pairs(pn_file), read_pairs(rt_file)
        check = verify_marks(pressure, pn, rt, bpm)
        starts = np.rint(np.linspace(0, len(pressure) - N, 100)).astype(int)
        if np.min(np.diff(starts)) < N:
            raise ValueError(f"Insufficient length in {src}")
        audit[name] = dict(**check, samples=len(pressure), fs=1000, bpm=bpm,
                           source_sha256={str(p.relative_to(DB)): sha(p)
                                          for p in (src, pn_file, rt_file)})
        for start in starts:
            end = start + N
            # Keep individual landmarks at both window edges, even if their
            # partner lies in the unselected part of the waveform.
            peaks, notches = [v[np.searchsorted(v, start):np.searchsorted(v, end)] - start
                              for v in pn.T]
            yield dict(record=name, group="pn", fs=1000, start=int(start),
                       window_id=f"pn_{name}_{start}", channel="f64_2" if bpm else "H20_9",
                       beats=peaks.tolist(), notches=" ".join(map(str, notches))), pressure[start:end]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    audit = {}
    save_windows(windows(audit), OUT, "pn")
    (OUT / "pn_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                                       encoding="utf8")
