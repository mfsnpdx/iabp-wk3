"""Retrospective visibility of a post-systolic trough, independent of WK and SQI."""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks


def troughs(signal, peak, stop, fs):
    local = signal[peak:stop+1]
    ix, props = find_peaks(-local, prominence=0, wlen=2*max(1, round(.16*fs))+1)
    valid = ix >= round(.040*fs)
    ix, prominence = ix[valid]+peak, props["prominences"][valid]
    order = np.argsort(-prominence, kind="stable")
    return ix[order], prominence[order]


def assess_notch(raw, smooth, fs, peak, end, cycle_samples):
    """peak/end are native indices; end is exclusive. Selection needs later samples.

    smooth is the filtered recording in native time. cycle_samples is an estimate
    of the full period, not the interval remaining after the systolic peak.
    Scores express margins against engineering criteria, not probabilities.
    """
    raw, smooth = np.asarray(raw, float), np.asarray(smooth, float)
    if (raw.ndim != 1 or raw.shape != smooth.shape or not np.isfinite(fs) or fs <= 0
            or not np.isfinite(cycle_samples) or cycle_samples <= 0 or not 0 <= peak < end <= len(raw)):
        raise ValueError("Invalid waveform, sampling rate or beat boundaries")
    row = dict(grade="unresolved", reason="no_rebound", score=0.0, candidate=np.nan,
               filtered_candidate=np.nan, low=np.nan, high=np.nan, rise_fraction=np.nan,
               snr=np.nan, width_ms=np.nan, shift_ms=np.nan)
    stop = min(end-1, peak+round(.45*fs), peak+int(.60*cycle_samples))
    if stop-peak < max(3, round(.045*fs)) or not np.isfinite(raw[peak:end]).all() or not np.isfinite(smooth[peak:end]).all():
        return dict(row, reason="insufficient_data")
    amp = np.ptp(smooth[peak:stop+1])
    if amp <= np.finfo(float).eps:
        return dict(row, reason="flat")
    ix, prom = troughs(smooth, peak, stop, fs)
    if not len(ix):
        return row
    # A short centred median keeps the input-time valley and limits single-sample spikes.
    source = raw[peak:end]
    native = median_filter(source, size=2*max(1, round(.004*fs))+1, mode="nearest")
    raw_ix, raw_prom = troughs(native, 0, stop-peak, fs)
    residual = source[:stop-peak+1]-native[:stop-peak+1]
    noise = max(float(np.quantile(np.abs(residual), .90)), .01*amp)
    row.update(filtered_candidate=int(ix[0]), rise_fraction=prom[0]/amp, snr=prom[0]/noise)
    if not len(raw_ix) or min(prom[0], raw_prom[0]) < 1.5*noise:
        return dict(row, reason="weak_rebound")
    pos = int(raw_ix[0])
    # Width of the contiguous near-bottom interval in the original time base.
    left = right = pos
    bottom_band = native[pos]+noise
    while left > 0 and native[left-1] <= bottom_band:
        left -= 1
    while right < stop-peak and native[right+1] <= bottom_band:
        right += 1
    width = (right-left+1)/fs
    shift = (ix[0]-peak-pos)/fs
    separated = np.abs(ix-ix[0]) >= .050*fs
    rival = float(max(prom[separated], default=0))
    margins = {
        "weak_relative_rise": min(prom[0],raw_prom[0])/(.05*amp),
        "noise": min(prom[0],raw_prom[0])/(3*noise),
        "broad_bottom": .060/width,
        "time_shift": .025/max(1/fs,abs(shift)),
        "competing_valley": .80*prom[0]/rival if rival > 0 else np.inf,
    }
    reason = min(margins, key=margins.get)
    score = float(margins[reason])
    return dict(row, grade="clear" if score >= 1 else "uncertain",
                reason="resolved" if score >= 1 else reason, score=score,
                candidate=peak+pos, low=peak+left, high=peak+right,
                width_ms=1000*width, shift_ms=1000*shift)
