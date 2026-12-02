"""Three-beat offline DN ablation using Physiowise's pulse and search-window rules.

The pressure generator here is an explicit reduced RC alternative to the paper's
closed-loop heart. Amplitudes describe pressure forcing, not measured blood flow.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks, lfilter, savgol_filter


def pw_window(onset, peak, end, backflow_start, fs):
    """Physiowise equations 12–14; bounds are native, inclusive sample indices."""
    margin = .05*fs
    if peak+margin < backflow_start < peak+.75*(end-peak):
        return (int(np.ceil(max(backflow_start-margin, peak+margin))),
                int(np.floor(min(backflow_start+.15*fs, end-1))))
    return None


def first_trough(wave, lower, upper):
    if upper < lower:
        return None
    troughs = find_peaks(-wave)[0]
    found = troughs[(troughs >= lower) & (troughs <= upper)]
    return int(found[0]) if found.size else None


def pulse(elapsed, duration):
    phase = np.clip(elapsed/duration, 0, 1)
    return np.where((phase>0) & (phase<1), np.sin(np.pi*phase)**2, 0.0)


def offline_three_beats(pressure, fs, feet, *, confirmation=None):
    """Return all three offline candidates for the middle beat, including abstentions.

    Four measured pressure feet delimit exactly three complete cycles. All samples
    up to the fourth foot are required. For detected feet pass the fourth foot's
    actual confirmation sample. With no confirmation, availability is unknown.
    """
    x = np.asarray(pressure, dtype=float)
    feet = np.asarray(feet)
    if (x.ndim != 1 or fs <= 30 or feet.shape != (4,) or feet.dtype.kind not in "iu"
            or feet[0] < 0 or feet[-1] >= len(x) or np.any(np.diff(feet)<4)):
        raise ValueError("expected four ordered pressure feet on one native sample axis")
    if confirmation is not None and (not isinstance(confirmation,(int,np.integer))
                                     or not feet[-1]<=confirmation<len(x)):
        raise ValueError("fourth-foot confirmation must be present inside input")
    start = int(feet[0])
    boundaries = feet-start
    left, right = map(int,boundaries[1:3])
    recorded = x[start:feet[-1]+1]
    row = dict(foot=int(feet[1]), end=int(feet[2]), last_foot=int(feet[-1]),
               available=int(confirmation) if confirmation is not None else None, raw_dn=None,
               enhanced_dn=None, constrained_dn=None, raw_supported_dn=None)
    if not np.isfinite(recorded).all() or np.ptp(recorded)<1e-8:
        return dict(row, reason="missing_or_flat_pressure")
    size = max(5,2*int(.015*fs)+1)
    size = min(size, (len(recorded)-1)//2*2+1)
    y = savgol_filter(recorded, size, 3)
    periods = np.diff(boundaries)/fs
    time = np.arange(len(y))
    cycle = np.searchsorted(boundaries[1:],time,side="right").clip(0,2)
    t = (time-boundaries[cycle])/fs
    peaks = [int(l+np.argmax(y[l:r])) for l,r in zip(boundaries[:-1],boundaries[1:])]
    peak = peaks[1]
    lo, hi = int(np.ceil(peak+.05*fs)), right-1
    raw = first_trough(y,lo,hi)
    row["raw_dn"] = start+raw if raw is not None else None
    if lo >= hi:
        return dict(row, reason="no_postpeak_window")

    # Shared time constant, asymptote, ejection duration/fraction and amplitude.
    # Exact RC transition for constant forcing within a sampling interval.
    def forward(params, flow_term=0):
        tau, baseline, duration_fraction, strength = params
        pole = np.exp(-1/(fs*tau))
        source = baseline+tau*(strength*pulse(t, duration_fraction*periods[cycle]) + flow_term)
        out, _ = lfilter([1-pole],[1,-pole],source[1:],zi=[pole*y[0]])
        return np.r_[y[0],out]

    weights = np.ones(len(y))
    for k in [*boundaries,*peaks]:
        weights[np.abs(time-k)<=.010*fs] = 5
    span = np.ptp(y)
    amp = max(10., 4*span/np.median(periods))
    phase1 = least_squares(lambda v: weights*(forward(v)-y),
                           [.8,float(y.min()),.36,amp],
                           bounds=([.05,y.min()-2*span,.10,0],
                                   [8,y.max(),.85,10*amp]),max_nfev=60)
    if not phase1.success:
        return dict(row,reason="stage1_did_not_converge")
    null = forward(phase1.x)
    def augmented(v):
        onset, duration, strength = v
        forcing = strength * pulse(t-onset*periods[cycle],duration)
        return forward(phase1.x,forcing)
    phase2 = least_squares(lambda v: augmented(v)-y, [2/3,.15,amp/4],
                           bounds=([.10,.015,0],[.95,.35,10*amp]),max_nfev=60)
    if not phase2.success:
        return dict(row,reason="stage2_did_not_converge")
    model = augmented(phase2.x)
    rmse = lambda r: float(np.sqrt(np.mean(r*r)))
    row.update(null_rmse=rmse(null-y), augmented_rmse=rmse(model-y),
               onset_fraction=phase2.x[0], pulse_duration_s=phase2.x[1])
    if row["augmented_rmse"] >= row["null_rmse"]:
        return dict(row,reason="no_improvement_over_zero_pulse")
    enhanced = first_trough(model,lo,hi)
    if enhanced is not None:
        row["enhanced_dn"] = start+enhanced
    onset = left+phase2.x[0]*(right-left)
    window = pw_window(left,peak,right,onset,fs)
    if window is None:
        return dict(row,reason="window_override_condition_failed")
    candidate = first_trough(model,*window)
    measured = first_trough(y,*window)
    row.update(window_start=start+window[0],window_end=start+window[1])
    if candidate is None:
        return dict(row,reason="no_model_trough_in_window")
    row["constrained_dn"] = start+candidate
    if measured is not None:
        row["raw_supported_dn"] = start+measured
    return dict(row,reason="observed_trough" if measured is not None else "model_only_trough")
