"""Independent offline implementation of the Physiowise three-compartment circuit.

Model choices not fixed by the paper are listed in README. No patient-specific
parameter is estimated outside the three pressure beats passed to this function.
"""
import math

import numpy as np
from numba import njit
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from pw_offline import first_trough, pw_window


@njit
def _rates(pex, vlv, phase, duration, cs, rs, onset, width, amplitude, volume, rpa=.529):
    # Ursino Table 2 left heart; Saffarpour Fig. 5 and Eqs. (1)-(5).
    activation = math.sin(math.pi*phase/duration)**2 if 0 <= phase < duration else 0.
    isometric = activation*2.95*(vlv-16.77) + (1-activation)*1.5*math.expm1(.014*vlv)
    pla = (volume-cs*pex-vlv)/19.23
    viscous = max(3.75e-4*isometric,1e-8)
    ejection = max((isometric-pex)/viscous,0.)
    filling = max((pla-(isometric-viscous*ejection))/.0025,0.)
    backflow = 0.
    if onset < phase < onset+width:
        backflow = amplitude*math.sin(math.pi*(phase-onset)/width)**2
    # Series-resistor closure from Fig. 5: pressure drop across BOTH resistors.
    peripheral = (pex-pla)/(rs+rpa)
    return (ejection+backflow-peripheral)/cs, filling-ejection-backflow


@njit
def closed_loop_trace(ticks, fs, systolic_fraction, cs, rs, onset_fraction, width, amplitude,
                      volume=5300., warmup_limit=12, max_step=.0005, rpa=.529):
    """Fixed-step midpoint integration; iterate entire three-beat input to a periodic start."""
    total=int(ticks[-1])+1
    p=np.empty(total)
    v=np.empty(total)
    pex, vlv = 30., 225.
    dt=1/fs
    divisions=math.ceil(dt/max_step)
    h=dt/divisions
    stable=False
    for iteration in range(warmup_limit+1):
        p_start,v_start=pex,vlv
        ib=0
        for i in range(total):
            p[i],v[i]=pex,vlv
            if i==total-1:
                break
            if ib<2 and i==ticks[ib+1]:
                ib+=1
            period=(ticks[ib+1]-ticks[ib])*dt
            for j in range(divisions):
                phase=(i-ticks[ib])*dt+j*h
                dp,dv=_rates(pex,vlv,phase,systolic_fraction*period,cs,rs,
                             onset_fraction*period,width,amplitude,volume,rpa)
                dp,dv=_rates(pex+h*.5*dp,vlv+h*.5*dv,phase+h*.5,systolic_fraction*period,cs,rs,
                             onset_fraction*period,width,amplitude,volume,rpa)
                pex+=h*dp
                vlv+=h*dv
                if not (0<vlv<volume and math.isfinite(pex)):
                    p[:]=np.nan
                    v[:]=np.nan
                    return p,v,False,iteration+1
        # Engineering steady-state convergence tolerances, in mmHg and mL.
        if abs(pex-p_start)<.05 and abs(vlv-v_start)<.05:
            stable=True
            break
    return p,v,stable,iteration+1


def closed_loop_three_beats(x, fs, feet, confirmation, *, paper_weights=False):
    """Offline PW experiment. Retain failures, pressure support and earliest availability."""
    x=np.asarray(x,dtype=float)
    feet=np.asarray(feet)
    if (x.ndim!=1 or not np.isfinite(fs) or fs<=30 or feet.shape!=(4,) or feet.dtype.kind not in "iu"
            or np.any(np.diff(feet.astype(np.int64))<4) or feet[0]<0 or feet[-1]>=len(x)):
        raise ValueError("four valid native pressure feet are required")
    start=int(feet[0])
    ticks=feet.astype(np.int64)-start
    if not isinstance(confirmation,(int,np.integer)) or not feet[-1]<=confirmation<len(x):
        raise ValueError("fourth-foot confirmation must be present inside input")
    raw=np.asarray(x[start:feet[-1]+1],dtype=float)
    row=dict(foot=int(feet[1]),end=int(feet[2]),last_foot=int(feet[3]),available=int(confirmation),
             fit_dn=None,raw_dn=None)
    if not np.isfinite(raw).all() or np.ptp(raw)<1e-8:
        return dict(row,reason="missing_or_flat_pressure"),raw,None
    size=min(max(5,2*int(.015*fs)+1),(len(raw)-1)//2*2+1)
    y=savgol_filter(raw,size,3)
    # Cap the data-term sampling rate at about 100 Hz (the paper's dataset);
    # the model itself still runs on the native time grid.
    stride=max(1,round(fs/100))
    ix=np.unique(np.r_[np.arange(0,len(y),stride),ticks])
    peaks=[int(l+np.argmax(y[l:r])) for l,r in zip(ticks,ticks[1:])]
    w=np.ones(len(ix))
    for k in [*ticks,*peaks]:
        w[np.abs(ix-k)<=.010*fs]=5
    reference=y[ix]
    def simulate(first,second):
        fraction,cs,series_resistance,volume=first
        # Only the sum of the two series resistances is identifiable in this
        # closure. Equal halves minimize their equal Table 1 prior penalties.
        return closed_loop_trace(ticks,fs,fraction,cs,series_resistance/2,
                                 *second,volume=volume,rpa=series_resistance/2)

    base=np.array([.36,.26,1.058,5300.])
    # With series resistors only their sum is observable. Profiling independent
    # quadratic penalties for Rsa and Rpa gives sigma_sum = hypot(sigma1,sigma2).
    stage1_scale = ([.25/.1,.5/.1,math.hypot(.5/.1,.5/10),500/10]
                    if paper_weights else [.25,.5,math.sqrt(2)*.5,500.])
    data_scale = 1. if paper_weights else np.sqrt(len(ix))
    def residual(values,second,weights,prior,scale):
        p,_,stable,_=simulate(values,second)
        if not stable:
            return np.full(len(ix)+len(values),1e5)
        return np.r_[weights*(p[ix]-reference)/data_scale, (values-prior)/scale]

    zero=(2/3,.15,0.)
    stage1=least_squares(lambda u: residual(u,zero,w,base,stage1_scale),base,
                         bounds=([.1,.10,.20,3800.],[.85,1.76,4.058,6800.]),max_nfev=35)
    p1,_,stable,it=simulate(stage1.x,zero)
    row.update(stage1_ok=bool(stage1.success and stable),stage1_warmup_passes=it,
               stage1_periodic=bool(stable),stage1_optimizer_status=int(stage1.status),
               systolic_fraction=stage1.x[0],Csa_stage1=stage1.x[1],
               series_resistance=stage1.x[2],Vt_ml=stage1.x[3])
    rmse=lambda a:float(np.sqrt(np.mean((a-y)**2)))
    if not row["stage1_ok"]:
        return dict(row,reason="stage1_solver_or_convergence"),y,p1
    row.update(stage1_rmse=rmse(p1),flat_rmse=rmse(np.full(len(y),y.mean())),
               stage1_min=float(p1.min()),stage1_max=float(p1.max()),
               observed_min=float(y.min()),observed_max=float(y.max()))
    # Abstain if even a constant measurement mean explains the signal better
    # than the fitted systolic circuit. Never align its mean to the measurement.
    if row["stage1_rmse"]>=row["flat_rmse"]:
        return dict(row,reason="stage1_worse_than_constant"),y,p1
    first=stage1.x.copy()
    first[1]/=2  # Eq. (11)
    init=np.array([2/3,.15,70.])  # Eq. (10)
    def second_residual(u):
        p,_,ok,_=simulate(first,u)
        if not ok:
            return np.full(len(ix)+3,1e5)
        # Table 1 sigma_T=0.1 s. Tu is represented as a fraction of a cycle.
        scale = ([.01/np.mean(np.diff(ticks)/fs),.01,1.] if paper_weights else [.2,.1,70])
        return np.r_[(p[ix]-reference)/data_scale,(u-init)/scale]
    stage2=least_squares(second_residual,init,bounds=([.05,.015,0],[.95,.35,350]),max_nfev=35)
    fit,_,ok,it=simulate(first,stage2.x)
    null,_,null_ok,_=simulate(first,zero)
    row.update(stage2_ok=bool(stage2.success and ok and null_ok),stage2_warmup_passes=it,
               stage2_periodic=bool(ok),stage2_zero_pulse_periodic=bool(null_ok),
               stage2_optimizer_status=int(stage2.status))
    if not row["stage2_ok"]:
        return dict(row,reason="stage2_solver_or_convergence"),y,fit
    row.update(stage2_rmse=rmse(fit),zero_pulse_rmse=rmse(null),Tu_fraction=stage2.x[0],
               Td_seconds=stage2.x[1],A_ml_s=stage2.x[2])
    if row["stage2_rmse"]>=min(row["flat_rmse"],row["zero_pulse_rmse"]):
        return dict(row,reason="no_resolved_backflow"),y,fit
    # Halving Csa changes the waveform even if the added flow is zero.
    # Require improvement over the original ejection-only fit as well.
    if row["stage2_rmse"]>=row["stage1_rmse"]:
        return dict(row,reason="no_gain_over_ejection_only"),y,fit
    left,right=ticks[1:3]
    window=pw_window(left,peaks[1],right,left+stage2.x[0]*(right-left),fs)
    if window is None:
        return dict(row,reason="window_override_condition_failed"),y,fit
    estimate=first_trough(fit,*window)
    if estimate is None:
        return dict(row,reason="no_model_trough_in_window"),y,fit
    row["fit_dn"]=start+estimate
    measured=first_trough(y,*window)
    if measured is not None:
        row["raw_dn"]=start+measured
    return dict(row,reason="observed_trough" if measured is not None else "model_only_trough"),y,fit
