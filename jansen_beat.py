"""Beat-complete nonlinear WKflow reconstruction based on Jansen et al. §2.2."""
import math

import numpy as np
from numba import njit
from scipy.optimize import brentq
from scipy.signal import find_peaks


@njit
def reservoir_step(previous, net_forcing, slope, fs, params):
    # Solve 2 fs [V(w)-V(previous)] + slope*w = net_forcing.
    area, center, width = params
    scale = 2*fs*60*area/math.pi
    phi = math.atan((previous-center)/width)
    target = net_forcing/slope
    lo, hi = min(previous,target), max(previous,target)
    w = previous
    for _ in range(80):
        u = (w-center)/width
        error = scale*(math.atan(u)-phi) + slope*w-net_forcing
        if abs(error) < 1e-9:
            return w
        if error < 0:
            lo = w
        else:
            hi = w
        new = w - error/(scale/(width*(1+u*u))+slope)
        w = new if lo < new < hi else (lo+hi)/2
    raise ValueError("nonlinear reservoir failed to converge")


@njit
def inverse(pressure, impedance, rp, fs, params):
    flow = np.zeros(len(pressure))
    w = pressure[0]  # zero inflow at the accepted foot
    for i in range(1,len(flow)):
        previous_net = flow[i-1]-w/rp
        w = reservoir_step(w,previous_net+pressure[i]/impedance[i],
                           1/impedance[i]+1/rp,fs,params)
        flow[i] = (pressure[i]-w)/impedance[i]
    return flow


@njit
def forward(flow, initial_w, rp, fs, params):
    reservoir = np.empty(len(flow))
    reservoir[0] = initial_w
    for i in range(1,len(flow)):
        w = reservoir[i-1]
        reservoir[i] = reservoir_step(w,flow[i-1]+flow[i]-w/rp,1/rp,fs,params)
    return reservoir


def first_valley(q, upstroke_peak):
    # Restrict the peak to the primary pressure rise to avoid balloon/late peaks.
    peak = int(np.argmax(q[:upstroke_peak+1]))
    valleys = find_peaks(-q)[0]
    after = valleys[valleys>peak]
    if peak==0 or q[peak]<=0 or not len(after):
        return None
    return int(after[0])


def beat(pressure, fs, aorta, previous_rp, upstroke_peak):
    p = np.asarray(pressure,dtype=float)
    if len(p)<4 or not 0<upstroke_peak<len(p) or not np.isfinite(p).all():
        return {"status":"invalid_beat"}, {}
    params = aorta.parameters
    z = np.array([aorta.impedance(value) for value in p])
    q0 = inverse(p,z,previous_rp,fs,params)
    first = first_valley(q0,upstroke_peak)
    if first is None:
        return {"status":"no_provisional_minimum"}, {}
    prescribed = q0.copy()
    prescribed[first+1:] = 0
    def endpoint(rp):
        return forward(prescribed,p[0],rp,fs,params)[-1]-p[-1]
    lo,hi = .05,10.
    if endpoint(lo)*endpoint(hi)>0:
        return {"status":"endpoint_outside_bracket","provisional_index":first}, {}
    rp = brentq(endpoint,lo,hi)
    q = inverse(p,z,rp,fs,params)
    dn = first_valley(q,upstroke_peak)
    if dn is None:
        return {"status":"no_final_minimum","rp":rp}, {}
    w = forward(prescribed,p[0],rp,fs,params)
    reconstructed = w.copy()
    for i in range(1,first+1):
        # Recover inlet pressure at the same local impedance convention as the inverse.
        def residual(value):
            return value-w[i]-aorta.impedance(value)*prescribed[i]
        extent = max(100,abs(p[i]-w[i])+1)
        for _ in range(12):
            if residual(w[i]-extent)*residual(w[i]+extent)<=0:
                break
            extent *= 2
        reconstructed[i] = brentq(residual,w[i]-extent,w[i]+extent)
    sv = np.sum((q[:dn]+q[1:dn+1])/(2*fs))
    hr = 60*fs/(len(p)-1)
    row = dict(status="ok",provisional_index=first,dn_index=dn,rp=rp,sv_ml=sv,
               hr_bpm=hr,co_l_min=sv*hr/1000,endpoint_error_mmhg=w[-1]-p[-1])
    return row, dict(provisional_flow=q0,final_flow=q,prescribed_flow=prescribed,
                     no_augmentation_pressure=reconstructed)
