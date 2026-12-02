import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from jansen_beat import beat, first_valley, forward, inverse
from replay_pw_paper import remove_mayer, vote
from reproduce_tricarico import periodic_rk4
from wk_research import Aorta


def test_nonlinear_inverse_against_continuous_forward():
    fs,rp=500.,1.4
    aorta=Aorta(64,"F")
    area,center,width=aorta.parameters
    t=np.arange(501)/fs
    def inflow(s):
        return 170*np.sin(np.pi*s/.34)**2 if s<.34 else 0.
    def rhs(s,y):
        compliance=60*area/(np.pi*width*(1+((y[0]-center)/width)**2))
        return [(inflow(s)-y[0]/rp)/compliance]
    ref=solve_ivp(rhs,(0,1),[75.],t_eval=t,rtol=1e-11,atol=1e-10,max_step=.001)
    w=ref.y[0]
    q=np.array([inflow(s) for s in t])
    p=np.array([brentq(lambda x:x-wi-aorta.impedance(x)*qi,wi-1,wi+80) for wi,qi in zip(w,q)])
    est=inverse(p,np.array([aorta.impedance(x) for x in p]),rp,fs,aorta.parameters)
    np.testing.assert_allclose(est,q,atol=.015)
    fine_error=np.max(np.abs(forward(q,p[0],rp,fs,aorta.parameters)-w))
    coarse_error=np.max(np.abs(forward(q[::2],p[0],rp,fs/2,aorta.parameters)-w[::2]))
    assert fine_error < .01 and 3.8 < coarse_error/fine_error < 4.2


def test_first_flow_minimum_may_be_positive_and_flat_inputs_abstain():
    assert first_valley(np.array([0,9,20,7,11,15,-3,0]),2)==3
    record,_=beat(np.full(50,80.),250,Aorta(66,"M"),1.,5)
    assert record["status"]=="no_provisional_minimum"


def test_periodic_rk4_matches_transfer_for_sinusoid():
    n=10000
    t=np.arange(n)/n
    alpha,c=.1,.46
    q=1+.4*np.sin(2*np.pi*t)
    z=alpha+(1-alpha)/(1+2j*np.pi*(1-alpha)*c)
    ref=1+.4*(z*np.exp(2j*np.pi*t)).imag
    np.testing.assert_allclose(periodic_rk4(q,alpha,c),ref,atol=2e-8)


def test_mayer_identifies_resolvable_component_and_preserves_mean_level():
    fs=100
    t=np.arange(6001)/fs
    p=85+4*np.sin(2*np.pi*.1*t)+9*np.sin(2*np.pi*t)
    feet=list(range(100,6000,100))
    cleaned,info=remove_mayer(p,fs,feet)
    assert info["reason"]=="removed"
    assert abs(info["frequency_hz"]-.1)<1e-5
    np.testing.assert_allclose(cleaned,85+9*np.sin(2*np.pi*t),atol=.005)
    assert remove_mayer(p[:601],fs,list(range(0,601,100)))[1]["reason"]=="less_than_two_periods"
    assert vote(12,13)==12.5 and vote(12,np.nan)==12 and np.isnan(vote(np.nan,np.nan))
