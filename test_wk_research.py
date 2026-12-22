"""Regression checks for causal state, the reservoir model and excluded timing data."""
import io
from zipfile import ZipFile

import numpy as np
import pytest

from pw_offline import offline_three_beats, pw_window
from replay_wk_research import assisted_windows
from test_wave_dn import forward_case
from wave_dn import Config, Detector
from wk_research import Aorta, ResearchDetector, endpoint_pressure


@pytest.mark.parametrize("options",[
    {"resistance":"end_match"}, {"resistance":"fixed"}, {"resistance":"feedback"},
    {"aorta":Aorta(66,"M")}, {"aorta":Aorta(63,"F"),"pressure_impedance":True}])
def test_prefix_and_chunk_equivalence(options):
    p = forward_case(250,8)
    p[790:803] = np.nan
    cfg=Config(250)
    model=ResearchDetector(cfg,**options)
    trace=model.process(p)
    stream=ResearchDetector(cfg,**options)
    blocks=[stream.process(b) for b in np.split(p,[37,290,797,804,1041])]
    np.testing.assert_allclose(np.concatenate([b.flow for b in blocks]),trace.flow,equal_nan=True)
    assert [e for b in blocks for e in b.events]==trace.events
    for n in (198,789,1088):
        assert ResearchDetector(cfg,**options).process(p[:n]).events==[e for e in trace.events if e.emitted_sample<n]
    if options=={"resistance":"feedback"}:
        assert trace.events==Detector(cfg).process(p).events
    if options=={"resistance":"end_match"}:
        assert any(e.kind=="rp_updated" for e in trace.events)
        assert all(trace.resistance[e.sample+1]>0 for e in trace.events if e.kind=="rp_updated")


def test_endpoint_against_samplewise_forward():
    flow=np.array([0,170,300,120,5,-20.])
    for rp in (.2,1.,3.):
        c,fs=1.99,250
        w=89
        full=np.r_[flow,np.zeros(86)]
        for q0,q in zip(full,full[1:]):
            w=(w+(q0+q-w/rp)/(2*fs*c))/(1+1/(2*fs*c*rp))
        assert endpoint_pressure(rp,c,fs,89,flow,86)==pytest.approx(w)


def test_nonlinear_reservoir_conserves_volume():
    aorta=Aorta(61,"F")
    fs=250
    tr=ResearchDetector(Config(fs),aorta=aorta,pressure_impedance=True).process(forward_case(fs,4))
    z=np.array([aorta.impedance(p) for p in tr.filtered_pressure])
    w=tr.filtered_pressure-tr.flow*z
    storage=np.array([aorta.volume(v) for v in w])
    net=tr.flow-w/tr.resistance
    np.testing.assert_allclose(np.diff(storage)*fs,.5*(net[1:]+net[:-1]),atol=2e-8)


def test_pump_input_with_entire_timing_channel_removed(tmp_path):
    # A valid replay with neither hardware event array nor either PythonWeb response.
    path=tmp_path/"no_timing.zip"
    buf=io.BytesIO()
    np.savez(buf,fs_hz=1000,recorded_mmhg=np.arange(20),filtered_mmhg=np.arange(20))
    with ZipFile(path,"w") as z:
        z.writestr("WK3/validation/assisted_lp20/demo.npz",buf.getvalue())
        for name in ("assisted","assisted_lp20"):
            z.writestr(f"WK3/validation/{name}/events.csv",
                       "record,kind,sample\ndemo,wk_dn,5\ndemo,wk_prediction,3\n")
    with ZipFile(path) as z:
        cases=list(assisted_windows(z))
    assert len(cases)==2 and all(w.legacy_dn is None and w.archived_dn==[5] for w in cases)
    assert all(w.cycles.size==0 and w.aorta is None for w in cases)


def test_offline_rule_and_abstention():
    assert pw_window(0,100,500,250,1000)==(200,400)
    assert pw_window(0,100,500,125,1000) is None
    r=offline_three_beats(np.full(751,100),250,[0,250,500,750])
    assert r["available"] is None and r["last_foot"]==750 and r["constrained_dn"] is None
    assert r["reason"]=="missing_or_flat_pressure"
    x=np.full(760,100)
    assert offline_three_beats(x,250,[0,250,500,750],confirmation=758)["available"]==758
    with pytest.raises(ValueError):
        offline_three_beats(x,250,[0,250,500,750],confirmation=748)


def test_minimum_spacing_uses_only_confirmed_pressure_feet():
    fs=250
    t=np.arange(4*fs)/fs
    p=90+25*np.sin(2*np.pi*4*t)
    baseline=ResearchDetector(Config(fs)).process(p)
    detector=ResearchDetector(Config(fs),min_cycle_s=1/3)
    experiment=detector.process(p)
    feet=np.array([e.sample for e in experiment.events if e.kind=="upstroke"])
    assert 3<len(feet)<sum(e.kind=="upstroke" for e in baseline.events)
    assert (np.diff(feet)>=fs/3).all()
    assert any(e.kind=="suppressed_upstroke" for e in experiment.events)
    live=ResearchDetector(Config(fs),min_cycle_s=1/3)
    assert [e for v in p for e in live.step(v)]==experiment.events


def test_closed_loop_flow_exchange_and_integration():
    from scipy.integrate import solve_ivp
    from pw_closed_loop import _rates, closed_loop_trace

    # At the midpoint of the added pulse its flow is A. Arterial storage
    # receives exactly the volume rate withdrawn from the ventricle.
    params=(300.,310.,.46,.24,.26,.529,.40,.12)
    quiet=np.array(_rates(*params,0.,5300.))
    pulsed=np.array(_rates(*params,70.,5300.))
    np.testing.assert_allclose((pulsed-quiet)*[.26,1],[70.,-70.])
    fs=200.
    ticks=np.array([0,128,244,405])
    p,v,stable,_=closed_loop_trace(ticks,fs,.36,.26,.529,.66,.15,70.)
    assert stable
    # Use a separate adaptive integrator from the same starting state on
    # three unequal periods, without resetting the state at inner boundaries.
    state=[p[0],v[0]]
    for l,r in zip(ticks,ticks[1:]):
        time=np.arange(r-l+1)/fs
        period=time[-1]
        ref=solve_ivp(lambda t,y:_rates(y[0],y[1],t,.36*period,.26,.529,
                                        .66*period,.15,70.,5300.),
                      (0.,period),state,t_eval=time,method="DOP853",
                      max_step=.001,atol=1e-9,rtol=1e-9)
        assert ref.success
        np.testing.assert_allclose([p[l:r+1],v[l:r+1]],ref.y,rtol=0.,atol=.08)
        state=ref.y[:,-1]


def test_closed_loop_preserves_abstention_and_availability():
    from pw_closed_loop import closed_loop_three_beats

    ticks=[0,125,272,404]
    record=forward_case(200,4)
    row,_,_=closed_loop_three_beats(record,200,ticks,416)
    assert row["available"]==416 and row["last_foot"]==404
    assert row["raw_dn"] is None and row["fit_dn"] is None
    assert row["reason"]=="stage1_worse_than_constant" and row["stage1_rmse"]>=row["flat_rmse"]
    later=record.copy()
    later[405:]=np.nan
    assert closed_loop_three_beats(later,200,ticks,416)[0]==row
    with pytest.raises(ValueError):
        closed_loop_three_beats(record,200,ticks,403)


def test_closed_loop_does_not_add_notch_to_ejection_only_trace():
    from pw_closed_loop import closed_loop_trace, closed_loop_three_beats

    ticks=np.array([0,128,244,405])
    p,_,stable,_=closed_loop_trace(ticks,200.,.36,.26,.529,.66,.15,0.)
    assert stable
    row,_,_=closed_loop_three_beats(np.r_[p,p[-1]],200.,ticks,406)
    assert row["reason"]=="no_gain_over_ejection_only"
    assert row["fit_dn"] is None and row["raw_dn"] is None


def test_research_cli_default_and_opt_in(tmp_path, monkeypatch):
    import detect_dn
    p=forward_case(100,4)
    source=tmp_path/"pressure.csv"
    np.savetxt(source,p,header="pressure_mmhg",comments="")
    for flags, model in [([],Detector(Config(100))),
                         (["--min-cycle-ms","333.3","--wall","compliance","--age","66","--sex","M"],
                          ResearchDetector(Config(100),min_cycle_s=.3333,aorta=Aorta(66,"M")))]:
        output=tmp_path/"events.csv"
        monkeypatch.setattr("sys.argv",["detect_dn",str(source),"--fs","100","--events",str(output),*flags])
        detect_dn.main()
        import csv
        with output.open(encoding="utf8") as f:
            marked=[(r["kind"],int(r["sample"]),int(r["emitted_sample"])) for r in csv.DictReader(f)]
        observed=model.process(p).events+model.finish()
        assert marked==[(e.kind,e.sample,e.emitted_sample) for e in observed]
