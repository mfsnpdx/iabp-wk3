import numpy as np
import pytest

from bench_pressure_score import align_rebounds, assess, references
from wk3_experiments import CandidateWK3, ReboundWK3
from wk_research import ResearchDetector
from wave_dn import Config


def test_duplicates_and_adjacent_intervals():
    result = dict(dn=[100,120,400],emitted=[105,122,401])
    a = assess(result,100,400,115,0)
    assert (a["multi"],a["hit20"],a["only20"],a["error"],a["confirmation"]) == (1,1,0,5,7)
    assert assess(result,400,600,450,0)["only50"] == 1
    assert assess(result,400,600,451,0)["only50"] == 0
    b = assess(result,600,700,625,0)
    assert (b["n"],b["zero"],b["hit50"]) == (0,1,0)
    assert assess(result,400,600,420,20)["only0"] == 1


def test_pn_without_partner_on_edge():
    r = dict(group="pn",beats="30 530 1030",notches="2 195 712 1250")
    refs = list(references(None,r,None))
    assert [(a,b,ref) for _,a,b,ref,_,_ in refs]==[(30,530,195),(530,1030,712)]


def test_display_alignment_never_advances_confirmation():
    original = dict(dn=[542,910],rebounds=[542],emitted=[568,911])
    shifted = align_rebounds(original)
    assert shifted["dn"]==[521,910] and original["dn"]==[542,910]
    assert shifted["emitted"] == original["emitted"]
    with pytest.raises(ValueError):
        align_rebounds(dict(dn=[12],rebounds=[12]))


def pressure(period):
    phase = np.arange(6400)%period/period
    return np.interp(phase,[0,.15,.30,.40,1],[80,120,100,105,80])


@pytest.mark.parametrize("create",[
    lambda:CandidateWK3(1000,elevated_foot=True),
    lambda:CandidateWK3(1000,allow_positive=True),
    lambda:ReboundWK3(1000),
    lambda:ReboundWK3(1000,fast=True)])
def test_causal_blocks_and_gaps(create):
    p = np.r_[pressure(750),np.nan,pressure(300)]
    d = create()
    tr = d.process(p)
    expected = tr.events+d.finish()
    d = create()
    actual = [e for block in np.array_split(p,137) for e in d.process(block).events]
    assert actual+d.finish() == expected
    assert all(e.sample<=e.emitted_sample for e in expected)
    for cut in (480,2720,6410,7310):
        assert create().process(p[:cut]).events == [e for e in expected if e.emitted_sample<cut]
    after = [(e.kind,e.sample-6401,e.emitted_sample-6401) for e in tr.events if e.sample>=6401]
    assert after == [(e.kind,e.sample,e.emitted_sample) for e in create().process(p[6401:]).events]


def test_rebound_and_fast_rescue():
    p = pressure(300)
    base = ResearchDetector(Config(1000),min_cycle_s=1/3,resistance="fixed")
    baseline = base.process(p).events
    improved = ReboundWK3(1000,fast=True).process(p).events
    assert sum(e.kind=="upstroke" for e in improved)>sum(e.kind=="upstroke" for e in baseline)
    assert any(e.reason=="rebound" and e.emitted_sample>e.sample for e in improved)
    assert len({e.beat for e in improved if e.kind=="dn"})==sum(e.kind=="dn" for e in improved)
