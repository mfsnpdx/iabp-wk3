import numpy as np
import pytest
from dn_visibility import assess_notch


def test_does_not_invent_a_trough_on_a_shoulder_or_missing_trace():
    shoulder = np.interp(np.arange(501), [0,90,140,185,500], [120,97,92,92,75])
    for x in (shoulder, np.full(501,85.), np.full(501,np.nan)):
        result = assess_notch(x,x,500,0,len(x),len(x))
        assert result["grade"]=="unresolved" and np.isnan(result["candidate"])


def test_input_scale_and_offset_preserve_a_resolved_bottom():
    x = np.interp(np.arange(501),[0,95,140,500],[120,72,86,68])
    for gain,offset in ((1,0),(.001,0),(4,130)):
        raw = gain*x+offset
        result = assess_notch(raw,raw,500,0,len(raw),len(raw))
        assert result["grade"]=="clear"
        assert result["low"] <= result["candidate"] <= result["high"]
        assert abs(result["candidate"]-95) <= 2


def test_rejects_invalid_time_base():
    with pytest.raises(ValueError):
        assess_notch(np.ones(80),np.ones(80),np.nan,0,80,80)
