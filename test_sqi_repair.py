"""Focused regressions for the WK3 offline SQI patches.

Local integration tests use the frozen inputs and copies staged by
python -B retest_so_sqi.py --prepare-only. No network, Django, SO or device calls.
"""
import csv
import ctypes as ct
from importlib.util import module_from_spec, spec_from_file_location
import os

import numpy as np
import pytest

from retest_so_sqi import DATA, OUT, PARTS, apply_patch
from verify_sqi_repair import in_pressure_range

SRC = OUT / "src"
DIAG = DATA.parent / "pressure_sqi"


def test_patch_requires_exact_unique_context(tmp_path):
    patch = tmp_path / "test.patch"
    patch.write_bytes(b"--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n start\n-wrong\n+right\n")
    assert apply_patch(b"new\r\nstart\r\nwrong\r\n", patch) == b"new\r\nstart\r\nright\r\n"
    for content in (b"start\nother\n", b"start\nwrong\n"*2):
        with pytest.raises(ValueError):
            apply_patch(content, patch)


def test_review_screen_limits_and_spike():
    assert in_pressure_range(20, 30) and in_pressure_range(240, 250)
    for pair in ((19.99, 110), (80, 250.01), (80, 89.99), (80, 80), (np.nan, 140)):
        assert not in_pressure_range(*pair)
    x = np.full(6400, 82.0)
    x[1234] = 180
    assert not in_pressure_range(*np.percentile(x, [5, 95]))


@pytest.fixture(scope="module")
def sqi():
    source = SRC / "PythonWeb/unified_sqi.py"
    if not source.exists():
        pytest.skip("Local SQI sources not staged")
    spec = spec_from_file_location("wk3_local_sqi", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("peak", [264, 265, 266, 315])
def test_fallback_has_at_least_two_samples(sqi, peak):
    # 70% of 380 = 266. The allowed tails contain 2, 1, 0 and 0 points.
    x = -np.abs(np.arange(380) - peak).astype(float)
    if peak == 264:
        assert sqi.find_dsnp_period(x, 1000)[3] == peak
    else:
        score, features, _, points = sqi.sqi_period(x, 1000)
        assert score == 0 and np.all(points == -1) and not features.any()


@pytest.mark.parametrize("key,start,end", [
    ("pn_hr200_132073", 3413, 3719), ("pn_hr80_264145", 206, 944)])
def test_inverted_peaks_keep_denominator_and_missing_points(sqi, key, start, end):
    if not (DATA / "pn.npz").is_file():
        pytest.skip("Local PN inputs unavailable")
    with np.load(DATA / "pn.npz") as data:
        x = data[key].astype(float)
    assert sqi.find_dsnp_period(x[start:end], 1000) is None
    scores, dia, landmarks, features = sqi.compute_sqi(x)
    i = list(dia).index(start)
    assert dia[i+1] == end and scores[i] == 0 and landmarks[i] == [start] + [-1]*10
    assert len(scores) == len(landmarks) == len(features) == len(dia)-1
    assert 0 < np.mean(scores) < np.mean(np.delete(scores, i))


def test_flat_short_and_left_endpoint(sqi):
    for x in ([], [1], np.zeros(6400), np.full(6400, 12430.0)):
        assert sqi.compute_sqi(x) == ([0.0], [], [], [])
    points = sqi.find_dsnp_period(np.arange(280, dtype=float)[::-1], 1000)
    assert points[3] == 0


def test_merged_boundaries_reject_window(sqi, monkeypatch):
    monkeypatch.setattr(sqi, "find_dia", lambda *_: [30, 50])
    x = np.ones(1200)
    x[50] = 0
    assert sqi.compute_sqi(x) == ([0.0], [], [], [])


@pytest.mark.parametrize("fs", [125, 125.5, 1000])
def test_strict_numerics_and_rate(sqi, fs):
    t = np.arange(int(fs*6.4))/fs
    signal = 80 + 40*np.sin(4*t)**6
    with np.errstate(divide="raise", invalid="raise"):
        scores = sqi.compute_sqi(signal, fs)[0]
        assert len(scores) > 1 and np.isfinite(scores).all()
        assert sqi.compute_sqi(signal, float(fs))[0] == scores


def test_experimental_mean_keeps_convolution_centering():
    path = OUT / "aligned/src/PythonWeb/unified_sqi.py"
    if not path.exists():
        pytest.skip("Optional aligned replay not staged")
    spec = spec_from_file_location("wk3_aligned_sqi", path)
    aligned = module_from_spec(spec)
    spec.loader.exec_module(aligned)
    rng = np.random.default_rng(578)
    for n in (2, 3, 20, 21, 51, 306):
        x = rng.normal(size=n)
        for w in (1, 3, 20, 50):
            reference = np.convolve(np.diff(x), np.ones(w)/w, "same")
            np.testing.assert_allclose(aligned._mean_difference(x, w), reference, atol=1e-14)
    x = rng.normal(size=80)
    x[55] = x[5]
    assert aligned._mean_difference(x, 50)[30] == 0


@pytest.mark.skipif(os.name != "nt", reason="Native probe uses MSVC")
def test_all_original_invalid_periods_native(monkeypatch, tmp_path):
    """Use the actual compiled score path for every originally throwing period."""
    native_dir = SRC / "SO/components/local_algorithm/native"
    source = native_dir / "abp_sqi.cpp"
    if not source.exists() or not (DIAG / "failed_periods.csv").exists():
        pytest.skip("Requires staged sources and local failure diagnosis")
    import bench_so_native as native
    probe = tmp_path / "period_test.cpp"
    probe.write_bytes(source.read_bytes() + br"""
extern "C" __declspec(dllexport) int inspect_period(
        const double* x, int n, int start, int stop) {
    using namespace iabp::local_algorithm::native;
    try {
        const Signal window(x, x+n);
        bool invalid = false;
        const auto bounds = pulseBoundaries(window, false, invalid);
        const auto result = assessAbpQuality(window, false);
        if (invalid || result.scores.size()+1 != bounds.size()) return -1;
        for (size_t i=1; i<bounds.size(); ++i) {
            if (bounds[i-1] != start || bounds[i] != stop) continue;
            if (periodLandmarks(slice(window, start, stop))) return -2;
            return result.scores[i-1] == 0. ? 1 : -3;
        }
        return -4;
    } catch (...) { return -5; }
}
""")
    monkeypatch.setattr(native, "NATIVE", native_dir)
    monkeypatch.setattr(native, "SOURCES", [probe])
    monkeypatch.setattr(native, "HEADERS",
                        [native_dir / "abp_sqi.h", native_dir / "abp_sqi_coefficients.inc"])
    dll = ct.CDLL(str(native._build()))
    inspect = dll.inspect_period
    inspect.argtypes = [np.ctypeslib.ndpointer(np.float64, shape=(6400,), flags="C_CONTIGUOUS"),
                        ct.c_int, ct.c_int, ct.c_int]
    with (DIAG / "failed_periods.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    checked = []
    for part in PARTS:
        with np.load(DATA / (part+".npz")) as data:
            for r in rows:
                key = r["window_id"]
                if key in data:
                    x = data[key].astype(float)
                    status = inspect(x, len(x), int(r["start"]), int(r["stop"]))
                    assert status == 1, (key, r["period"], status)
                    checked.append(key)
    assert len(checked) == len(rows) == 210 and len(set(checked)) == 170
