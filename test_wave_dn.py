"""Regression tests for model inversion, event timing and stream boundaries."""

import numpy as np
import pytest
from scipy.signal import bilinear, butter, lfilter, lsim, sosfilt, sosfilt_zi

from wave_dn import Config, Detector


def forward_case(fs, beats=12):
    """Prescribed LV flow and an independent continuous RC pressure simulator."""
    time = np.arange(fs * beats) / fs
    phase = time % 1
    flow = np.interp(phase, [0, .08, .22, .30, .34, .38, 1],
                     [0, 450, 210, 0, -40, 0, 0])
    # Pw = Rp/(1+s*Rp*C) * q. State variable of lsim's canonical form
    # equals Pw*C, hence the 75 mmHg initial reservoir pressure below.
    _, pw, _ = lsim(([1 / 1.99], [1, 1 / 1.99]), U=flow, T=time, X0=75 * 1.99)
    return pw + .061 * flow


@pytest.mark.parametrize("fs", [100, 250, 360])
def test_negative_valley_and_prediction_against_prescribed_flow(fs):
    p = forward_case(fs)
    model = Detector(Config(fs, gain=0))
    trace = model.process(p)
    dn = [e for e in trace.events if e.kind == "dn" and e.sample >= 4 * fs]
    predictions = {e.beat: e for e in trace.events if e.kind == "prediction"}
    assert len(dn) == 8
    for cycle, evt in enumerate(dn, 4):
        pred = predictions[evt.beat]
        assert .22 < pred.emitted_sample / fs - cycle < .34
        # Known source flow valley is at .34 s. Causal filtering shifts it.
        assert 0 <= evt.sample / fs - (cycle + .34) < .045
        assert pred.sample == pred.emitted_sample < evt.sample < evt.emitted_sample
        assert trace.flow[evt.sample] < 0


def test_inverse_matches_independent_tustin_filter_with_absolute_pressure():
    fs, z, c, rp = 250, .061, 1.99, 1.3
    p = forward_case(fs, beats=3)
    trace = Detector(Config(fs, initial_rp=rp, gain=0)).process(p)
    sos = butter(3, 15, fs=fs, output="sos")
    filtered, _ = sosfilt(sos, p, zi=sosfilt_zi(sos)*p[0])
    b, a = bilinear([c, 1/rp], [z*c, 1+z/rp], fs)
    ref, _ = lfilter(b, a, filtered[1:], zi=[b[1]*filtered[0]])
    np.testing.assert_allclose(trace.flow, np.r_[0., ref], rtol=1e-9, atol=1e-8)


def test_chunks_prefixes_and_gaps():
    fs = 250
    p = forward_case(fs, 6)
    p[426:439] = np.nan
    block = Detector(Config(fs))
    expected = block.process(p)
    end_events = block.finish()
    stream = Detector(Config(fs))
    all_events, flows = [], []
    for part in np.array_split(p, [1, 111, 141, 430, 439, 782, 1011]):
        result = stream.process(part)
        flows.extend(result.flow)
        all_events.extend(result.events)
        assert all(e.emitted_sample < stream.sample_count for e in result.events)
    np.testing.assert_allclose(flows, expected.flow, equal_nan=True)
    assert all_events + stream.finish() == expected.events + end_events
    for end in [35, 64, 86, 439, 1024]:
        prefix = Detector(Config(fs)).process(p[:end])
        assert prefix.events == [e for e in expected.events if e.emitted_sample < end]
    fresh = Detector(Config(fs)).process(p[439:])
    np.testing.assert_allclose(expected.flow[439:], fresh.flow)
    live = Detector(Config(fs))
    assert [e for pressure in p for e in live.step(pressure)] == expected.events


def test_external_cycles_and_missing_beat():
    fs = 250
    p = forward_case(fs, 8)
    mask = np.zeros(len(p), dtype=bool)
    mask[::fs] = True
    mask[4*fs] = False
    cfg = Config(fs, external_cycles=True, gate="relative")
    model = Detector(cfg)
    markers = model.process(p, mask).events
    gate_times = [e.emitted_sample // fs for e in markers if e.kind == "upstroke"]
    assert gate_times == [0, 1, 2, 3, 5, 6, 7]
    assert Detector(cfg).process(p).events == []
    with pytest.raises(ValueError):
        Detector(cfg).process(p[:1], [np.nan])


@pytest.mark.parametrize("fraction", [0, .2, .4])
def test_emitted_threshold_really_crossed(fraction):
    fs = 250
    result = Detector(Config(fs, gain=0, fraction=fraction)).process(forward_case(fs))
    starts = {e.beat: e.sample for e in result.events if e.kind == "upstroke"}
    hits = [e for e in result.events if e.kind == "prediction"]
    assert len(hits) >= 10
    for hit in hits:
        i = hit.sample
        peak = result.flow[starts[hit.beat]:i+1].max()
        assert result.flow[i-1] > fraction*peak >= result.flow[i]


def test_flat_gapped_signal_and_truncation():
    model = Detector(Config(250))
    assert model.process([]).events == []
    assert model.process([np.nan, 80., 80., np.inf]).events == []
    p = forward_case(250)[:60]
    model = Detector(Config(250))
    assert any(e.kind == "upstroke" for e in model.process(p).events)
    assert model.finish()[0].reason == "end_of_record"
    assert model.finish() == []
    with pytest.raises(ValueError):
        model.process([90])
    model = Detector(Config(250))
    model.process(p)
    assert model.process([np.nan]).events[0].reason == "signal_gap"


def test_legacy_212_length_and_missing_values(tmp_path):
    import wfdb
    from detect_dn import wfdb_input

    data = np.array([[-2048, 17], [-512, -2048], [128, -1], [2047, 512], [0, 0]])
    wfdb.wrsamp("legacy", 250, ["mmHg", "mmHg"], ["A", "B"], d_signal=data,
                fmt=["212", "212"], adc_gain=[12, 9], baseline=[-3, 31],
                write_dir=str(tmp_path))
    path = tmp_path / "legacy.hea"
    header = path.read_text()
    def extract(name):
        _, chunks = wfdb_input(path, name, 1, 5, block=2)
        return np.concatenate([part for part, _ in chunks])
    expected = [extract(c) for c in ("A", "B")]
    head, tail = header.split("\n", 1)
    words = head.split()
    words[3] = "0"
    path.write_text(" ".join(words) + "\n" + tail)
    for i, name in enumerate(("A", "B")):
        np.testing.assert_allclose(extract(name), expected[i], equal_nan=True)


def test_csv_command_matches_stream(tmp_path):
    import csv
    from pathlib import Path
    import subprocess
    import sys

    p = forward_case(250, 3)
    cycles = np.zeros(len(p), dtype=int)
    cycles[::250] = 1
    source = tmp_path / "input.csv"
    np.savetxt(source, np.column_stack([p, cycles]), delimiter=",", header="p,start", comments="")
    output = tmp_path / "marks.csv"
    subprocess.run([sys.executable, str(Path(__file__).with_name("detect_dn.py")), str(source),
                    "--channel", "p", "--fs", "250", "--cycle-column", "start",
                    "--events", str(output)], check=True)
    model = Detector(Config(250, external_cycles=True))
    expected = model.process(p, cycles).events + model.finish()
    with output.open() as stream:
        actual = [(r["kind"], int(r["sample"]), int(r["emitted_sample"])) for r in csv.DictReader(stream)]
    assert actual == [(e.kind, e.sample, e.emitted_sample) for e in expected]


def test_invalid_csv_preserves_existing_results(tmp_path):
    from pathlib import Path
    import subprocess
    import sys

    source = tmp_path / "input.csv"
    source.write_text("pressure_mmhg\n80\nbad\n", encoding="utf-8")
    events, trace = tmp_path / "events.csv", tmp_path / "trace.csv"
    for path in (events, trace):
        path.write_text("previous run\n", encoding="utf-8")
    run = subprocess.run([sys.executable, str(Path(__file__).with_name("detect_dn.py")), str(source),
                          "--fs", "250", "--events", str(events), "--trace", str(trace)],
                         capture_output=True)
    assert run.returncode != 0
    assert all(path.read_text(encoding="utf-8") == "previous run\n" for path in (events, trace))
    assert not list(tmp_path.glob("*.tmp"))
