"""Replay framed IABP recordings through the local PythonWeb assisted endpoints."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_pythonweb import pairs_within_rr, pressure_input
from replay_mgh import save_rows
from wave_dn import Config, Detector


FIELDS = ("FIR_Blood_P", "QD_START", "BALLOON_INFLATED_STATE", "BALLOON_DEFLATED_STATE",
          "ABP_MAX", "ABP_MIN", "QD_Ratio")


def load_capture(parser, source, channels):
    layout = parser.inspect_bin(source, full_validate=True)
    if layout.to_dict()["validation_ok"] is not True:
        raise ValueError(f"Failed frame validation: {source}")
    # This workbook uses signed pressure x128. Read raw words through the
    # parser because its general physical export does not implement x128.
    if "1/128 mmHg" not in channels[0].note:
        raise ValueError("Expected a protocol explicitly declaring W84 at 1/128 mmHg")
    raw = np.asarray([values for _, values in parser.iter_channel_rows(
        source, layout, channels, 0, layout.frame_count, physical=False)], dtype=np.int32)
    pressure = raw[:, 0].astype(float) / 128
    pump, inflated, deflated = raw[:, 1:4].T
    if not np.all(pump == 1):
        raise ValueError("This replay expects a continuously enabled pump")
    if not (np.isin(inflated, [0, 1]).all() and np.array_equal(deflated, 1-inflated)):
        raise ValueError("Balloon-state words must be binary and complementary")
    # Index 0 carries the initial level, not an observed edge.
    inflation = np.flatnonzero(np.diff(inflated) == 1) + 1
    deflation = np.flatnonzero(np.diff(deflated) == 1) + 1
    if not (inflation.size and deflation.size):
        raise ValueError("Missing observed inflation or deflation edge")
    return layout, pressure, inflation, deflation, raw


def overlay(ax, title, p, fs, inflation, deflation, dn_iem, dn_wk, initial_level, recorded=None):
    end = min(len(p), int(8*fs))
    t = np.arange(end)/fs
    if recorded is not None:
        ax.plot(t, recorded[:end], color="#959da2", lw=1.3, label="Recorded")
    ax.plot(t, p[:end], color="#12665a", lw=1, label="Detector input")
    for events, color, name in [(inflation, "#26965c", "Inflation"), (deflation, "#8651a3", "Deflation")]:
        for i, sample in enumerate(events[events < end]):
            ax.axvline(sample/fs, lw=1.15, color=color, ls="--", label=name if i == 0 else None)
    for events, style, size, color, label in [(dn_iem, "o", 59, "#12638b", "PythonWeb DN"),
                                               (dn_wk, "^", 26, "#c65d16", "WK DN")]:
        points = np.asarray([i for i in events if i < end], dtype=int)
        ax.scatter(t[points], p[points], s=size, marker=style, facecolors="none" if style=="o" else color,
                   edgecolors=color, label=label, zorder=4)
    ax.set(title=f"{title} | 0-8 s | initial inflated state = {initial_level}", ylabel="mmHg", xlim=(0, 8))


def post(client, endpoint, payload):
    response = client.post(endpoint, data=payload, content_type="application/json")
    if response.status_code != 200:
        raise RuntimeError(f"{endpoint} HTTP {response.status_code}: {response.content[:500]!r}")
    data = response.json()
    if data["status"] != "success":
        raise RuntimeError(f"{endpoint} returned {data}")
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("captures", type=Path)
    cli.add_argument("--protocol", required=True, type=Path)
    cli.add_argument("--parser", required=True, type=Path, help="directory containing iabp_bin.py")
    cli.add_argument("--pythonweb", required=True, type=Path)
    cli.add_argument("--input-lowpass", type=float, default=0, help="causal input low-pass (Hz), 0 bypasses")
    cli.add_argument("--out", default=Path("validation/assisted"), type=Path)
    args = cli.parse_args()
    disputed = {f"iabp_frame_20260904_{t}.bin" for t in ("111614","112258","112408","112701")}
    if disputed.intersection(f.name for f in args.captures.glob("*.bin")):
        cli.error("These September 4 captures have disputed timing. Use replay_wk_research.py for W84-only replay.")
    sys.path[:0] = [str(args.parser.resolve()), str(args.pythonweb.resolve())]
    import iabp_bin
    os.environ["DJANGO_SETTINGS_MODULE"] = "my_django_server.settings"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import django
    from django.test import Client
    from django.urls import resolve
    django.setup()
    for endpoint in ("/abp_detect", "/timing_detect"):
        if Path(resolve(endpoint).func.__wrapped__.__code__.co_filename).resolve() != (args.pythonweb / "my_django_server/views.py").resolve():
            raise ValueError(f"Unexpected Django view source for {endpoint}")
    client = Client()
    fields = iabp_bin.load_channels(args.protocol)
    channels = [iabp_bin.resolve_channel(name, fields) for name in FIELDS]
    sources = sorted(args.captures.glob("*.bin"))
    if not sources:
        raise ValueError("No BIN captures found")
    args.out.mkdir(parents=True, exist_ok=True)
    fig, panels = plt.subplots(len(sources), 1, figsize=(11, 2.15*len(sources)), layout="constrained", squeeze=False)
    summary, points, timing_rows, responses = [], [], [], {}
    for source, ax in zip(sources, panels[:, 0]):
        layout, recorded, inflation, deflation, raw = load_capture(iabp_bin, source, channels)
        fs = layout.sample_rate_hz
        pressure = pressure_input(recorded, fs, args.input_lowpass)
        payload = dict(signal=pressure.tolist(), fs=fs, InflationPoints=inflation.tolist(),
                       DeflationPoints=deflation.tolist())
        abp = post(client, "/abp_detect", payload)
        timing = post(client, "/timing_detect", payload)
        if not abp["flag_bump"]:
            raise ValueError("Backend did not enter the marked assisted branch")
        wk = Detector(Config(fs)).process(pressure)
        wk_dn = [e.sample for e in wk.events if e.kind == "dn"]
        iem_dn = abp["dn_indices"]
        pairs = pairs_within_rr(iem_dn, wk_dn, fs)
        record = source.stem
        if args.input_lowpass:
            np.savez_compressed(args.out / (record + ".npz"), fs_hz=fs,
                                recorded_mmhg=recorded, filtered_mmhg=pressure,
                                inflation_samples=inflation, deflation_samples=deflation)
        responses[record] = dict(InflationPoints=inflation.tolist(), DeflationPoints=deflation.tolist(),
                                 abp_detect=abp, timing_detect=timing, pairs=pairs)
        for kind, samples in (("inflation", inflation), ("deflation", deflation), ("iem_dn", iem_dn),
                              ("wk_dn", wk_dn), ("wk_prediction", [e.emitted_sample for e in wk.events if e.kind=="prediction"])):
            for k in samples:
                points.append(dict(record=record, kind=kind, sample=int(k), time_s=k/fs, pressure_mmhg=pressure[k],
                                   recorded_mmhg=recorded[k]))
        timing_rows.extend(dict(record=record, **r) for r in timing["lresponse"])
        summary.append(dict(record=record, frames=layout.frame_count, fs_hz=fs, seconds=layout.duration_seconds,
                            header_offset=layout.data_offset, validated_frames=layout.checked_frames,
                            bad_frame_heads=layout.bad_frame_heads, bad_frame_tails=layout.bad_frame_tails,
                            trailing_bytes=layout.trailing_bytes, pump_on_frames=int((raw[:, 1] == 1).sum()),
                            initial_inflated=int(raw[0, 2]), qd_ratio_raw=" ".join(map(str, np.unique(raw[:, 6]))),
                            input_lowpass_hz=args.input_lowpass, pressure_min=pressure.min(), pressure_max=pressure.max(),
                            recorded_min=recorded.min(), recorded_max=recorded.max(),
                            rms_input_minus_recorded=float(np.sqrt(np.mean((pressure-recorded)**2))),
                            stats_min=raw[:, 5].min(), stats_max=raw[:, 4].max(),
                            inflation=len(inflation), deflation=len(deflation), sys=len(abp["sys_indices"]),
                            dia=len(abp["dia_indices"]), iem_dn=len(iem_dn), wk_dn=len(wk_dn), paired_50ms=len(pairs),
                            timing_ratio=timing["assist_ratio"], timing_beats=timing["total_beats"],
                            timing_assessed=len(timing["lresponse"])))
        overlay(ax, record.split("_")[-1], pressure, fs, inflation, deflation, iem_dn, wk_dn, raw[0,2],
                recorded if args.input_lowpass else None)
    panels[0, 0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.54), ncol=5, fontsize=9)
    panels[-1, 0].set_xlabel("Seconds from recording start")
    fig.savefig(args.out / "pressure_and_balloon.png", dpi=145)
    plt.close(fig)
    for name, data in (("summary", summary), ("events", points), ("timing", timing_rows)):
        save_rows(args.out / (name + ".csv"), data)
    provenance = dict(protocol=str(args.protocol.resolve()), protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
                      parser=str(Path(iabp_bin.__file__).resolve()), pythonweb=str(args.pythonweb.resolve()),
                      fs_basis="one protocol frame per millisecond", input_lowpass_hz=args.input_lowpass,
                      channels=[c.to_dict() for c in channels],
                      sources={name:hashlib.sha256((args.pythonweb / name).read_bytes()).hexdigest()
                               for name in ["my_django_server/views.py","my_django_server/abp_model.py",
                                            "my_django_server/timing_model.py","timing_judge.py"]})
    (args.out / "responses.json").write_text(json.dumps(dict(provenance=provenance, records=responses),
                                                        ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
