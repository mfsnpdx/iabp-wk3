"""Replay a local uniformly sampled pressure CSV or WFDB record."""

import argparse
import csv
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from wave_dn import Config, Detector


@contextmanager
def csv_output(path):
    """Replace a completed result only after input processing succeeds."""
    tmp = NamedTemporaryFile(mode="w", dir=path.parent, prefix="." + path.name + ".",
                             suffix=".tmp", encoding="utf-8", newline="", delete=False)
    staged = Path(tmp.name)
    try:
        with tmp:
            yield csv.writer(tmp)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def wfdb_input(path, channel, start=0, stop=None, block=65536):
    import wfdb

    record = str(path.with_suffix("") if path.suffix in (".hea", ".dat") else path)
    header = wfdb.rdheader(record)
    matches = [i for i, name in enumerate(header.sig_name) if name == channel]
    if len(matches) != 1:
        raise ValueError(f"expected one channel {channel!r}, available: {header.sig_name}")
    col = matches[0]
    if header.units[col].strip().lower() != "mmhg":
        raise ValueError(f"pressure must be in mmHg, found {header.units[col]!r}")
    length = header.sig_len
    if not length:
        # MGH061 has an explicit zero length. Its packed 212 data file is complete.
        if (set(header.fmt) != {"212"} or len(set(header.file_name)) != 1
                or header.n_sig % 2 or any((x or 1) != 1 for x in header.samps_per_frame)
                or any(header.skew) or any(header.byte_offset)):
            raise ValueError("unknown record length: only aligned, single-file 212 is supported")
        dat = Path(record).parent / header.file_name[col]
        frame_bytes = 3 * header.n_sig // 2
        length, remainder = divmod(dat.stat().st_size, frame_bytes)
        if remainder:
            raise ValueError("incomplete final WFDB 212 frame")
    stop = length if stop is None else stop
    if not 0 <= start < stop <= length or block <= 0:
        raise ValueError(f"invalid block or sample interval [{start}, {stop}) for {length} samples")

    def chunks():
        if not header.sig_len:
            with dat.open("rb") as stream:
                stream.seek(start * frame_bytes)
                for first in range(start, stop, block):
                    count = min(stop-first, block)
                    frames = np.frombuffer(stream.read(count*frame_bytes), dtype=np.uint8).reshape(count, frame_bytes)
                    low, mid, high = frames[:, (col//2)*3:(col//2)*3+3].astype(np.int16).T
                    bits = low | ((mid & 15) << 8) if col % 2 == 0 else high | ((mid >> 4) << 8)
                    digital = (bits ^ 2048) - 2048
                    pressure = (digital.astype(float) - header.baseline[col]) / header.adc_gain[col]
                    pressure[digital == -2048] = np.nan
                    yield pressure, None
            return
        for first in range(start, stop, block):
            segment = wfdb.rdrecord(record, sampfrom=first, sampto=min(first + block, stop),
                                    channels=[col], physical=True)
            yield segment.p_signal[:, 0], None

    return header.fs, chunks()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV or WFDB record/header")
    parser.add_argument("--fs", type=float, help="CSV sampling frequency in Hz")
    parser.add_argument("--channel", help="CSV column (default pressure_mmhg) or WFDB signal (default ART)")
    parser.add_argument("--cycle-column", help="CSV 0/1 native cycle openings, on their real availability sample")
    parser.add_argument("--fraction", type=float, default=0.20)
    parser.add_argument("--gate", choices=("absolute", "relative"), default="absolute")
    parser.add_argument("--min-cycle-ms", type=float, default=0, help="minimum separation of accepted pressure feet")
    parser.add_argument("--model", choices=("wk3","wk2-fixed"), default="wk3")
    parser.add_argument("--resistance", choices=("feedback","fixed","end_match"))
    parser.add_argument("--wall", choices=("linear","compliance","compliance-impedance"), default="linear")
    parser.add_argument("--age", type=float, help="documented age for the pressure-area model")
    parser.add_argument("--sex", choices=("M","F"), help="documented pressure-area coefficient group")
    parser.add_argument("--events", type=Path, required=True, help="output event CSV")
    parser.add_argument("--trace", type=Path, help="optional per-sample trace CSV")
    args = parser.parse_args()
    protected = {args.input.resolve()}
    is_csv = args.input.suffix.lower() == ".csv"
    if not is_csv:
        protected.update(args.input.with_suffix(ext).resolve() for ext in (".hea", ".dat"))
    outputs = [p.resolve() for p in (args.events, args.trace) if p is not None]
    if protected.intersection(outputs) or len(set(outputs)) != len(outputs):
        parser.error("input, event and trace paths must be distinct")
    if is_csv:
        if args.fs is None:
            parser.error("CSV input requires --fs")
        fs = args.fs
        column = args.channel or "pressure_mmhg"
        cols = [column] if not args.cycle_column else [column, args.cycle_column]
        frames = pd.read_csv(args.input, usecols=cols, chunksize=65536, skip_blank_lines=False)
        chunks = ((frame[column].to_numpy(dtype=float),
                   frame[args.cycle_column].to_numpy() if args.cycle_column else None)
                  for frame in frames)
    else:
        if args.fs is not None or args.cycle_column:
            parser.error("WFDB input uses the header rate and pressure-only gating")
        fs, chunks = wfdb_input(args.input, args.channel or "ART")
    cfg = Config(fs, fraction=args.fraction, gate=args.gate,external_cycles=bool(args.cycle_column))
    if args.wall=="linear" and (args.age is not None or args.sex is not None):
        parser.error("--age and --sex apply only to a pressure-dependent wall")
    if args.wall!="linear" and (args.age is None or args.sex is None):
        parser.error("a pressure-dependent wall requires --age and --sex")
    if args.model=="wk2-fixed":
        if args.resistance not in (None,"fixed") or args.wall!="linear":
            parser.error("wk2-fixed uses fixed resistance and linear compliance")
        from wk_research import TwoElementControl
        detector = TwoElementControl(cfg,min_cycle_s=args.min_cycle_ms/1000)
    elif args.min_cycle_ms or args.resistance not in (None,"feedback") or args.wall!="linear":
        from wk_research import Aorta, ResearchDetector
        try:
            detector = ResearchDetector(cfg, resistance=args.resistance or "feedback", min_cycle_s=args.min_cycle_ms/1000,
                                        aorta=Aorta(args.age,args.sex) if args.wall!="linear" else None,
                                        pressure_impedance=args.wall=="compliance-impedance")
        except ValueError as exc:
            parser.error(str(exc))
    else:
        detector = Detector(cfg)
    with ExitStack() as stack:
        events = stack.enter_context(csv_output(args.events))
        events.writerow(["kind", "beat", "sample", "emitted_sample", "feature_s", "emitted_s", "reason"])
        def write_events(rows):
            events.writerows((e.kind, e.beat, e.sample, e.emitted_sample, e.sample / fs,
                              e.emitted_sample / fs, e.reason) for e in rows)

        trace = stack.enter_context(csv_output(args.trace)) if args.trace else None
        if trace:
            trace.writerow(["sample", "pressure_mmhg", "filtered_mmhg", "model_flow_ml_s", "rp_mmhg_s_ml"])
        for pressure, cycles in chunks:
            offset = detector.sample_count
            result = detector.process(pressure, cycles)
            write_events(result.events)
            if trace:
                trace.writerows(zip(range(offset, detector.sample_count), pressure,
                                    result.filtered_pressure, result.flow, result.resistance))
        write_events(detector.finish())


if __name__ == "__main__":
    main()
