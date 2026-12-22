"""Audit original vs fixed SQI, preserving raw points and the WK3 research screen separately.

Run after retest_so_sqi.py and retest_sqi_5000.py. The optional --aligned
variant is an experiment and is allowed to change old scores.
"""
import argparse
import json
from hashlib import sha256
import numpy as np
import pandas as pd

from retest_so_sqi import ROOT, DATA, OUT, PARTS
from summarize_sqi_retest import check, load, POINTS


def in_pressure_range(lo, hi):
    """Original engineering screen in bench_pressure_data.py, inputs in mmHg."""
    return (lo >= 20) & (hi <= 250) & (hi-lo >= 10)


def signal_metadata():
    tables = []
    for part in PARTS:
        meta = pd.read_csv(DATA / f"{part}.csv", index_col="window_id",
                           usecols=["window_id", "group", "q05", "q95", "usable"])
        check((in_pressure_range(meta.q05, meta.q95) == meta.usable).all(), "Screen changed")
        with np.load(DATA / f"{part}.npz") as archive:
            stats = []
            for key in meta.index:
                x = archive[key].astype(float) / 128
                lo, hi = np.percentile(x[:5000], [5, 95])
                stats.append([np.ptp(x), np.ptp(x[:5000]), lo, hi])
            meta[["range_mmHg", "range_5000", "q05_5000", "q95_5000"]] = stats
        tables.append(meta)
    return pd.concat(tables, verify_integrity=True).sort_index()


def main(aligned=False):
    out = OUT / "aligned" if aligned else OUT
    audit = json.loads((out / "replay.json").read_text(encoding="utf8"))
    for entry in ("sha256", "source_sha256"):
        for name, digest in audit[entry].items():
            check(sha256((ROOT / name).read_bytes()).hexdigest() == digest, f"Changed: {name}")
    old, new = (load(folder / "so_parity.csv") for folder in (DATA, out))
    check(new.status.eq("paired").all(), "Not all detectors succeeded")
    check(new.rejected_blocks.eq("0").all(), "Check preprocessed pressure range instead")
    meta = signal_metadata()
    check(len(meta) == 5199, "Unexpected cohort")
    expected = pd.read_csv(DATA.parent / "pressure_sqi/all_windows.csv", index_col="window_id").loc[meta.index]
    five = pd.read_csv(out / "5000/windows.csv", index_col="window_id").loc[meta.index]
    checks = {}
    for side, errors in (("native", 170), ("web", 159)):
        score = side + "_sqi"
        for label, frame in [("old", old), ("new", new)]:
            pair = frame.pivot(index="window_id", columns="route", values=score)
            check(pair.legacy.equals(pair.analysis), f"{side} SQI diverged across branches")
            meta[side+"_"+label] = pair.legacy
        lost = meta[side+"_old"].isna()
        check(lost.sum() == errors and meta[side+"_new"].notna().all(), "Recovery count changed")
        if not aligned:
            check((lost | (meta[side+"_old"] == meta[side+"_new"])).all(), "Changed valid SQI")
        for route in ("legacy", "analysis"):
            def subset(frame):
                return frame[frame.route == route].set_index("window_id").loc[meta.index]
            before, after = subset(old), subset(new)
            for col in POINTS:
                name = side+"_"+col
                check((lost | (before[name] == after[name])).all(), f"{route} {name} changed")
            meta[side+"_"+route+"_dn"] = after[side+"_dn"].str.split().str.len()
    if not aligned:
        check((expected.diagnostic_zero_mean == meta.native_new).all(), "Unexpected zero-score handling")
        check((five.old_mean.isna() | (five.old_scores == five.new_scores)).all(), "Changed 5s periods")
    else:
        check((meta.native_new == meta.web_new).all(), "Aligned SQI mismatch")
    check((five.range_mmHg == meta.range_5000).all() and five.new_mean.notna().all(), "5s inputs")
    meta["prior_bad_periods"] = expected.failed_periods
    meta["prior_periods"] = expected.periods
    meta["prior_first_cause"] = expected.first_cause
    meta["five_old"] = five.old_mean
    meta["five_new"] = five.new_mean
    for side in ("native", "web", "five"):
        recovered = meta[side+"_old"].isna()
        mean = meta[side+"_new"]
        span = meta.range_5000 if side == "five" else meta.range_mmHg
        screen = (in_pressure_range(meta.q05_5000, meta.q95_5000) if side == "five"
                  else meta.usable.astype(bool))
        check((mean[span == 0] == 0).all(), "Constant waveform has positive score")
        keep = screen & (mean >= .5)
        meta[side+"_research_screen"] = keep
        stats = dict(recovered=recovered.sum(), recovered_ge05=(recovered & (mean >= .5)).sum(),
                     recovered_screened=(recovered & keep).sum(), flat=(span == 0).sum(),
                     lt1=(span < 1).sum(), lt1_ge05=((span < 1) & (mean >= .5)).sum(),
                     recovered_lt1=(recovered & (span < 1)).sum(),
                     recovered_lt1_ge05=(recovered & (span < 1) & (mean >= .5)).sum())
        if side != "five":
            for route in ("legacy", "analysis"):
                dn = meta[side+"_"+route+"_dn"] > 0
                stats["recovered_"+route+"_dn"] = (recovered & dn).sum()
                stats["recovered_"+route+"_ge05_dn"] = (recovered & dn & (mean >= .5)).sum()
                stats["recovered_"+route+"_screened_dn"] = (recovered & dn & keep).sum()
        checks[side] = {k: int(v) for k, v in stats.items()}
        print(side, checks[side])
    meta.to_csv(out / "window_checks.csv", encoding="utf-8-sig")
    meta[meta.native_old.isna()].to_csv(out / "recovered_170.csv", encoding="utf-8-sig")
    (out / "screens.json").write_text(json.dumps(checks, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", action="store_true")
    main(parser.parse_args().aligned)
