"""Compare the two SQI replays on frozen windows, without running a detector.

Run with --self-check to validate the original benchmark against itself in
memory. The default run writes only under validation/pressure_sqi_retest.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent / "validation/pressure_bench"
OUT = BASE.with_name("pressure_sqi_retest")
ROUTES = ("legacy", "analysis")
POINTS = ("sys", "dia", "dn", "end")
KEY = ["window_id", "route"]
META = ["part", "group", "record", "window_id"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    check(not df.duplicated(KEY).any(), f"Duplicate route/window in {path}")
    check(set(df.route) == set(ROUTES) and df.window_id.nunique()*2 == len(df),
          f"Missing routes in {path}")
    df = df.sort_values(KEY).reset_index(drop=True)
    for side in ("native", "web"):
        sqi = pd.to_numeric(df[side+"_sqi"])
        ok = (df[side+"_error"] == "") & (df.status != "batch_rejected")
        check((ok == sqi.notna()).all() and np.isfinite(sqi[ok]).all(),
              f"Missing/unexpected SQI in {side} {path}")
        df[side+"_sqi"] = sqi
        for point in POINTS:
            column = side+"_"+point
            check((df.loc[~ok, column] == "").all(), f"Points on error in {column}")
            for row, text in zip(df.window_id, df[column]):
                indices = list(map(int, text.split()))
                check((not indices or (indices[0] >= 0 and indices[-1] < 6400+(point == "end")))
                      and all(a < b for a, b in zip(indices, indices[1:])),
                      f"Bad {column} in {row}")
    paired = df.status == "paired"
    check((paired == (df.native_sqi.notna() & df.web_sqi.notna())).all(),
          f"Inconsistent paired status in {path}")
    same = (df.native_sqi == df.web_sqi)
    marks = pd.DataFrame({k: df["native_"+k] == df["web_"+k] for k in POINTS}).all(axis=1)
    for col, values in (("same_sqi", same), ("same_points", marks)):
        check((df.loc[paired, col].astype(int) == values[paired]).all(), f"Invalid {col} in {path}")
    return df


def groups(frame):
    yield "ALL", frame
    yield from frame.groupby("group")
    for name, sub in frame[frame.group == "pn"].groupby("record"):
        yield "pn:"+name, sub


def comparisons(before, after):
    meta = pd.concat([pd.read_csv(BASE/(p+".csv"), usecols=META[1:]+["usable", "q05", "q95"],
                                  dtype={"record": str}).assign(part=p)
                      for p in before.part.unique()], ignore_index=True)
    frame = before[META+["route", "rejected_blocks"]].merge(
        meta, on=META, how="left", validate="m:1")
    check(frame.usable.notna().all() and len(meta)*2 == len(before), "Manifest mismatch")
    check(frame[KEY].equals(before[KEY]), "Changed row order")
    rows, details, parity = [], [], []
    for version, data in (("old", before), ("new", after)):
        for route, subset in data.groupby("route"):
            for group, g in groups(subset):
                pairs = g[g.status == "paired"]
                diff = (pairs.native_sqi-pairs.web_sqi).abs()
                parity.append(dict(version=version, route=route, group=group, windows=len(g),
                    paired=len(pairs), both_failed=(g.status == "both_failed").sum(),
                    status_mismatch=(g.status == "status_mismatch").sum(),
                    rejected=(g.status == "batch_rejected").sum(),
                    diff_points=(pairs.same_points == "0").sum(),
                    diff_dn=(pairs.native_dn != pairs.web_dn).sum(), diff_sqi=(diff > 0).sum(),
                    diff_ge05=((pairs.native_sqi >= .5) != (pairs.web_sqi >= .5)).sum(),
                    max_abs_sqi_diff=diff.max(), p95_abs_sqi_diff=diff.quantile(.95)))
    for side in ("native", "web"):
        d = frame.copy()
        d["side"] = side
        for v, data in (("old", before), ("new", after)):
            for field in ("error", "sqi", *POINTS):
                d[v+"_"+field] = data[side+"_"+field]
            d[v+"_ok"] = d[v+"_sqi"].notna()
            d[v+"_ge05"] = d[v+"_sqi"] >= .5
            d[v+"_dn_count"] = d[v+"_dn"].str.split().str.len()
        d["recovered"] = ~d.old_ok & d.new_ok
        d["regressed"] = d.old_ok & ~d.new_ok
        d["both_ok"] = d.old_ok & d.new_ok
        d["sqi_delta"] = d.new_sqi-d.old_sqi
        d["cross_up"] = d.both_ok & ~d.old_ge05 & d.new_ge05
        d["cross_down"] = d.both_ok & d.old_ge05 & ~d.new_ge05
        for k in POINTS:
            d[k+"_changed"] = d.both_ok & (d["old_"+k] != d["new_"+k])
        d["points_changed"] = d[[k+"_changed" for k in POINTS]].any(axis=1)
        d["sqi_changed"] = d.both_ok & (d.sqi_delta != 0)
        details.append(d[~d.both_ok | d.sqi_changed | d.points_changed])
        for route, subset in d.groupby("route"):
            for group, g in groups(subset):
                rec = g[g.recovered]
                measures = dict(side=side, route=route, group=group, windows=len(g),
                    old_errors=(~g.old_ok).sum(), new_errors=(~g.new_ok).sum(),
                    residual=(~g.old_ok & ~g.new_ok).sum(), recovered=len(rec),
                    regressed=g.regressed.sum(), both_ok=g.both_ok.sum(),
                    sqi_changed=g.sqi_changed.sum(), max_abs_delta=g.sqi_delta.abs().max(),
                    points_changed=g.points_changed.sum(), cross_up=g.cross_up.sum(),
                    cross_down=g.cross_down.sum(), recovered_ge05=rec.new_ge05.sum(),
                    recovered_zero=(rec.new_sqi == 0).sum(),
                    recovered_dn=(rec.new_dn_count > 0).sum(),
                    recovered_no_dn=(rec.new_dn_count == 0).sum(),
                    recovered_ge05_no_dn=(rec.new_ge05 & (rec.new_dn_count == 0)).sum(),
                    recovered_ge05_failed_screen=(rec.new_ge05 & (rec.usable == 0)).sum(),
                    recovered_failed_screen=(rec.usable == 0).sum())
                for k in POINTS:
                    measures[k+"_changed"] = g[k+"_changed"].sum()
                    if k != "end" or route == "analysis":
                        measures["recovered_no_"+k] = (rec["new_"+k] == "").sum()
                for v in ("old", "new"):
                    ok, high, dn = g[v+"_ok"], g[v+"_ge05"], g[v+"_dn_count"]
                    measures[v+"_ok"] = ok.sum()
                    measures[v+"_ge05"] = high.sum()
                    measures[v+"_dn_windows"] = (dn > 0).sum()
                    measures[v+"_dn_window_pct"] = 100*(dn > 0).mean()
                    measures[v+"_ok_no_dn"] = (ok & (dn == 0)).sum()
                    measures[v+"_ge05_no_dn"] = (high & (dn == 0)).sum()
                    measures[v+"_dn_total"] = dn.sum()
                rows.append(measures)
    return pd.DataFrame(rows), pd.concat(details), pd.DataFrame(parity)


def cycle_changes(before, after):
    # Reuse only the original native reference intervals. A failure retains its
    # denominator, as does any eligible interval with no DN output.
    cols = "group record window_id method kind usable grade a b duration ref n error dist hit50 only50".split()
    c = pd.read_csv(BASE/"cycles.csv.gz", usecols=cols, dtype={"record": str})
    c = c[c.method.isin(ROUTES) & (((c.kind == "pn") & (c.grade == "exact")) |
          ((c.kind == "rr") & (c.usable == 1) & c.duration.between(300, 2000)))].copy()
    c = c.rename(columns={"method": "route"})
    check(((c.b-c.a == c.duration) & (c.a >= 0) & (c.b <= 6400)).all(), "Bad interval")
    pn = c.kind == "pn"
    check(((c.loc[pn, "ref"] > c.loc[pn, "a"]) & (c.loc[pn, "ref"] < c.loc[pn, "b"])).all(),
          "Bad simulated notch reference")
    check(not c.duplicated(KEY+["a", "b"]).any(), "Duplicate cycle")
    check(c.groupby(["window_id", "kind", "a", "b"]).size().eq(2).all(), "Unpaired cycles")
    for version, data in (("old", before), ("new", after)):
        marks = data.set_index(KEY).native_dn.map(lambda s: tuple(map(int, s.split()))).to_dict()
        scoped = [tuple(t for t in marks[(r.window_id, r.route)] if r.a <= t < r.b)
                  for r in c.itertuples()]
        error = pd.Series([min((t-ref for t in pts), key=abs, default=np.nan)
                           if np.isfinite(ref) else np.nan
                           for pts, ref in zip(scoped, c.ref)], index=c.index)
        c[version+"_dn"] = [" ".join(map(str, x)) for x in scoped]
        c[version+"_n"] = list(map(len, scoped))
        c[version+"_error"] = error
        c[version+"_hit50"] = error.abs() <= 50
        c[version+"_only50"] = c[version+"_hit50"] & (c[version+"_n"] == 1)
    check((c.n == c.old_n).all(), "Original per-cycle counts disagree")
    checks = {"error": c.old_error, "dist": c.old_error.abs(),
              "hit50": c.old_hit50, "only50": c.old_only50}
    for k, values in checks.items():
        check(np.array_equal(c.loc[pn, k], values[pn], equal_nan=True), f"Original PN {k} mismatch")
    c.loc[pn, "group"] = c.loc[pn, "record"]
    scores = pd.read_csv(BASE/"scores.csv").set_index(["kind", "group", "method"])
    rows = []
    for (kind, route), subset in c.groupby(["kind", "route"]):
        for group, g in groups(subset):
            row = dict(kind=kind, route=route, group=group, cycles=len(g),
                       windows=g.window_id.nunique(), records=g.record.nunique(),
                       changed=(g.old_dn != g.new_dn).sum())
            for v in ("old", "new"):
                n = g[v+"_n"]
                metric = dict(detections=n.sum(), zero=(n == 0).sum(), one=(n == 1).sum(),
                              multi=(n > 1).sum(), one_pct=100*(n == 1).mean())
                if kind == "pn":
                    errors = g[v+"_error"].dropna()
                    hits = g[v+"_hit50"].sum()
                    metric.update(matched50=hits, only50=g[v+"_only50"].sum(),
                                  only50_pct=100*g[v+"_only50"].mean(),
                                  ppv50=100*hits/n.sum() if n.sum() else np.nan,
                                  error_n=len(errors), bias_ms=errors.median(),
                                  med_abs_ms=errors.abs().median(), p95_abs_ms=errors.abs().quantile(.95))
                if v == "old" and group != "ALL":
                    ref = scores.loc[kind, group, route]
                    for label, value in {**row, **metric}.items():
                        if label in ref.index:
                            check(np.isclose(value, ref[label], atol=.000051, rtol=0, equal_nan=True),
                                  f"Old {kind} {group} {route} {label} mismatch")
                row.update({v+"_"+key: value for key, value in metric.items()})
            metric = "only50_pct" if kind == "pn" else "one_pct"
            row["delta_pp"] = row["new_"+metric] - row["old_"+metric]
            rows.append(row)
    changes = c[c.old_dn != c.new_dn].drop(columns=["n", "error", "dist", "hit50", "only50"])
    for k in ("old_hit50", "new_hit50", "old_only50", "new_only50"):
        changes[k] = changes[k].astype("Int8").where(changes.kind == "pn")
    return pd.DataFrame(rows), changes


def main(self_check):
    original = BASE/"so_parity.csv"
    revised = original if self_check else OUT/"so_parity.csv"
    old, new = load(original), load(revised)
    columns = META+["route", "rejected_blocks"]
    check(old[columns].equals(new[columns]), "Window keys or rejected blocks differ")
    summary, changes, parity = comparisons(old, new)
    cycles, detail = cycle_changes(old, new)
    totals = summary[summary.group == "ALL"]
    print(totals[["side", "route", "windows", "old_errors", "new_errors", "recovered",
                  "regressed", "sqi_changed", "points_changed", "cross_up", "cross_down",
                  "recovered_ge05", "recovered_no_dn"]].to_string(index=False))
    print(cycles[cycles.group == "ALL"][["kind", "route", "cycles", "changed", "old_one",
                                          "new_one", "old_only50", "new_only50",
                                          "delta_pp"]].to_string(index=False))
    if self_check:
        check(detail.empty and not totals[["points_changed", "sqi_changed", "regressed", "recovered"]]
              .to_numpy().any(), "Unexpected differences in self-check")
        print("Original per-cycle counts, errors and denominators verified. No files written.")
        return
    for name, frame in (("sqi_summary", summary), ("sqi_changes", changes),
                        ("parity_summary", parity), ("cycle_summary", cycles),
                        ("cycle_changes", detail)):
        frame.to_csv(OUT/(name+".csv"), index=False, encoding="utf-8-sig", float_format="%.8g")
    inputs = [original, revised, BASE/"cycles.csv.gz", BASE/"scores.csv",
              *(BASE/(p+".csv") for p in old.part.unique())]
    audit = dict(windows=old.window_id.nunique(), route_rows=len(old),
                 cycle_rows_checked=int(cycles.loc[cycles.group == "ALL", "cycles"].sum()),
                 checked="Paired keys, original per-cycle counts, PN distances and scores.csv aggregates",
                 counts="Per route and implementation. ALL and pn: subgroups overlap other rows.",
                 coverage="ok requires no error and finite SQI. ge05 means SQI >= 0.5. Neither certifies DN.",
                 screen="Original usable pressure-range flag. Applied to RR only.",
                 cycles="Native only. Unchanged [a,b) windows. PN delta for only50_pct, RR for one_pct.",
                 timing="ms to closest PN reference when DN exists. No RR timing ground truth.",
                 sha256={str(p.relative_to(BASE.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in inputs})
    (OUT/"sqi_checks.json").write_text(json.dumps(audit, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--aligned", action="store_true")
    args = parser.parse_args()
    if args.aligned:
        OUT = OUT / "aligned"
    main(args.self_check)
