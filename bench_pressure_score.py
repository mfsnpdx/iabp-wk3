"""Score DN quantity and timing against separate, explicit levels of reference."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from compare_pythonweb import pressure_input
from dn_visibility import assess_notch

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"validation/pressure_bench"
METHODS = ("legacy", "analysis", "wk3", "default", "feedback", "guard", "relax", "rebound", "fast", "aligned")


def align_rebounds(result):
    """Exploratory timestamp-only adjustment. The required data and release time do not change.

    Use the DC group delay of the 3rd order Butterworth pressure filter at 1 kHz,
    only for the positive trough selected through a confirmed pressure rebound.
    """
    delay = round(1/np.tan(np.pi*15/1000))
    changed = set(result.get("rebounds",[]))
    points = [v-delay if v in changed else v for v in result["dn"]]
    if any(b<=a for a,b in zip([-1]+points,points)):
        raise ValueError("Timestamp adjustment lost chronological order")
    return dict(result,dn=points)


def ordered(s):
    return [int(v) for v in s.split()]


def references(x, r, review):
    """Yield independent time intervals [a, b) and optional morphology or model references."""
    beats = ordered(r["beats"])
    group = r["group"]
    if group == "pn":
        notches = ordered(r["notches"])
        for a,b in zip(beats,beats[1:]):
            inner = [v for v in notches if a<v<b]
            yield "pn",a,b,inner[0] if len(inner)==1 else None,"exact" if len(inner)==1 else "invalid",0
        return
    if group == "sim_2e":
        yield "flow",2600,2600+int(float(r["period"])),int(float(r["ref"])),"exact",0
        return
    if group == "review":
        row = review.loc[int(float(r["item"]))]
        a,b = int(row.left_peak*2),int(row.right_peak*2)
        clear = row.visual=="clear"
        ref = a+(row.left_ms+row.right_ms)/2 if clear else None
        yield "visual",a,b,ref,row.visual,(row.right_ms-row.left_ms)/2 if clear else 0
        return
    for a,b in zip(beats, beats[1:]):
        yield "rr",a,b,None,"beat",0
    if group=="w84":
        return
    # Existing visibility rule, applied to the shared input, never to detector outputs.
    smooth = pressure_input(x,1000,20)
    # In double-peaked pulses, taking the highest pressure can start the
    # search AFTER the valley of interest. Audit an alternate reference tied
    # to the first distinct rise after an annotated R. No R enters a detector.
    if beats:
        rises = find_peaks(smooth,distance=90,prominence=15)[0]
        for a,b in zip(beats,beats[1:]):
            if not 300<=b-a<=2000:
                continue
            choices = [int(v) for v in rises if a+40 <= v < a+.60*(b-a)
                       and smooth[v]-smooth[a:v].min() >= 15]
            if not choices:
                yield "first",a,b,None,"no_peak",0
                continue
            proxy = assess_notch(x,smooth,1000,choices[0],a+round(.85*(b-a)),b-a)
            grade = proxy["grade"]
            yield "first",a,b,proxy["candidate"] if grade=="clear" else None,grade,0
    peaks = find_peaks(smooth, distance=320, prominence=20)[0]
    for a,b in zip(peaks,peaks[1:]):
        if b-a > 2000:
            continue
        proxy = assess_notch(x,smooth,1000,int(a),int(b),int(b-a))
        grade = proxy["grade"]
        yield "shape",a,b,proxy["candidate"] if grade=="clear" else None,grade,0


def assess(result,a,b,ref,radius):
    points = [(i,v) for i,v in enumerate(result["dn"]) if a<=v<b]
    n = len(points)
    score = dict(n=n, zero=int(not n), one=int(n==1), multi=int(n>1),
                 pos=points[0][1] if n==1 else None,
                 foot_count=sum(a<=s<b for s in result.get("foot",[])))
    if ref is not None:
        # At most one match to one reference. Extra points still enter the PPV denominator.
        dist = np.nan
        if n:
            idx,pt = min(points,key=lambda t:abs(t[1]-ref))
            dist = max(0.,abs(pt-ref)-radius)
            score.update(error=pt-ref, dist=dist)
            if "emitted" in result:
                score["confirmation"] = result["emitted"][idx]-ref
        for tol in (0,20,50,100):
            score["hit"+str(tol)] = int(dist<=tol)
            score["only"+str(tol)] = int(n==1 and dist<=tol)
    return score


def read_batch(name):
    meta = pd.read_csv(OUT/(name+".csv"),dtype=str,keep_default_na=False).set_index("window_id")
    with np.load(OUT/(name+".npz")) as data, (OUT/(name+"_detections.jsonl")).open(encoding="utf8") as f:
        pending = set(meta.index)
        for line in f:
            outputs = json.loads(line)
            key = outputs.pop("window_id")
            outputs["aligned"] = align_rebounds(outputs["fast"])
            pending.remove(key)
            yield key,meta.loc[key].to_dict(),data[key]/128.,outputs
        assert not pending


def details(names):
    review = pd.read_csv(ROOT/"dn_visibility_review.csv").set_index("item")
    windows, cycles = [], []
    for name in names:
        for key,r,x,outputs in read_batch(name):
            base = dict(group=r["group"],record=r["record"],window_id=key,usable=int(r["usable"]),
                        common=int(all(not res["error"] for res in outputs.values())))
            for method in METHODS:
                res = outputs[method]
                windows.append(dict(**base,method=method,dn=len(res["dn"]),failed=int(bool(res["error"])),
                    error=res["error"],blocks=outputs["legacy"]["rejected_blocks"],
                    foot=len(res.get("foot",[])),skipped=res.get("skipped",0),guard=res.get("guard",0)))
            for kind,a,b,ref,grade,radius in references(x,r,review):
                assert 0<=a<b<=6400
                for method in METHODS:
                    cycles.append(dict(**base,method=method,kind=kind,a=a,b=b,duration=b-a,ref=ref,
                        grade=grade,radius=radius,**assess(outputs[method],a,b,ref,radius)))
    return pd.DataFrame(windows),pd.DataFrame(cycles)


def subsets(c):
    rr = c[c.kind=="rr"]
    yield "rr_all",rr
    rr = rr[(rr.usable==1) & rr.duration.between(300,2000)]
    yield "rr",rr
    yield "rr_common",rr[rr.common==1]
    yield "rr_interior",rr[(rr.a>=500)&(rr.b<=5900)]
    yield "rr_fast",rr[rr.duration<500]
    yield "rr_slow",rr[rr.duration>=1000]
    yield "shape",c[(c.kind=="shape")&(c.usable==1)&(c.grade=="clear")]
    yield "first",c[(c.kind=="first")&(c.usable==1)&(c.grade=="clear")]
    yield "flow",c[c.kind=="flow"]
    yield "visual",c[(c.kind=="visual")&(c.grade=="clear")]
    yield "pn",c[(c.kind=="pn")&(c.grade=="exact")].assign(group=lambda df:df.record)
    yield "pn_common",c[(c.kind=="pn")&(c.grade=="exact")&(c.common==1)].assign(group=lambda df:df.record)


def describe(g):
    row = dict(records=g.record.nunique(), windows=g.window_id.nunique(), cycles=len(g),
               detections=g.n.sum(),zero=g.zero.sum(),one=g.one.sum(),multi=g.multi.sum(),
               one_pct=100*g.one.mean(),foot_one_pct=100*(g.foot_count==1).mean())
    if g.ref.notna().all():
        for tol in (0,20,50,100):
            row[f"matched{tol}"] = g[f"hit{tol}"].sum()
            row[f"only{tol}_pct"] = 100*g[f"only{tol}"].mean()
        row.update(ppv50=100*g.hit50.sum()/g.n.sum() if g.n.sum() else None,
                   bias_ms=g.error.median() if g.error.count() else None,
                   med_abs_ms=g.dist.median() if g.dist.count() else None,
                   p95_abs_ms=g.dist.quantile(.95) if g.dist.count() else None,
                   confirmation_ms=g.confirmation.median() if g.confirmation.count() else None)
    return row


def paired(g, metric):
    """Paired record-cluster bootstrap of pooled percentage-point differences."""
    totals = g.groupby(["record","method"])[metric].sum().unstack()
    sizes = g[g.method=="wk3"].groupby("record").size().reindex(totals.index)
    if len(sizes)<2:
        return
    indices = np.random.default_rng(1212).integers(0,len(sizes),(3000,len(sizes)))
    denom = sizes.to_numpy()[indices].sum(axis=1)
    for case,base in (("wk3","legacy"),("wk3","analysis"),("wk3","default"),
                      ("guard","wk3"),("relax","wk3"),("rebound","wk3"),("fast","wk3"),
                      ("fast","analysis"),("aligned","fast")):
        diff = (totals[case]-totals[base]).to_numpy()
        boot = 100*diff[indices].sum(axis=1)/denom
        low,high = np.percentile(boot,[2.5,97.5])
        yield dict(method=case,baseline=base,records=len(sizes),delta=100*diff.sum()/sizes.sum(),
                   ci_low=low,ci_high=high,improved=sum(diff>0),tied=sum(diff==0),worse=sum(diff<0))


def summarize(w,c):
    w.to_csv(OUT/"windows.csv",index=False)
    c.to_csv(OUT/"cycles.csv.gz",index=False)
    summary = w.groupby(["group","method"]).agg(records=("record","nunique"),windows=("dn","size"),
        usable=("usable","sum"),dn=("dn","sum"),no_dn=("dn",lambda s:(s==0).sum()),
        failed=("failed","sum"),blocks=("blocks","sum"),foot=("foot","sum"),
        skipped=("skipped","sum"),guard=("guard","sum"))
    summary.to_csv(OUT/"window_summary.csv")
    rows,comparisons = [],[]
    for kind,df in subsets(c):
        for group,part in df.groupby("group"):
            for method,g in part.groupby("method"):
                row = describe(g)
                if method in ("legacy","analysis"):
                    row["foot_one_pct"] = None
                rows.append(dict(kind=kind,group=group,method=method,**row))
            metric = "one" if kind.startswith("rr") else "only50"
            for comparison in paired(part,metric):
                comparisons.append(dict(kind=kind,group=group,metric=metric,**comparison))
    pd.DataFrame(rows).to_csv(OUT/"scores.csv",index=False,float_format="%.4f")
    pd.DataFrame(comparisons).to_csv(OUT/"paired.csv",index=False,float_format="%.4f")
    counts = c[c.method=="wk3"].groupby(["kind","group","usable","grade"]).size()
    counts.to_csv(OUT/"availability.csv",header=["cycles"])
    print(summary[summary.index.get_level_values(1)=="wk3"])
    print("Windows with errors:",w.failed.sum(), "branch results")


if __name__=="__main__":
    import sys
    summarize(*details(sys.argv[1:] or ["core","extra","pn","holdout"]))
