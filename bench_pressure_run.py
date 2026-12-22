"""Run all algorithms on identical isolated 6.4s inputs. No R or timing data enter run()."""
import os
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
os.environ["ABP_ANALYSIS_DEVICE"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import scipy

from bench_so_native import run_so, prepare_so, provenance
from wave_dn import Config, Detector
from wk_research import ResearchDetector
from wk3_experiments import CandidateWK3, ReboundWK3

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"validation/pressure_bench"


def extract(detector,p):
    tr = detector.process(p)
    events = tr.events + detector.finish()
    dn = [e for e in events if e.kind=="dn"]
    return dict(dn=[e.sample for e in dn], emitted=[e.emitted_sample for e in dn],
                rebounds=[e.sample for e in dn if e.reason=="rebound"],
                foot=[e.sample for e in events if e.kind=="upstroke"],
                hint=[e.sample for e in events if e.kind=="prediction"],
                skipped=sum(e.kind=="rp_update_skipped" for e in events),
                guard=sum(e.reason=="elevated_foot" for e in events),
                error="")


def run(item):
    key, signal = item
    p = signal / 128.
    result = run_so(p)
    p, rejected = prepare_so(p)
    cfg = Config(1000)
    for name,d in [
        ("wk3",ResearchDetector(cfg,resistance="fixed",min_cycle_s=1/3)),
        ("default",Detector(cfg)),
        ("feedback",ResearchDetector(cfg,min_cycle_s=1/3)),
        ("guard",CandidateWK3(1000,elevated_foot=True)),
        ("relax",CandidateWK3(1000,allow_positive=True)),
        ("rebound",ReboundWK3(1000)),
        ("fast",ReboundWK3(1000,fast=True)),
    ]:
        result[name] = extract(d,p) if rejected<=30 else dict(dn=[],error="input_rejected")
    return json.dumps(dict(window_id=key, **result),allow_nan=False)


def items(name):
    meta = pd.read_csv(OUT/(name+".csv"),dtype=str,keep_default_na=False)
    with np.load(OUT/(name+".npz")) as data:
        for x in meta.itertuples():
            signal = data[x.window_id]
            assert hashlib.sha256(signal.tobytes()).hexdigest()==x.input_sha256
            yield x.window_id, signal


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names",nargs="+")
    ap.add_argument("--workers",type=int,default=4)
    args = ap.parse_args()
    info = provenance()
    import torch
    for pattern in ("bench*.py","wave_dn.py","wk_research.py","wk3_experiments.py","dn_visibility*.*"):
        for path in ROOT.glob(pattern):
            info[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    env = dict(python=sys.version, platform=platform.platform(), numpy=np.__version__,
               torch=torch.__version__, scipy=scipy.__version__,sha256=info)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in args.names:
            target = OUT/(name+"_detections.jsonl")
            with target.with_suffix(".tmp").open("w",encoding="utf8") as f:
                for i,line in enumerate(pool.map(run,items(name),chunksize=16),1):
                    f.write(line+"\n")
                    if i%500==0:
                        print(name,i,flush=True)
            target.with_suffix(".tmp").replace(target)
            (OUT/(name+"_env.json")).write_text(json.dumps(env,indent=2,ensure_ascii=False),encoding="utf8")
            print(name,"done",i,flush=True)


if __name__=="__main__":
    main()
