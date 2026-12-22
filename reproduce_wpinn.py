"""Train the authors' unchanged Osman models on their public example_data.pkl."""
import argparse
from contextlib import nullcontext
from functools import partial
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","4")
import numpy as np
import pandas as pd
import tensorflow as tf


ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/"author_sources/WPINN"
sys.path.insert(0,str(SOURCE))
sys.path.insert(0,str(SOURCE/"models"))
from models.bbp_model import BBPModel
from models import bbp_model
from models.conv_model import ConvModel
from models.cp_model import CPModel
from models.pdp_model import PDPModel
from utils.processing_functions import get_out_of_dist_split_indexes, moving_average


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=64)
    parser.add_argument("--repeats",type=int,default=5)
    parser.add_argument("--targets",nargs="+",choices=["SBP","DBP"],default=["SBP","DBP"])
    parser.add_argument("--percentiles",nargs="+",type=float,choices=[2.5,5.],default=[2.5,5.])
    parser.add_argument("--models",nargs="+",default=["CONV","PDP2"],
                        choices=["CONV","CP2","CP3","BBP2","BBP3","PDP2","PDP3"])
    args=parser.parse_args()
    if min(args.epochs,args.repeats)<1:
        parser.error("epochs and repeats must be positive")
    args.out.mkdir(parents=True,exist_ok=True)
    data_path=SOURCE/"data/example_data.pkl"
    if hashlib.sha256(data_path.read_bytes()).hexdigest()!="7932097ef4e213c442f59cb0614642676fcaf8f962b72c8067da9d6cdcb4d0a1":
        raise ValueError("unexpected public example file")
    frame=pd.read_pickle(data_path)
    flow,time,impedance,bp=[frame[key][0] for key in ["x_flow","x_time","x_beat","y_BP"]]
    classes={"CP":CPModel,"BBP":BBPModel,"PDP":PDPModel}
    for repetition in range(args.repeats):
        for target in args.targets:
            for pct in args.percentiles:
                split=get_out_of_dist_split_indexes(bp,BP_type=target,percentile=pct)
                train,valid,test=split
                assert len(set(np.concatenate(split)))==len(bp)==sum(map(len,split))
                for name in args.models:
                    stem=f"{target}_{pct:g}_{name}_e{args.epochs}_r{repetition}"
                    receipt=args.out/(stem+".json")
                    if receipt.exists() and (args.out/(stem+".npz")).exists():
                        continue
                    tf.keras.backend.clear_session()
                    seed=20261202+repetition
                    tf.keras.utils.set_random_seed(seed)
                    cls=ConvModel if name=="CONV" else classes[name[:-1]]
                    kwargs={} if name=="CONV" else dict(Ew_model=int(name[-1]),physics_weight=1)
                    inputs = [flow,time,impedance]
                    model_config = nullcontext()
                    if cls is BBPModel:
                        # The public BBP implementation stacks a fourth SV channel
                        # but instantiates a network defaulting to three inputs.
                        inputs.append(np.trapz(flow,x=time,axis=1))
                        factory = partial(bbp_model.CNNTransformerNet,input_shape=(flow.shape[1],4))
                        model_config = patch.object(bbp_model,"CNNTransformerNet",factory)
                    with model_config:
                        result=cls(*inputs,bp,*split).model_train(
                            batch=int(3.2*pct),epochs=args.epochs,**kwargs)
                    _,ref,pred,*losses=result
                    assert ref.shape==pred.shape and np.isfinite(pred).all()
                    idx=ref.shape[1]
                    def endpoint(x):
                        return x.max(axis=1) if target=="SBP" else x[:,0]
                    err=moving_average(endpoint(pred))-moving_average(endpoint(ref))
                    metrics=dict(model=name,target=target,percentile=pct,repetition=repetition,
                                 seed=seed,epochs=args.epochs,train=len(train),validation=len(valid),
                                 test=len(test),samples_per_beat=idx,wave_rmse=float(np.sqrt(np.mean((pred-ref)**2))),
                                 endpoint_rmse=float(np.sqrt(np.mean(err**2))),tensorflow=tf.__version__,
                                 bbp_sv_from_net_flow_integral=cls is BBPModel)
                    np.savez_compressed(args.out/(stem+".npz"),reference=ref,prediction=pred,
                                        train_indices=train,val_indices=valid,test_indices=test,
                                        **{f"loss_{i}":np.asarray(v) for i,v in enumerate(losses)})
                    temp=receipt.with_suffix(".tmp")
                    temp.write_text(json.dumps(metrics,indent=2),encoding="utf8")
                    temp.replace(receipt)
                    print(json.dumps(metrics),flush=True)
                    del result
                    gc.collect()


if __name__=="__main__":
    main()
