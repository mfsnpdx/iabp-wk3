"""Restore and fine-tune the authors' four-segment human MRI tutorial checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","4")
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR",str(out/".mpl-cache"))
    os.environ.setdefault("MPLBACKEND","Agg")
    root=Path(__file__).resolve().parent/"author_sources/1DBloodFlowPINNs"
    notebook=root/"Tutorial/notebooks/Graph PINNs.ipynb"
    canonical=notebook.read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(canonical).hexdigest()!="a6dc38fb87aa65a0d96ce62356bb492f2b8409d2d95f25e50782f077d994f6ef":
        raise ValueError("unexpected upstream notebook")
    cells=json.loads(notebook.read_text(encoding="utf8"))["cells"]
    context={}
    def cell(i):
        return "".join(cells[i]["source"])
    def run(source):
        exec(compile(source,str(notebook),"exec"),context)

    def evaluate(label):
        run(cell(17))
        t,a,u,p=[context[k].ravel() for k in ("t","A_predict_aorta4","u_predict_aorta4","p_predict_aorta4")]
        a_ref=context["area_testpoint_aorta3"].ravel()
        u_ref=context["velocity_testpoint_aorta3"].ravel()
        assert all(v.shape==t.shape and np.isfinite(v).all() for v in (a,u,p,a_ref,u_ref))
        np.savez_compressed(out/(label+".npz"),time_s=t,area_m2=a,velocity_m_s=u,pressure_pa=p,
                            reference_area_m2=a_ref,reference_velocity_m_s=u_ref)
        return dict(stage=label,samples=len(t),area_relative_l2=float(np.linalg.norm(a-a_ref)/np.linalg.norm(a_ref)),
                    velocity_relative_l2=float(np.linalg.norm(u-u_ref)/np.linalg.norm(u_ref)),
                    velocity_rmse_m_s=float(np.sqrt(np.mean((u-u_ref)**2))))

    previous=Path.cwd()
    with TemporaryDirectory(dir=out) as tmp:
        os.chdir(tmp)
        try:
            run(cell(9).replace("import tensorflow as tf","import tensorflow.compat.v1 as tf\ntf.disable_v2_behavior()"))
            run(cell(10).replace("log_device_placement=True","log_device_placement=False"))
            run(cell(12))
            run(cell(14).replace("../data/",(root/"Real").as_posix()+"/"))
            run(cell(15))
            restore,training=cell(16).split("# Train the PINN model",1)
            run(restore.replace("../SavedModels/",(root/"Tutorial/SavedModels").as_posix()+"/"))
            stages=[evaluate("restored")]
            run(training[training.index("model.train("):])
            stages.append(evaluate("after_200_steps"))
            model=context["model"]
            model.summary_writer.close()
            model.sess.close()
        finally:
            os.chdir(previous)
    receipt=dict(notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),stages=stages,
                 reference="Aorta3; speed at initial time also used by the authors for initialization")
    (out/"metrics.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(stages)


if __name__=="__main__":
    main()
