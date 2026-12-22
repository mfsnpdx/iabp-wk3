"""Windows x64 offline ABP comparison using SO C++ and the CPU U-TCN.

PowerShell: $env:MKL_THREADING_LAYER='SEQUENTIAL'; python bench_so_native.py
The first call compiles local SO sources with MSVC into __pycache__.
WK3_SO and WK3_PYTHONWEB override the two external source directories.
Each input is a 6400-sample 1 kHz mmHg window. Native C++ performs the
block check, SQI, IEM, U-TCN preparation and decoding. PyTorch replaces
only the RKNN model invocation. No ARM64 or NPU equivalence is assumed.
"""
import ctypes as ct
import hashlib
import os
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import bench_so_pressure as web


SO = Path(os.environ.get("WK3_SO", r"E:\IABP-UI_V2.0\UI\IABP_UI_SO")).resolve()
NATIVE = SO / "components/local_algorithm/native"
MODEL = SO / "model"
SOURCES = [Path(__file__).with_suffix(".cpp").resolve(),
           *(NATIVE / f"{f}.cpp" for f in ("abp_legacy", "abp_sqi", "abp_window", "signal_processing")),
           *(MODEL / "signal" / f"{f}.cpp" for f in ("high_freq_reverse_detector", "signal_smoothing"))]
HEADERS = [*(NATIVE / f for f in ("abp_legacy.h", "abp_sqi.h", "abp_legacy_coefficients.inc",
                                   "abp_sqi_coefficients.inc", "window_inference.h", "signal_processing.h")),
           *(MODEL / "include/iabp/model" / f for f in
             ("model_export.h", "signal/high_freq_reverse_detector.h", "signal/signal_smoothing.h"))]


def _source_hashes():
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES + HEADERS}


def provenance():
    return {**_source_hashes(), **web.provenance()}


def _build():
    base = Path(__file__).resolve().parent / "__pycache__"
    base.mkdir(exist_ok=True)
    key = hashlib.sha256("".join(_source_hashes().values()).encode()).hexdigest()[:20]
    target = base / f"wk3_so_{key}.dll"
    if target.is_file():
        return target
    if shutil.which("cl.exe"):
        env = dict(os.environ)
    else:
        try:
            from setuptools._distutils.compilers.C.msvc import _get_vc_env
        except ImportError:
            from setuptools._distutils._msvccompiler import _get_vc_env
        env = {k.upper(): v for k, v in _get_vc_env("x64").items()}
    compiler = shutil.which("cl.exe", path=env["PATH"])
    if compiler is None:
        raise RuntimeError("Run from the x64 Visual Studio developer shell")
    with TemporaryDirectory(dir=base) as tmp:
        cmd = [compiler, "/nologo", "/std:c++20", "/O2", "/fp:precise", "/EHsc", "/utf-8",
               "/LD", "/DIABP_MODEL_BUILD", f"/I{NATIVE}", f"/I{MODEL / 'include'}",
               *map(str, SOURCES), "/Fe:replay.dll"]
        result = subprocess.run(cmd, cwd=tmp, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(result.stdout.decode("mbcs", errors="replace"))
        try:
            (Path(tmp) / "replay.dll").rename(target)
        except FileExistsError:
            pass  # Another process finished the same build first.
    return target


@lru_cache(maxsize=1)
def _library():
    dll = ct.CDLL(str(_build()))
    def array(dtype, shape):
        return np.ctypeslib.ndpointer(dtype, shape=shape, flags="C_CONTIGUOUS")
    dll.prepare_blocks.argtypes = [array(np.int32, (6400,))]
    dll.run_pressure.argtypes = [array(np.float32, (6400,)), ct.POINTER(ct.c_double),
                                 array(np.float32, (1024,)), array(np.int32, (3, 6401)),
                                 ct.c_char_p, ct.c_size_t]
    dll.decode_beats.argtypes = [array(np.float32, (4, 1024)), array(np.int32, (800, 4))]
    return dll


def prepare_so(p):
    """Quantize and apply SO block mean replacement, returning mmHg and block count."""
    raw = web.protocol_samples(p).astype(np.int32)
    if raw.size != 6400:
        raise ValueError("A native SO input must contain exactly 6400 samples")
    rejected = _library().prepare_blocks(raw)
    return raw / 128.0, rejected


def _infer(tensor):
    _, model, _ = web._models()
    network, device = model._load_model()
    if device.type != "cpu":
        raise ValueError("Set ABP_ANALYSIS_DEVICE=cpu before replay")
    with model.torch.inference_mode():
        scores = network(model.torch.from_numpy(tensor).reshape(1, 1, -1))
    rows = np.empty((800, 4), dtype=np.int32)
    n = _library().decode_beats(scores[0].contiguous().numpy(), rows)
    if n < 0:
        raise ValueError(f"SO decoding failed ({n})")
    return rows[:n].T.tolist()


def run_so(p, fs=1000):
    """Return both landmark sets, including empty results and explicit errors."""
    if fs != 1000:
        raise ValueError("Native SO requires 1 kHz")
    prepared, rejected = prepare_so(p)
    def failure(error):
        return dict(sys=[], dia=[], dn=[], end=[], sqi=None, error=error,
                    warnings="", rejected_blocks=rejected)
    if rejected > 30:
        return {k: failure("SO high-frequency reversal rejection") for k in ("legacy", "analysis")}
    sqi, error = ct.c_double(), ct.create_string_buffer(512)
    tensor = np.empty(1024, dtype=np.float32)
    points = np.empty((3, 6401), dtype=np.int32)
    stage = _library().run_pressure((prepared * 128).astype(np.float32), ct.byref(sqi),
                                    tensor, points, error, len(error))
    reason = error.value.decode("utf-8", errors="replace")
    if stage in (1, 2):
        return {k: failure(reason) for k in ("legacy", "analysis")}
    meta = dict(sqi=sqi.value, error="", warnings="", rejected_blocks=rejected)
    if stage == 3:
        legacy = failure(reason)
    else:
        sys, dia, dn = [row[1:1+row[0]].tolist() for row in points]
        legacy = dict(sys=sys, dia=dia, dn=dn, end=[], **meta)
    onset, peak, dn, end = _infer(tensor)
    analysis = dict(sys=peak, dia=onset, dn=dn, end=end, **meta)
    return dict(legacy=legacy, analysis=analysis)


if __name__ == "__main__":
    t = np.arange(6400) / 1000
    for x in (np.zeros_like(t), 100 + 20 * np.sin(8*t), 85 + 35 * np.sin(4*t)**6):
        actual, reference = run_so(x), web.run_so(x)
        for branch in actual:
            for k in ("sys", "dia", "dn", "end", "sqi", "error"):
                assert actual[branch][k] == reference[branch][k], (branch, k, actual, reference)
    x = 100 + np.arange(6400) % 2 * 60
    assert prepare_so(x)[1] == 100 and run_so(x)["legacy"]["error"]
    print("Passed three native/PythonWeb parity checks and the block rejection check.")
