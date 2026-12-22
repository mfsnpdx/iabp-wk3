"""Replay the PythonWeb implementations of both IABP SO ABP routes.

Use 6400 samples at 1 kHz to match a normal request. Input here is in mmHg,
not pre-scaled protocol units. This measures the returned landmarks before
host scoring, not the NPU, HTTP transport, acquisition or control paths.
On Windows Anaconda set MKL_THREADING_LAYER=SEQUENTIAL before starting Python
to avoid loading two OpenMP runtimes when importing NumPy and PyTorch.
"""

import hashlib
import os
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np


PYTHONWEB = Path(os.environ.get("WK3_PYTHONWEB", r"E:\iabp\PythonWeb")).resolve()


@lru_cache(maxsize=1)
def _models():
    """Load the installed checkpoint once, fail fast if this is the wrong tree."""
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(PYTHONWEB))
    try:
        from my_django_server import abp_model, abp_analysis_model
        import unified_sqi
        import torch
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = old
    for module in (abp_model, abp_analysis_model, unified_sqi):
        expected = PYTHONWEB.joinpath(*module.__name__.split(".")).with_suffix(".py")
        if Path(module.__file__).resolve() != expected:
            raise ImportError(f"Unexpected {module.__name__} at {module.__file__}")
    torch.set_num_threads(1)
    abp_analysis_model._load_model()  # Includes PythonWeb's SHA-256 check.
    return abp_model, abp_analysis_model, unified_sqi


def provenance():
    """SHA-256 digests of the actual PythonWeb code and model loaded."""
    modules = _models()
    paths = [Path(m.__file__) for m in modules] + [modules[1].MODEL_PATH]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def protocol_samples(p):
    """Model FIR_Blood_P (signed mmHg × 128) as sent in BatchPayload.

    python_web_window_buffer.hpp casts the signed protocol word to float
    prior to JSON serialization. SQI can depend on int vs float inputs.
    """
    x = np.asarray(p, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite 1-D pressure array")
    raw = np.rint(x * 128.0)
    if raw.min() < -(2**31) or raw.max() >= 2**31:
        raise ValueError("Outside signed int32 range")
    return raw.astype(np.float32)


def _extract(output, analysis, size):
    if output["flag_bump"]:
        raise ValueError("SO did not supply inflation or deflation points")
    result = dict(dn=output["dn_indices"],
                  sys=output["peak_indices" if analysis else "sys_indices"],
                  dia=output["onset_indices" if analysis else "dia_indices"],
                  end=output.get("end_indices", []), sqi=float(output["sqi_mean"]))
    if not np.isfinite(result["sqi"]) or (analysis and result["sqi"] < 0):
        raise ValueError("Invalid SQI")
    for key in ("dn", "sys", "dia", "end"):
        indices = result[key]
        if (indices and (indices[0] < 0 or indices[-1] >= size + (key == "end"))) or any(
            a >= b for a, b in zip(indices, indices[1:])
        ):
            raise ValueError(f"Invalid {key} indices")
    if analysis:
        previous_end = 0
        for onset, peak, dn, end in zip(result["dia"], result["sys"], result["dn"],
                                         result["end"], strict=True):
            if not previous_end <= onset < peak < dn < end:
                raise ValueError("Invalid analysis beat boundaries")
            previous_end = end
    return result


def run_so(p, fs=1000):
    """Call both original routes without pump markers. Indices are input samples.

    Each route reports errors independently. Empty points with a blank error
    are successful empty detections. Analysis maps onset to DIA as SO does.
    """
    signal = protocol_samples(p).tolist()
    legacy, analysis, _ = _models()
    results = {}
    for key, fn in (("legacy", legacy.abp_detect), ("analysis", analysis.analyze_abp)):
        with warnings.catch_warnings(record=True) as diagnostics:
            warnings.simplefilter("once")
            try:
                output = fn(signal, fs=fs)
                result = _extract(output, key == "analysis", len(signal))
                result["error"] = ""
            except Exception as exc:
                result = dict(dn=[], sys=[], dia=[], end=[], sqi=None,
                              error=f"{type(exc).__name__}: {exc}")
            result["warnings"] = " | ".join(sorted({str(w.message) for w in diagnostics}))
            results[key] = result
    return results
