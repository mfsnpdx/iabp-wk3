"""Replay the authors' outlet-2 RCR search with the exact Fourier ODE solution."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    out = cli.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    path = Path(__file__).resolve().parent / "author_sources/1DBloodFlowPINNs/Find_RCR/results_real.npy"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "0701df8fa96371ad7a840f9496df5e7d86854a4486933ed1dc8c08ef38923dcb":
        raise ValueError("unexpected results_real.npy")
    data = np.load(path, allow_pickle=True).item()
    t = data["Time"].ravel().astype(float)
    t -= t[0]
    ref = data["Pressure_2"][:, -1].astype(float)
    flow = data["Flow_2"][:, -1].astype(float)
    coeff = np.fft.rfft(flow[:-1])[:50] / (len(t)-1)
    coeff[1:] *= 2
    omega = 2*np.pi*np.arange(len(coeff))/t[-1]
    basis = np.exp(1j*t[:, None]*omega)
    r1, pinf = 1.931814e8, 666.5

    def simulate(r2, compliance):
        z = r1 + r2/(1+1j*omega*r2*compliance)
        periodic = pinf + np.sum(basis*(coeff*z), axis=1).real
        return periodic + (ref[0]-periodic[0])*np.exp(-t/(r2*compliance))

    r_grid = np.exp(np.linspace(19, 29, 10))
    c_grid = np.exp(np.linspace(-19, -29, 10))
    history, grids = [], {}
    for stage in range(6):
        errors = np.array([[np.linalg.norm(simulate(r, c)-ref)/np.linalg.norm(ref)
                            for r in r_grid] for c in c_grid])
        j, i = np.unravel_index(errors.argmin(), errors.shape)
        r2, c = r_grid[i], c_grid[j]
        history.append(dict(stage=stage, R2=r2, C=c, relative_l2=errors[j, i]))
        grids.update({f"R_{stage}":r_grid, f"C_{stage}":c_grid, f"error_{stage}":errors})
        r_grid = np.linspace(0.5*r2, 1.5*r2, 10)
        c_grid = np.linspace(0.5*c, 1.5*c, 10)
    pred = simulate(r2, c)
    def ode(time, p):
        modes = coeff*np.exp(1j*omega*time)
        q = modes.sum().real
        dq = (modes*1j*omega).sum().real
        return (pinf-p+(r1+r2)*q)/(r2*c) + r1*dq
    check = solve_ivp(ode, (0, t[-1]), [ref[0]], t_eval=t, method="DOP853",
                      max_step=t[-1]/150, rtol=1e-10, atol=1e-8)
    discrepancy = float(np.max(np.abs(pred-check.y[0])))
    if not check.success or discrepancy > .001:
        raise RuntimeError(f"ODE cross-check failed: {discrepancy} Pa")
    receipt = dict(input_sha256=digest, R1=r1, Pinf=pinf, search=history,
                   ode_check_max_abs_pa=discrepancy, samples=len(t))
    (out/"outlet2.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    np.savez_compressed(out/"outlet2.npz", time_s=t, pressure_pa=ref, estimated_pa=pred,
                        flow_m3_s=flow, **grids)
    fig, ax = plt.subplots(figsize=(7,3), layout="constrained")
    ax.plot(t, ref/133.322, label="Author model output")
    ax.plot(t, pred/133.322, "--", label="Outlet-2 RCR")
    ax.set(xlabel="Time (s)", ylabel="Pressure (mmHg)")
    ax.legend()
    fig.savefig(out/"outlet2.png", dpi=150)
    plt.close(fig)
    print(history[-1], discrepancy)


if __name__ == "__main__":
    main()
