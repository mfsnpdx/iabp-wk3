"""Eight-vessel inverse PINN on an independent, explicitly synthetic forward case."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


# SI units. Illustrative tree and outlet loads, not an Asklepios patient.
L = np.array([.05,.16,.14,.24,.10,.17,.19,.20])
A = 1e-4*np.array([5.,.48,.50,2.6,.43,.39,.19,.17])
PWV = np.array([6.,7.,7.,7.,7.5,8.,8.5,8.5])
CHILDREN = {0:(1,2,3,4),4:(5,),5:(6,7)}
LEAVES = [1,2,3,6,7]
R = 1.65e8/np.array([.09,.09,.71,.06,.05])
C = .65/(.9*R)
RHO, MU, MM, PERIOD = 1060., .004, 133.322, .85
P0, PM, WIDTH = 100*MM, 40*MM, 30*MM
U = .2


def forward_reference():
    """Frequency-domain lossy transmission lines with independent terminal RCR loads."""
    t = np.arange(256)*PERIOD/256
    h = 2*np.pi*t/PERIOD
    root_q = 75e-6*(1+.8*np.sin(h-.3)+.25*np.sin(2*h-.8)+.1*np.sin(3*h-.4))
    modes = np.fft.rfft(root_q)
    cuff, central = np.zeros_like(modes),np.zeros_like(modes)
    for k in range(4):  # the imposed input has exactly three nonzero harmonics plus DC
        s = 2j*np.pi*k/PERIOD
        series = 8*np.pi*MU/A**2+s*RHO/A
        shunt = s*A/(RHO*PWV**2)*(.4+5/(1+((P0-PM)/WIDTH)**2))
        gamma = np.sqrt(series*shunt)
        def transfer(i,x):
            off = x if k==0 else np.sinh(gamma[i]*x)/gamma[i]
            diag = np.cosh(gamma[i]*x)
            return np.array([[diag,series[i]*off],[shunt[i]*off,diag]])
        zin = np.empty(8,complex)
        for i in reversed(range(8)):
            if i in CHILDREN:
                load = 1/sum(1/zin[j] for j in CHILDREN[i])
            else:
                j = LEAVES.index(i)
                load = .1*R[j]+.9*R[j]/(1+s*.9*R[j]*C[j])
            p,q = transfer(i,L[i]) @ [load,1.]
            zin[i] = p/q
        p,q = zin[0]*modes[k],modes[k]
        central[k] = p
        for i,child in [(0,4),(4,5)]:
            p,_ = np.linalg.solve(transfer(i,L[i]),[p,q])
            q = p/zin[child]
        cuff[k] = np.linalg.solve(transfer(5,.5*L[5]),[p,q])[0]
    return t,root_q,np.fft.irfft(central),np.fft.irfft(cuff)


class InverseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8,1)
        layers = []
        for width in [10,28,28,28]:
            layers.extend([nn.Linear(width,28),nn.Tanh()])
        self.network = nn.Sequential(*layers,nn.Linear(28,2))
        self.unknown = nn.Parameter(torch.zeros(3))

    def fields(self,v,x,phase):
        angle = 2*math.pi*phase[:,None]*torch.arange(1,5)
        codes = torch.cat([angle.cos(),angle.sin(),x[:,None],self.embedding(v)],dim=1)
        raw_u,raw_p = self.network(codes).T
        u,p = U*raw_u,P0+45*MM*raw_p.tanh()
        area = torch.as_tensor(A)[v]
        cd = area/(RHO*torch.as_tensor(PWV)[v]**2)
        a = area+cd*(.4*(p-P0)+5*WIDTH*(torch.atan((p-PM)/WIDTH)-math.atan((P0-PM)/WIDTH)))
        ca = cd*(.4+5/(1+((p-PM)/WIDTH)**2))
        return u,p,a,ca

    def scales(self,fixed):
        raw_c,raw_r,amp = self.unknown.unbind()
        def bound(v,lo,hi):
            # Initialize at the nominal multiplier 1.
            center,half = (lo+hi)/2,(hi-lo)/2
            off = math.tan(math.pi/2*(1-center)/half)
            return center+half*2/math.pi*torch.atan(v+off)
        c,r = bound(raw_c,.4,2.265),bound(raw_r,.2,3.255)
        return (torch.ones_like(c),torch.ones_like(r),amp.exp()) if fixed else (c,r,amp.exp())


def loss_terms(net,cuff_limits,points,fixed,printed):
    v,x,t = points
    def grad(y,z):
        return torch.autograd.grad(y.sum(),z,create_graph=True)[0]
    u,p,a,ca = net.fields(v,x,t)
    l = torch.as_tensor(L)[v]
    ux,ut = grad(u,x)/l,grad(u,t)/PERIOD
    px,pt = grad(p,x)/l,grad(p,t)/PERIOD
    ax,at = ca*px,ca*pt
    mom = ut+u*at/a+8*u*ux/3+4*u*u*ax/(3*a)+px/RHO+8*math.pi*MU*u/(RHO*a)
    cont = (at+u*ax+a*ux)/torch.as_tensor(A)[v]
    tb = torch.arange(32)/32
    vessels = torch.arange(8).repeat_interleave(len(tb))
    phase = tb.repeat(8).requires_grad_()
    x0 = torch.zeros_like(phase)
    ui,pi,ai,_ = net.fields(vessels,x0,phase)
    ue,pe,ae,_ = net.fields(vessels,x0+1,phase)
    qe = ue*ae
    dpe = grad(pe,phase).reshape(8,-1)/PERIOD
    dqe = grad(qe,phase).reshape(8,-1)/PERIOD
    qi,qe = (ui*ai).reshape(8,-1),qe.reshape(8,-1)
    pi,pe = pi.reshape(8,-1),pe.reshape(8,-1)
    mse = lambda z:z.square().mean()
    mass = sum(mse((qe[i]-qi[list(ds)].sum(0))/(U*A[i])) for i,ds in CHILDREN.items())
    press = sum(mse((pe[i]-pi[list(ds)])/(20*MM)) for i,ds in CHILDREN.items())
    sc,sr,amp = net.scales(fixed)
    rt,ct = torch.as_tensor(R[:,None])*sr,torch.as_tensor(C[:,None])*sc
    r1,r2 = .1*rt,.9*rt
    # Authors' Eq. 6 prints +Q on RHS of dQ/dt. Preserve as an optional ablation.
    sgn = 1 if printed else -1
    wk = pe[LEAVES]+r2*ct*dpe[LEAVES]+sgn*rt*qe[LEAVES]-r1*r2*ct*dqe[LEAVES]
    _,cuff,_,_ = net.fields(torch.full((len(tb),),5),torch.full_like(tb,.5),tb)
    cuff_loss = mse((torch.stack([cuff.min(),cuff.max()])-cuff_limits)/(20*MM))
    # A prescribed inlet shape in time, rather than an exact measured inflow.
    shape = 1+.7*torch.sin(2*math.pi*tb)+.2*torch.sin(4*math.pi*tb-.4)
    return dict(momentum=mse(mom/(20*MM/(RHO*.1))),continuity=mse(cont/(U/.1)),
                mass=mass,pressure=press,terminal=mse(wk/(100*MM)),cuff=cuff_loss,
                inlet=mse(ui.reshape(8,-1)[0]/U-amp*shape))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--steps",type=int,default=4000)
    cli.add_argument("--optimizer",choices=["lbfgs","ssbroyden2"],default="lbfgs")
    cli.add_argument("--fixed-wk",action="store_true")
    cli.add_argument("--printed-sign",action="store_true")
    args = cli.parse_args()
    if args.steps<1:
        cli.error("positive steps required")
    args.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    t,q_ref,p_ref,cuff_ref = forward_reference()
    limits = torch.tensor([cuff_ref.min(),cuff_ref.max()])
    net = InverseNet()
    def sample(seed):
        coords = torch.quasirandom.SobolEngine(2,scramble=True,seed=seed).draw(256).double()
        return torch.arange(8).repeat_interleave(32),coords[:,0].contiguous().requires_grad_(),coords[:,1].contiguous().requires_grad_()
    points = sample(17)
    history = []
    def closure():
        net.zero_grad()
        losses = loss_terms(net,limits,points,args.fixed_wk,args.printed_sign)
        loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite training loss")
        loss.backward()
        history.append(loss.item())
        return loss
    optimizer = torch.optim.Rprop(net.parameters(),lr=.001)
    for _ in range(100):
        optimizer.step(closure)
    if args.optimizer=="ssbroyden2":
        from scipy.optimize._optimize import MemoizeJac
        from threadpoolctl import threadpool_limits
        source=Path(__file__).resolve().parent/"author_sources/self_scaled_algorithms_pinns/modified_optimize.py"
        canonical=source.read_bytes().replace(b"\r\n",b"\n")
        if hashlib.sha256(canonical).hexdigest()!="f5e078b333f5e48215f58caa4e5bcbee5ffb1cd27147263bec5b021226a3c062":
            raise ValueError("unexpected upstream SSBroyden2 source")
        spec=importlib.util.spec_from_file_location("scipy.optimize._wk3_reference",source)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        params=list(net.parameters())
        def value_gradient(vector):
            torch.nn.utils.vector_to_parameters(torch.from_numpy(vector.copy()),params)
            value=closure()
            gradient=torch.cat([p.grad.detach().flatten() for p in params]).numpy()
            return value.item(),gradient
        objective=MemoizeJac(value_gradient)
        init=torch.nn.utils.parameters_to_vector(params).detach().numpy()
        with threadpool_limits(limits=2,user_api="blas"):
            result=module._minimize_bfgs(objective,init,jac=objective.derivative,maxiter=args.steps,
                                         method_bfgs="SSBroyden2",gtol=1e-10)
        torch.nn.utils.vector_to_parameters(torch.from_numpy(result.x.copy()),params)
        iterations,stop=int(result.nit),str(result.message)
    else:
        optimizer = torch.optim.LBFGS(net.parameters(),lr=1,max_iter=args.steps,
                                       tolerance_change=1e-13,tolerance_grad=1e-10,
                                       history_size=40,line_search_fn="strong_wolfe")
        optimizer.step(closure)
        iterations=optimizer.state[next(iter(net.parameters()))]["n_iter"]
        stop="iteration limit" if iterations==args.steps else "torch LBFGS stopping criterion"
    eval_losses = loss_terms(net,limits,sample(43),args.fixed_wk,args.printed_sign)
    with torch.no_grad():
        phase = torch.as_tensor(t/PERIOD)
        v = torch.zeros(len(t),dtype=torch.long)
        x = torch.zeros_like(phase)
        u,p,a,_ = net.fields(v,x,phase)
        _,cuff,_,_ = net.fields(v+5,x+.5,phase)
        q = (u*a).numpy()
        p,cuff = p.numpy(),cuff.numpy()
        scales = [float(v) for v in net.scales(args.fixed_wk)]
    metrics = dict(case="independent synthetic transmission-line tree",steps_limit=args.steps,
                   optimizer=args.optimizer,iterations=iterations,termination=stop,
                   fixed_wk=args.fixed_wk,printed_sign=args.printed_sign,scales_CT_RT_u=scales,
                   co_reference_l_min=float(q_ref.mean()*60000),co_estimated_l_min=float(q.mean()*60000),
                   central_pressure_rmse_mmhg=float(np.sqrt(np.mean(((p-p_ref)/MM)**2))),
                   cuff_reference_mmhg=(limits/MM).tolist(),cuff_estimated_mmhg=[cuff.min()/MM,cuff.max()/MM],
                   heldout_interior_and_boundary_losses={k:float(v.detach()) for k,v in eval_losses.items()})
    (args.out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf8")
    np.savez_compressed(args.out/"waves.npz",t=t,reference_flow=q_ref,flow=q,reference_pressure=p_ref,
                        pressure=p,cuff=cuff,reference_cuff=cuff_ref,loss_evaluations=history)
    torch.save(net.state_dict(),args.out/"weights.pt")
    fig,axes = plt.subplots(2,1,sharex=True,figsize=(7,4),layout="constrained")
    for ax,y,yref,unit in zip(axes,[q*1e6,p/MM],[q_ref*1e6,p_ref/MM],["Inlet flow (mL/s)","Central pressure (mmHg)"]):
        ax.plot(t,yref,label="Forward reference")
        ax.plot(t,y,"--",label="Inverse PINN")
        ax.set_ylabel(unit)
    axes[0].legend()
    axes[1].set_xlabel("Time (s)")
    fig.savefig(args.out/"waves.png",dpi=150)
    plt.close(fig)
    print(metrics)


if __name__=="__main__":
    main()
