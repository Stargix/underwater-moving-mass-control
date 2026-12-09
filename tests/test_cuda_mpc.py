import numpy as np
import pytest
import torch
from rov_mjlab.controllers.cuda_mpc import quadratic_batch
from rov_mjlab.controllers.mpc import MPCController
from rov_mjlab.params import load_config

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_batched_quadratic_matches_cpu_with_action_bounds():
    cfg=load_config("configs/thibault_rov_provisional.yaml")
    rng=np.random.default_rng(912)
    initial=rng.normal(0,.03,(3,12))
    initial[:,10:12]=rng.uniform(-.06,.06,(3,2))
    plan=rng.uniform(-1,1,(3,10,3))
    targets=rng.normal(0,.1,(3,10,10))
    prev=rng.uniform(-.5,.5,(3,3))
    cpu=[]
    for i in range(3):
        m=MPCController(cfg)
        m.plan=plan[i].copy()
        m.previous_action=prev[i]
        cpu.append(m._quadratic(initial[i],targets[i]))
    make=lambda x:torch.tensor(x,device="cuda",dtype=torch.float64)
    h,g,_=quadratic_batch(make(initial),make(plan),make(targets),cfg,make(prev),lag=.25)
    np.testing.assert_allclose(h.cpu().numpy(),np.array([x[0] for x in cpu]),atol=1e-7,rtol=1e-7)
    np.testing.assert_allclose(g.cpu().numpy(),np.array([x[1] for x in cpu]),atol=1e-7,rtol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_box_qp_matches_scipy_solution():
    from scipy.optimize import minimize
    from rov_mjlab.controllers.cuda_mpc import solve_box_qp
    rng=np.random.default_rng(22)
    raw=rng.normal(size=(4,9,9))
    h=raw.transpose(0,2,1)@raw+2*np.eye(9)
    g=rng.normal(size=(4,9))*4
    plan=rng.uniform(-.8,.8,(4,9))
    ref=[]
    for a,b,p in zip(h,g,plan,strict=True):
        res=minimize(lambda x:(.5*x@a@x+b@x, a@x+b),np.zeros(9),jac=True,
                     method="L-BFGS-B",bounds=list(zip(-1-p,1-p,strict=True)),
                     options={"ftol":1e-14,"gtol":1e-10,"maxiter":1000})
        assert res.success
        ref.append(res.x)
    make=lambda x:torch.tensor(x,device="cuda",dtype=torch.float64)
    x,residual=solve_box_qp(make(h),make(g),make(plan),iterations=500)
    assert max(residual.cpu().numpy()) < 1e-6
    np.testing.assert_allclose(x.cpu().numpy(),ref,atol=1e-5,rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_captured_mpc_replays_changed_inputs():
    from rov_mjlab.controllers.cuda_mpc import CapturedMPC, quadratic_batch, solve_box_qp
    cfg=load_config("configs/thibault_rov_provisional.yaml")
    gpu=CapturedMPC(cfg,2,iterations=100,trim=True)
    gen=torch.Generator(device="cuda").manual_seed(99)
    for scale in (.01,.03):
        initial=torch.randn((2,12),device="cuda",dtype=torch.float64,generator=gen)*scale
        plan=torch.randn((2,10,3),device="cuda",dtype=torch.float64,generator=gen)*scale
        targets=torch.randn((2,10,10),device="cuda",dtype=torch.float64,generator=gen)*scale
        prev=torch.zeros((2,3),device="cuda",dtype=torch.float64)
        trim=torch.zeros((2,10),device="cuda",dtype=torch.float64)
        H,g,p=quadratic_batch(initial,plan,targets,cfg,prev,trim=trim)
        correction,residual=solve_box_qp(H,g,p.reshape(2,-1),iterations=100)
        expected=(p.reshape(2,-1)+correction).clamp(-1,1).reshape(2,10,3)
        actual,got=gpu.step(initial,plan,targets,prev,trim)
        torch.testing.assert_close(actual,expected,atol=1e-9,rtol=1e-9)
        torch.testing.assert_close(got,residual,atol=1e-9,rtol=1e-9)
