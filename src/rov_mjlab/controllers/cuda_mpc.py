"""Batched quadratic model for the relinearized moving-mass MPC."""
import torch

from rov_mjlab.controllers.cuda_predictor import reduced_step

_QUADRATIC_CONSTANTS = {}


def quadratic_batch(initial, plan, targets, cfg, previous_action, *, lag=0.0, trim=None, trim_weight=40.0):
    """Match MPCController._quadratic for a batch of independent plans."""
    batch, horizon, _ = plan.shape
    dtype, device = plan.dtype, plan.device
    eye = torch.eye(15, dtype=dtype, device=device) * 1e-5
    state = initial.clone()
    plan = plan.clone()
    sensitivity = torch.zeros((batch, 12, horizon * 3), dtype=dtype, device=device)
    jacobians, residuals = [], []
    for i in range(horizon):
        action = plan[:, i]
        travel = .2 * cfg.rail_reference_slew_rate
        action[:, 2] = torch.maximum(torch.minimum(action[:, 2], (cfg.rail_range[1]-state[:, 11])/travel),
                                      (cfg.rail_range[0]-state[:, 11])/travel)
        point = torch.cat((state, action), dim=1)
        variants = torch.cat((point[:,None,:], point[:,None,:]+eye, point[:,None,:]-eye), dim=1)
        predicted = reduced_step(variants[:,:,:12], variants[:,:,12:], cfg, .2, lag)
        following = predicted[:,0]
        deriv = ((predicted[:,1:16]-predicted[:,16:])/2e-5).transpose(1,2)
        for j in range(3):
            plus = (predicted[:,13+j]-following)/1e-5
            minus = (following-predicted[:,28+j])/1e-5
            deriv[:,:,12+j] = torch.where((action[:,j]>=1-1e-5)[:,None],minus,
                torch.where((action[:,j]<=-1+1e-5)[:,None],plus,deriv[:,:,12+j]))
        sensitivity = deriv[:,:,:12] @ sensitivity
        sensitivity[:,:,3*i:3*i+3] += deriv[:,:,12:]
        residual = following[:,:10]-targets[:,i]
        residual[:,6] = torch.remainder(residual[:,6]+torch.pi,2*torch.pi)-torch.pi
        jacobians.append(sensitivity[:,:10].clone())
        residuals.append(residual)
        state = following
    key = (horizon, device, dtype)
    if key not in _QUADRATIC_CONSTANTS:
        weights = torch.tensor([60,60,250,6,6,25,.8,.10,.2,.12],device=device,dtype=dtype).repeat(horizon,1)
        weights[-1] *= 2
        action_weights = torch.tensor([.18,.18,.03],device=device,dtype=dtype).repeat(horizon)
        shift = torch.eye(horizon*3,dtype=dtype,device=device)
        shift[3:,:-3] -= torch.eye(horizon*3-3,dtype=dtype,device=device)
        penalty = torch.diag(action_weights)+.5*shift.T@shift
        _QUADRATIC_CONSTANTS[key] = weights.sqrt(), penalty
    root_weights, penalty = _QUADRATIC_CONSTANTS[key]
    jac = torch.stack(jacobians,dim=1)
    residual = torch.stack(residuals,dim=1)
    matrix=(jac*root_weights[None,:,:,None]).reshape(batch,horizon*10,horizon*3)
    weighted=(residual*root_weights).reshape(batch,horizon*10,1)
    H=matrix.transpose(1,2)@matrix+penalty
    g=(matrix.transpose(1,2)@weighted).squeeze(-1)+plan.reshape(batch,-1)@penalty
    g[:,:3]-=.5*previous_action
    if trim is not None:
        A=torch.tril(torch.ones((horizon,horizon),device=device,dtype=dtype))*.2*cfg.rail_reference_slew_rate
        delta=initial[:,11,None]+plan[:,:,2]@A.T-trim
        H[:,2::3,2::3]+=trim_weight*(A.T@A)
        g[:,2::3]+=trim_weight*(delta@A)
    return H,g,plan


def solve_box_qp(H, g, plan, iterations=300):
    """Solve batched convex box QPs with accelerated projected gradient.

    The returned residual is the infinity norm of the projected gradient.
    The caller must check it before relying on the approximate solution.
    """
    if iterations < 1:
        raise ValueError("iterations must be positive")
    lower, upper = -1.0-plan, 1.0-plan
    lipschitz = H.abs().sum(dim=2).amax(dim=1).clamp_min(1e-12)
    step = 1.0/lipschitz[:,None]
    x = torch.zeros_like(g)
    y = x.clone()
    momentum = 1.0
    for _ in range(iterations):
        grad = torch.bmm(H,y.unsqueeze(-1)).squeeze(-1)+g
        candidate = torch.clamp(y-step*grad,min=lower,max=upper)
        new_momentum = (1+(1+4*momentum**2)**.5)/2
        y = candidate+((momentum-1)/new_momentum)*(candidate-x)
        x, momentum = candidate, new_momentum
    grad = torch.bmm(H,x.unsqueeze(-1)).squeeze(-1)+g
    residual = (x-torch.clamp(x-grad,min=lower,max=upper)).abs().amax(dim=1)
    return x, residual


class CapturedMPC:
    """Replay the same MPC quadratic and box solver without CPU transfers.

    Inputs and outputs remain on the CUDA device. The caller owns plant state,
    sensor history and warm-start shifting, and must inspect solver residuals.
    """

    def __init__(self, cfg, batch, horizon=10, lag=0.0, iterations=300, trim=False):
        self.cfg, self.batch, self.horizon = cfg, batch, horizon
        dtype, device = torch.float64, torch.device("cuda")
        self.initial = torch.zeros((batch, 12), dtype=dtype, device=device)
        self.plan = torch.zeros((batch, horizon, 3), dtype=dtype, device=device)
        self.targets = torch.zeros((batch, horizon, 10), dtype=dtype, device=device)
        self.previous = torch.zeros((batch, 3), dtype=dtype, device=device)
        self.trim = torch.zeros((batch, horizon), dtype=dtype, device=device) if trim else None
        def compute():
            H,g,p = quadratic_batch(self.initial,self.plan,self.targets,cfg,self.previous,lag=lag,trim=self.trim)
            correction,residual = solve_box_qp(H,g,p.reshape(batch,-1),iterations)
            return p,correction,residual
        compute()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.base,self.correction,self.residual = compute()
        torch.cuda.synchronize()

    def step(self, initial, plan, targets, previous, trim=None):
        self.initial.copy_(initial)
        self.plan.copy_(plan)
        self.targets.copy_(targets)
        self.previous.copy_(previous)
        if self.trim is not None:
            if trim is None:
                raise ValueError("trim targets are required")
            self.trim.copy_(trim)
        elif trim is not None:
            raise ValueError("this graph does not accept trim targets")
        self.graph.replay()
        updated = (self.base.reshape(self.batch,-1)+self.correction).clamp(-1,1)
        return updated.reshape(self.batch,self.horizon,3),self.residual
