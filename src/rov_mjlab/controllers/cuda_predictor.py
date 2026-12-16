"""Batched CUDA equivalent of the reduced prediction model."""
import torch

_CONSTANTS = {}


def reduced_step(state, action, cfg, dt, rail_lag_s=0.0):
    """Integrate with the same state ordering and substeps as ReducedPredictor."""
    x = state.clone()
    action = action.to(dtype=x.dtype, device=x.device)
    def tensor(value):
        key = (tuple(value) if not hasattr(value, "shape") or len(value.shape) == 1
               else (value.shape, value.tobytes()), x.dtype, x.device)
        if key not in _CONSTANTS:
            _CONSTANTS[key] = torch.as_tensor(value, dtype=x.dtype, device=x.device)
        return _CONSTANTS[key]
    added = tensor(cfg.added_mass)
    mass = cfg.mass + added[:3]
    inertia = tensor(cfg.total_inertia) + added[3:]
    linear_v, quadratic_v = tensor(cfg.drag_linear_v), tensor(cfg.drag_quadratic_v)
    linear_w, quadratic_w = tensor(cfg.drag_linear_w), tensor(cfg.drag_quadratic_w)
    knots, forces = tensor(cfg.thrust_command_knots), tensor(cfg.thrust_force_knots)
    if cfg.actuation_model != "piecewise_static":
        raise ValueError("CUDA predictor currently requires the piecewise-static thrust model")
    inputs = action[..., :2].clamp(knots[0], knots[-1])
    index = torch.searchsorted(knots.contiguous(), inputs.contiguous(), right=True).clamp(1, len(knots)-1)
    lower, upper = knots[index-1], knots[index]
    thrust = forces[index-1]+(inputs-lower)/(upper-lower)*(forces[index]-forces[index-1])
    from ..marine.thrusters import allocation_matrix
    wrench = thrust @ tensor(allocation_matrix(cfg)).T
    rate = cfg.rail_reference_slew_rate * action[..., 2]
    buoyancy = cfg.water_density * cfg.volume * cfg.gravity
    net_buoyancy = buoyancy-cfg.mass*cfg.gravity
    count = max(1, int(__import__("math").ceil(dt / .1)))
    h = dt/count
    for _ in range(count):
        yaw,pitch=x[...,6],x[...,7]
        cy,sy,cp,sp=torch.cos(yaw),torch.sin(yaw),torch.cos(pitch),torch.sin(pitch)
        z=torch.zeros_like(yaw)
        forward=torch.stack((cy*cp,sy*cp,-sp),dim=-1)
        lateral=torch.stack((-sy,cy,z),dim=-1)
        up=torch.stack((cy*sp,sy*sp,cp),dim=-1)
        axes=torch.stack((forward,lateral,up),dim=-1)
        body=(x[...,3:6].unsqueeze(-2) @ axes).squeeze(-2)
        omega=torch.stack((z,x[...,8],x[...,9]),dim=-1)
        momentum=added[:3]*body
        force=wrench[...,:3]-(linear_v+quadratic_v*body.abs())*body
        force=force+net_buoyancy*axes[...,2,:]
        force=force+added[:3]*torch.linalg.cross(omega,body,dim=-1)-torch.linalg.cross(omega,momentum,dim=-1)
        torque=wrench[...,3:]-(linear_w+quadratic_w*omega.abs())*omega
        torque=torque-torch.linalg.cross(body,momentum,dim=-1)-torch.linalg.cross(omega,added[3:]*omega,dim=-1)
        pitch_torque=torque[...,1]+cfg.moving_mass*cfg.gravity*x[...,10]*cp
        pitch_torque=pitch_torque-buoyancy*(cfg.buoyancy_center[2]*sp+cfg.buoyancy_center[0]*cp)
        vel=x[...,3:6]+h*(axes @ (force/mass).unsqueeze(-1)).squeeze(-1)
        pos=x[...,:3]+h*vel
        q=x[...,8]+h*pitch_torque/inertia[1]
        r=x[...,9]+h*torque[...,2]/inertia[2]
        yaw2=yaw+h*r/cp.clamp_min(.4)
        pitch2=pitch+h*q
        ref=(x[...,11]+h*rate).clamp(*cfg.rail_range)
        alpha=-__import__("math").expm1(-h/rail_lag_s) if rail_lag_s else 1.
        rail=x[...,10]+alpha*(ref-x[...,10])
        x=torch.cat((pos,vel,yaw2[...,None],pitch2[...,None],q[...,None],r[...,None],rail[...,None],ref[...,None]),dim=-1)
    return x
