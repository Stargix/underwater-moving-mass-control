"""Prepare the cruise envelope and constructive 3D reference witnesses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import mujoco
import numpy as np
from scipy.optimize import root
from scipy.spatial.transform import Rotation
from rov_mjlab.controllers.mpc_predictor import ReducedPredictor
from rov_mjlab.params import load_config
from rov_mjlab.scenarios import Command
from rov_mjlab.sim.cpu_backend import CpuROV

CONFIG = "configs/thibault_rov_provisional.yaml"
OUT = Path("outputs/cruise-preparation-v1")
# Horizontal speeds near cruise in the nominal model, identified during audit.
MOTORS = (.175, .335, .546)
TOL = {"transverse_m": .05, "vertical_m": .04}
# (name, partition, description, carriage excursion, differential thrust schedule).
MISSIONS = (
    ("level_cruise", "development", "Straight depth holding", 0., ()),
    ("straight_dive", "development", "Straight descent and recovery to level speed", .018, ()),
    ("level_turn", "development", "Isolated yaw demand", 0., ((5., 15., .065),)),
    ("curved_dive", "development", "Simultaneous yaw and descent", .018, ((5., 15., .065),)),
    ("curved_near_stop", "frontier", "Combined maneuver near forward rail travel limit", .038, ((5., 15., .065),)),
    ("s_dive", "reserved", "Alternating turns across one descent", .024,
     ((4., 11., -.068), (12., 20., .076))),
)

def vehicle(profile):
    cfg = load_config(CONFIG)
    if profile == "nominal":
        return cfg
    if profile == "slow_rate":
        return load_config("configs/charlie_sensitivity_slew_only.yaml")
    if profile == "soft_servo":
        return load_config("configs/charlie_sensitivity_servo_only.yaml")
    if profile == "short_stroke":
        return replace(cfg, rail_range=(-.050, .050))
    raise ValueError(profile)

def init_cruise(cfg, speed=.18):
    """Solve the planar level trim, then initialize all physical states consistently."""
    predictor = ReducedPredictor(cfg)
    def residual(x):
        rail, motor, pitch = x
        s = np.array([0, 0, 0, speed, 0, 0, 0, pitch, 0, 0, rail, rail])
        return (predictor.step(s, [motor, motor, 0], .02) - s)[[3, 5, 8]] / .02
    result = root(residual, [.028, .327, .11])
    rail, motor, pitch = result.x
    if (not result.success or np.max(np.abs(result.fun)) > 1e-7
            or not cfg.rail_range[0] <= rail <= cfg.rail_range[1]
            or abs(motor) > 1):
        raise ValueError("No bounded level trim was found")
    sim = CpuROV(cfg)
    qpos = sim.model.qpos0.copy()
    qpos[3:7] = Rotation.from_euler("y", pitch).as_quat(scalar_first=True)
    qpos[sim.rail_qpos_id] = rail
    qvel = np.zeros(sim.model.nv)
    qvel[0] = speed
    sim.reset(qpos=qpos, qvel=qvel)
    return sim, float(motor), float(rail)

def window(t, start, end, ramp=2.):
    def step(x):
        s = np.clip(x / ramp, 0., 1.)
        return s**3 * (10 - 15*s + 6*s*s)
    return float(step(t-start) - step(t-(end-ramp)))

def mission_plan(cfg, spec):
    _, _, _, excursion, turns = spec
    sim, motor, rail = init_cruise(cfg)
    ticks = round(24 * cfg.control_hz)
    commands = np.array([
        [motor-delta, motor+delta, rail+excursion*window(t, 4., 19., 5.)]
        for i in range(ticks)
        for t in [i / cfg.control_hz]
        for delta in [sum(d * window(t, start, end) for start,end,d in turns)]
    ])
    return sim, commands

def rollout(sim, commands):
    cfg = sim.cfg
    qpos0, qvel0 = sim.data.qpos.copy(), sim.data.qvel.copy()
    if np.max(np.abs(commands[:, :2])) > 1 or np.any(commands[:, 2] < cfg.rail_range[0]) or np.any(commands[:, 2] > cfg.rail_range[1]):
        raise ValueError("Plan exceeds declared input authority")
    states = [sim.state()]
    for command in commands:
        sim.step(Command(*command))
        states.append(sim.state())
    return {
        "time_s": np.array([s["time_s"] for s in states]),
        "position_m": np.array([s["position_world_m"] for s in states]),
        "velocity_m_s": np.array([s["linear_velocity_world_m_s"] for s in states]),
        "rpy_rad": np.array([s["roll_pitch_yaw_rad"] for s in states]),
        "rail_m": np.array([s["rail_position_m"] for s in states]),
        "rail_reference_m": np.array([s["rail_reference_m"] for s in states]),
        "commands": commands,
        "qpos0": qpos0,
        "qvel0": qvel0,
    }

def measure(job):
    profile, common, differential, level = job
    cfg = vehicle(profile)
    sim, _, _ = init_cruise(cfg)
    rail = level * cfg.rail_range[1]
    log = rollout(sim, np.tile([common-differential, common+differential, rail],
                              (round(20*cfg.control_hz), 1)))
    t = log["time_s"]
    v = log["velocity_m_s"]
    yaw = np.unwrap(log["rpy_rad"][:, 2])
    ydot = np.gradient(yaw, t)
    middle, last = (t >= 14) & (t < 17), t >= 17
    outputs = np.c_[np.linalg.norm(v[:, :2], axis=1), -v[:, 2], ydot, log["rail_m"]]
    a, b = outputs[middle].mean(axis=0), outputs[last].mean(axis=0)
    tolerance = [.003, .002, .025, .001]
    std = outputs[last].std(axis=0)
    steady = bool(np.all(np.abs(a-b) < tolerance) and np.all(std < tolerance))
    return dict(profile=profile, common=common, differential=differential, rail_target_m=rail,
                speed_m_s=b[0], descent_m_s=b[1], yaw_rate_rad_s=b[2],
                rail_m=b[3], steady=steady, final_block_std=std.tolist(),
                block_difference=np.abs(a-b).tolist()), log

def actuator_probe(profile):
    cfg = vehicle(profile)
    sim, motor, trim = init_cruise(cfg)
    goal = min(trim + .020, cfg.rail_range[1])
    commands = np.repeat([[motor, motor, trim], [motor, motor, goal], [motor, motor, trim]],
                         [round(cfg.control_hz), round(4*cfg.control_hz), round(4*cfg.control_hz)], axis=0)
    trace = rollout(sim, commands)
    dt = 1/cfg.control_hz
    return {
        "profile": profile, "range_m": list(cfg.rail_range),
        "rate_setting_m_s": cfg.rail_reference_slew_rate, "servo_kp": cfg.rail_kp,
        "ref_peak_m_s": float(np.max(np.abs(np.diff(trace["rail_reference_m"]))) / dt),
        "joint_peak_m_s": float(np.max(np.abs(np.diff(trace["rail_m"]))) / dt),
        "max_ref_joint_gap_m": float(np.max(np.abs(trace["rail_reference_m"]-trace["rail_m"]))),
        "step_m": goal-trim,
    }, trace

def mission_job(spec):
    name, partition, label, _, _ = spec
    cfg = vehicle("nominal")
    sim, plan = mission_plan(cfg, spec)
    out = rollout(sim, plan)
    replay_sim = CpuROV(cfg)
    replay_sim.reset(qpos=out["qpos0"], qvel=out["qvel0"])
    replay = rollout(replay_sim, plan)
    error = np.linalg.norm(replay["position_m"] - out["position_m"], axis=1)
    t = out["time_s"]
    s = out["position_m"]
    speeds = np.linalg.norm(out["velocity_m_s"][:, :2], axis=1)
    # Check the vehicle actually descends and turns where the reference claims to do so.
    drop = float(s[0, 2] - np.min(s[:, 2]))
    angle = float(np.ptp(np.unwrap(out["rpy_rad"][:, 2])))
    rail_margin = float(cfg.rail_range[1] - max(out["rail_reference_m"]))
    rate = np.max(np.abs(np.diff(out["rail_reference_m"])))*cfg.control_hz
    valid = bool(np.max(error) <= 1e-8 and speeds.min() > .12
                 and ("dive" not in name or drop > .08)
                 and (not spec[-1] or angle > .3))
    if not valid:
        raise ValueError(f"Reference {name} does not meet its declared properties")
    return {"case": name, "partition": partition, "description": label,
            "duration_s": float(t[-1]), "path_length_m": float(np.linalg.norm(np.diff(s,axis=0),axis=1).sum()),
            "max_descent_m": drop, "max_descent_m_s": float(np.max(-out["velocity_m_s"][:,2])),
            "minimum_horizontal_speed_m_s": float(speeds.min()), "yaw_span_deg": float(np.degrees(angle)),
            "rail_travel_margin_m": rail_margin, "reference_peak_slew_m_s": float(rate),
            "motor_command_peak": float(np.abs(plan[:, :2]).max()),
            "replay_peak_error_m": float(error.max()),
            "acceleration_or_stop_task": False, "verified_in": "nominal CPU MuJoCo"}, out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    profiles = ("nominal", "slow_rate", "soft_servo", "short_stroke")
    # The turning set samples both signs, including both trim extremes.
    jobs = [(profile,m,0.,r) for profile in profiles for m in MOTORS for r in (-1,0,1)]
    jobs.extend(("nominal",m,d,r) for m in (.335,.546) for d in (-.08,.08) for r in (-1,0,1))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        measures=list(pool.map(measure,jobs))
        probes=list(pool.map(actuator_probe, profiles))
        missions=list(pool.map(mission_job,MISSIONS))
    report = {"config": CONFIG, "config_sha256": hashlib.sha256(Path(CONFIG).read_bytes()).hexdigest(),
              "numpy": np.__version__, "mujoco": mujoco.__version__, "tolerances_proposed": TOL,
              "profiles": {profile: {"rail_range_m": list(vehicle(profile).rail_range),
                  "reference_slew_m_s": vehicle(profile).rail_reference_slew_rate,
                  "servo_kp_n_m": vehicle(profile).rail_kp} for profile in profiles},
              "envelope": [], "actuator_probes": [data for data,_ in probes],
              "missions": [data for data,_ in missions]}
    envelope_path = args.output / "envelope"
    envelope_path.mkdir()
    for idx, (info, data) in enumerate(measures):
        file = envelope_path / f"{idx:02d}.npz"
        np.savez_compressed(file, **data)
        report["envelope"].append({**info, "trace": str(file.relative_to(args.output))})
    cfg = vehicle("nominal")
    for duration in (16, 12):
        t = np.linspace(0., 24., round(24*cfg.control_hz)+1)
        s = np.clip((t-4)/duration, 0., 1.)
        depth = .25*s**3*(10-15*s+6*s*s)
        speed = .25*30*s**2*(1-s)**2/duration
        position = np.asarray(cfg.initial_position) + np.column_stack((.18*t, np.zeros_like(t), -depth))
        velocity = np.column_stack((np.full_like(t,.18), np.zeros_like(t), -speed))
        case = f"stress_dive_{duration}s"
        np.savez_compressed(args.output / f"{case}.npz", time_s=t, position_m=position,
                            velocity_m_s=velocity)
        report["missions"].append({"case": case, "partition": "stress",
            "verified_in": None, "duration_s": 24., "max_descent_m": .25,
            "max_descent_m_s": float(max(speed)), "description": "Analytic demand; no feasibility witness"})
    for info, data in probes:
        np.savez_compressed(args.output / f"actuator_{info['profile']}.npz", **data)
    for info, data in missions:
        np.savez_compressed(args.output / f"{info['case']}.npz", **data)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(measures)} envelope runs, {len(probes)} actuator probes, {len(missions)} reference witnesses.")
    print(f"{sum(row['steady'] for row,_ in measures)}/{len(measures)} satisfy the settling check.")
    for info,_ in missions:
        print(info["case"], round(info["max_descent_m"],3), round(info["yaw_span_deg"],1),
              "trim margin mm",round(1000*info["rail_travel_margin_m"],1))

if __name__ == "__main__":
    main()
