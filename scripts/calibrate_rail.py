"""Fit and validate a first-order rail predictor using separate simulated runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from rov_mjlab.params import load_config
from rov_mjlab.scenarios import Command
from rov_mjlab.sim.cpu_backend import CpuROV


def collect(vehicle, targets, motor):
    plant = CpuROV(vehicle)
    rows = []
    for duration, target in targets:
        for _ in range(round(duration * vehicle.control_hz)):
            plant.step(Command(motor, motor, target))
            state = plant.state()
            rows.append((state["rail_reference_m"], state["rail_position_m"]))
    return np.asarray(rows)


def predict(reference, initial, dt, tau):
    output = np.empty(len(reference))
    value = initial
    alpha = -np.expm1(-dt / tau) if tau else 1.0
    for index, target in enumerate(reference):
        value += alpha * (target - value)
        output[index] = value
    return output


def horizon_error(samples, dt, tau, horizon_s):
    steps = round(horizon_s / dt)
    errors = []
    for start in range(0, len(samples) - steps, steps):
        prediction = predict(samples[start + 1:start + steps + 1, 0], 0.0, dt, tau)
        # Reinitialize each forecast from the observed carriage position.
        alpha = -np.expm1(-dt / tau) if tau else 1.0
        prediction += samples[start, 1] * (1 - alpha) ** np.arange(1, steps + 1)
        errors.append(prediction[-1] - samples[start + steps, 1])
    return float(np.sqrt(np.mean(np.square(errors)))) if errors else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/thibault_rov_provisional.yaml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    vehicle = load_config(args.config)
    sequences = {
        "fit": ([(2, 0.02), (3, -0.02), (2, 0.0)], 0.0),
        "held_out_reversal": ([(3, -0.03), (3, 0.03)], 0.0),
        "held_out_forward": ([(2, 0.025), (3, -0.025)], 0.15),
    }
    data = {name: collect(vehicle, *spec) for name, spec in sequences.items()}
    dt = 1 / vehicle.control_hz
    fit = data["fit"]

    def error(tau, samples):
        prediction = predict(samples[:, 0], 0.0, dt, tau)
        return float(np.sqrt(np.mean((prediction - samples[:, 1]) ** 2)))

    result = minimize_scalar(lambda tau: error(tau, fit), bounds=(0.001, 3.0), method="bounded")
    args.output.mkdir(parents=True, exist_ok=False)
    for name, samples in data.items():
        np.savez(args.output / f"{name}.npz", reference_m=samples[:, 0], position_m=samples[:, 1])
    report = {
        "config": args.config, "dt_s": dt, "tau_s": float(result.x),
        "fit_success": bool(result.success),
        "rmse_m": {name: {"fitted": error(result.x, samples), "slew_only": error(0, samples),
                           "fixed_0_25": error(0.25, samples)} for name, samples in data.items()},
        "held_out_horizon_rmse_m": {
            name: {str(horizon): horizon_error(samples, dt, result.x, horizon)
                   for horizon in (0.2, 2.0)}
            for name, samples in data.items() if name != "fit"
        },
        "note": "Simulated servo response, not physical identification. Sequences are independent.",
    }
    (args.output / "calibration.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
