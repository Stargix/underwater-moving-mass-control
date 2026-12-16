"""Compare local and nonlinear optimization on the same recorded observations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from rov_mjlab.controllers.mpc import MPCController, MPCSettings
from rov_mjlab.controllers.mpc_predictor import ReducedPredictor
from rov_mjlab.controllers.nmpc import NonlinearMPCController
from rov_mjlab.params import load_config
from rov_mjlab.spatial_benchmark import factorial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", type=Path)
    parser.add_argument("--config", default="configs/thibault_rov_provisional.yaml")
    parser.add_argument("--times", type=float, nargs="+", default=[10, 20, 30, 40])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.trial / "metadata.json").read_text())
    reference_metadata = metadata["reference"]
    turns, depths = reference_metadata["turns"], reference_metadata["depths"]
    if len(turns) != 1 or len(depths) != 1:
        raise ValueError("Use a combined factorial trial with one turn and one depth transition")
    phase = reference_metadata["name"]
    reference = factorial(turns[0][1], depths[0][1], depths[0][2],
                          turn_direction=1 if turns[0][2] > 0 else -1)[phase]
    observations = [json.loads(line) for line in (args.trial / "observations.jsonl").open()]
    observations = [row for row in observations if row.get("time_s") is not None]
    vehicle = load_config(args.config)
    settings = MPCSettings(max_iterations=60, solver_budget_s=2.0)
    rows = []
    for target_time in args.times:
        observation = min(observations, key=lambda row: abs(row["time_s"] - target_time))
        for tau in (0.0, 0.1751145493):
            local = MPCController(vehicle, settings=settings, predictor=ReducedPredictor(vehicle, tau))
            nonlinear = NonlinearMPCController(
                vehicle, settings=settings, predictor=ReducedPredictor(vehicle, tau)
            )
            for controller in (local, nonlinear):
                start = perf_counter()
                controller(observation, reference)
                elapsed = perf_counter() - start
                initial = controller._initial_state(observation)
                dt = settings.prediction_dt
                positions, velocities = controller._preview(
                    reference, observation["time_s"] + dt + np.arange(settings.horizon) * dt
                )
                targets = np.zeros((settings.horizon, 10))
                targets[:, :3], targets[:, 3:6] = positions, velocities
                heading = initial[6]
                for index, velocity in enumerate(velocities):
                    if np.linalg.norm(velocity[:2]) > 0.005:
                        heading = np.arctan2(velocity[1], velocity[0])
                    targets[index, 6] = heading
                # Before calling, rail reference equals the measured carriage position.
                initial[11] = initial[10]
                nonlinear.previous_action.fill(0)
                cost = nonlinear.rollout_cost(initial, targets, controller.plan)
                rows.append({"time_s": observation["time_s"], "tau_s": tau,
                             "controller": type(controller).__name__, "elapsed_s": elapsed,
                             "cost": cost, "status": controller.last_diagnostics["solver_status"]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump({"trial": str(args.trial), "results": rows}, out, indent=2)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
