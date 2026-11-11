"""Exercise the research API. Scripted excitation is NOT a tracking controller."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from rov_mjlab.experiments import Pulse, TrialCfg, run_trial, save_trial
from rov_mjlab.params import load_config
from rov_mjlab.references import Maneuver
from rov_mjlab.scenarios import Command
from rov_mjlab.sensors import SensorCfg


def excitation(observation, reference, rail_center, rail_amplitude):
    t = observation["time_s"]
    # Fixed inputs deliberately independent of truth, current and future pushes.
    return Command(
        0.35 + 0.1 * np.sin(t),
        0.35 - 0.1 * np.sin(t),
        rail_center + rail_amplitude * np.sin(0.6 * t),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/generic_rov.yaml")
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    vehicle = load_config(args.config)
    rail_center = sum(vehicle.rail_range) / 2
    rail_amplitude = 0.4 * (vehicle.rail_range[1] - vehicle.rail_range[0])
    settings = TrialCfg(
        duration_s=args.duration,
        command_delay_s=0.04,
        sensors=SensorCfg(
            position_delay_s=0.08,
            position_std_m=0.005,
            attitude_std_rad=0.005,
            encoder_std_m=0.0005,
        ),
        current_world_m_s=(0.0, 0.08, 0.0),
        pulses=(Pulse(6.0, 0.2, (0.0, 3.0, 0.0)),),
    )
    trial = run_trial(
        vehicle,
        settings,
        Maneuver(depth_m=-vehicle.initial_position[2]),
        lambda observation, reference: excitation(
            observation, reference, rail_center, rail_amplitude
        ),
        controller_name="scripted-excitation-not-tracking",
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or Path("outputs") / f"{stamp}_research_smoke"
    save_trial(trial, output)
    print(trial.metrics())
    print(f"Saved research-interface smoke test: {output}")
    return 0 if trial.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
