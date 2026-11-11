from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Command:
    left: float = 0.0
    right: float = 0.0
    rail_position: float = 0.0
    push_world_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    current_world_m_s: tuple[float, float, float] | None = None
    thruster_commands: tuple[float, ...] | None = None
    wrench_body: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def __post_init__(self):
        for value, size, name in (
            ((self.left, self.right, self.rail_position), 3, "actuators"),
            (self.push_world_n, 3, "push"),
            (self.wrench_body, 6, "wrench"),
        ):
            array = np.asarray(value, dtype=float)
            if array.shape != (size,) or not np.isfinite(array).all():
                raise ValueError(f"Command {name} must be a finite {size}-vector")
        if self.current_world_m_s is not None:
            current = np.asarray(self.current_world_m_s, dtype=float)
            if current.shape != (3,) or not np.isfinite(current).all():
                raise ValueError("Current must be a finite world-frame three-vector")


def motor_commands(command: Command, cfg):
    import numpy as np

    if command.thruster_commands is not None:
        u = np.asarray(command.thruster_commands, dtype=float)
    elif len(cfg.thrusters) == 2:
        u = np.array([command.left, command.right])
    elif command.left == 0 and command.right == 0:
        u = np.zeros(len(cfg.thrusters))
    else:
        raise ValueError("Use thruster_commands for an eight-thruster reference vehicle")
    if u.shape != (len(cfg.thrusters),) or not np.isfinite(u).all():
        raise ValueError("Motor commands must be finite and match the configured motor count")
    return np.clip(u, -1, 1)


def scenario_command(scenario: str, t: float, cfg, state=None) -> Command:
    if scenario == "showcase":
        from .showcase import showcase_command

        if state is None:
            raise ValueError("showcase requires the current simulated state")
        return showcase_command(t, cfg, state)
    if len(cfg.thrusters) == 2:
        return command_for(scenario, t, cfg)
    import numpy as np

    from .marine.thrusters import allocation_matrix, invert_force

    if scenario == "current-push":
        return command_for(scenario, t)
    if scenario == "pitch-dive":
        raise ValueError(
            "pitch-dive requires a two-thruster moving-mass profile, such as "
            "configs/thibault_rov_provisional.yaml"
        )
    if scenario == "rail-characterization":
        raise ValueError("rail-characterization requires a two-thruster moving-mass profile")
    # Scripted motor allocation, not an autonomous tracking controller.
    wrench = np.array([15.0, 0.0, 0.0, 0.0, 0.0, -1.2 if 2 <= t < 6 else 0.0])
    if t >= 7.5:
        wrench[:] = 0
    forces = np.linalg.pinv(allocation_matrix(cfg)) @ wrench
    return Command(thruster_commands=tuple(invert_force(forces, cfg)))


def command_for(scenario: str, t: float, cfg=None) -> Command:
    if scenario == "forward-turn":
        if t < 2.0:
            return Command(0.65, 0.65)
        if t < 4.0:
            return Command(0.70, 0.25)
        if t < 5.5:
            return Command(0.75, -0.45)
        if t < 7.5:
            return Command(0.45, 0.70)
        return Command(0.0, 0.0)
    if scenario == "pitch-dive":
        if cfg is None or not cfg.moving_mass:
            raise ValueError("pitch-dive requires a configured moving mass")
        rail = cfg.rail_range[1] if 1.0 <= t < 5.0 else 0.0
        thrust = 0.50 if 2.2 <= t < 7.0 else 0.0
        return Command(thrust, thrust, rail)
    if scenario == "rail-characterization":
        if cfg is None or not cfg.moving_mass:
            raise ValueError("rail-characterization requires a configured moving mass")
        low, high = cfg.rail_range
        if t < 2.0:
            rail = 0.0
        elif t < 9.0:
            rail = high
        elif t < 20.0:
            rail = low
        else:
            rail = 0.0
        return Command(rail_position=rail)
    if scenario == "current-push":
        push = (0.0, 3.0, 0.0) if 3.0 <= t < 3.25 else (0.0, 0.0, 0.0)
        return Command(
            push_world_n=push,
            current_world_m_s=(0.0, 0.12, 0.0),
        )
    raise ValueError(f"Unknown scenario {scenario!r}")


SCENARIOS = (
    "forward-turn",
    "pitch-dive",
    "rail-characterization",
    "current-push",
    "showcase",
)
