from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class ThrusterCfg:
    position: tuple[float, float, float]
    direction: tuple[float, float, float]


@dataclass(frozen=True)
class ROVCfg:
    mass: float
    moving_mass: float
    volume: float
    water_density: float
    gravity: float
    buoyancy_center: tuple[float, float, float]
    radii: tuple[float, float, float]
    total_inertia: tuple[float, float, float]
    moving_dimensions: tuple[float, float, float]
    rail_range: tuple[float, float]
    rail_reference_slew_rate: float
    rail_kp: float
    rail_kv: float
    rail_max_force: float
    thrusters: tuple[ThrusterCfg, ...]
    added_mass: tuple[float, ...]
    drag_linear_v: tuple[float, float, float]
    drag_quadratic_v: tuple[float, float, float]
    drag_linear_w: tuple[float, float, float]
    drag_quadratic_w: tuple[float, float, float]
    current: tuple[float, float, float]
    timestep: float
    control_hz: float
    initial_position: tuple[float, float, float]
    initial_yaw: float
    pool_depth: float
    seed: int
    provenance: dict[str, Any]
    added_mass_model: str = "fossen_diagonal_generalized_inertia"
    actuation_model: str = "benzon2022_t200"
    thrust_command_knots: tuple[float, ...] = ()
    thrust_force_knots: tuple[float, ...] = ()
    visual_mesh_path: str | None = None
    visual_mesh_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    visual_mesh_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    visual_mesh_rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    visual_mesh_opacity: float = 1.0

    @property
    def base_mass(self) -> float:
        return self.mass - self.moving_mass

    @property
    def moving_inertia(self) -> np.ndarray:
        x, y, z = self.moving_dimensions
        return self.moving_mass / 12 * np.array([y * y + z * z, x * x + z * z, x * x + y * y])

    @property
    def base_inertia(self) -> np.ndarray:
        return np.asarray(self.total_inertia) - self.moving_inertia


def resolved_config(path: str | Path, seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    path = Path(path).resolve()
    if path in seen:
        raise ValueError("Config inheritance cycle")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    base = resolved_config(path.parent / parent, seen | {path})

    def merge(a, b):
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(a.get(k), dict):
                merge(a[k], v)
            else:
                a[k] = v

    merge(base, raw)
    return base


def _tuple(values) -> tuple[float, float, float]:
    if len(values) != 3 or not np.isfinite(values).all():
        raise ValueError("Expected a finite three-vector")
    return tuple(float(v) for v in values)


def load_config(path: str | Path, *, visual_mesh_base: str | Path | None = None) -> ROVCfg:
    config_path = Path(path).resolve()
    raw = resolved_config(config_path)
    r, h, s = raw["robot"], raw["hydrodynamics"], raw["simulation"]
    rail = r.get("moving_mass", {})
    actuation = raw["actuation"]
    visual = raw.get("geometry", {}).get("visual", {})
    visual_mesh = visual.get("mesh")
    if visual_mesh is not None:
        mesh_base = Path(visual_mesh_base).resolve() if visual_mesh_base else config_path.parent
        visual_mesh = (mesh_base / visual_mesh).resolve()
        if not visual_mesh.is_file():
            raise FileNotFoundError(f"Visual mesh not found: {visual_mesh}")
    visual_scale = _tuple(visual.get("scale", [1, 1, 1]))
    visual_offset = _tuple(visual.get("offset_m", [0, 0, 0]))
    visual_rotation_deg = _tuple(visual.get("rotation_deg", [0, 0, 0]))
    visual_opacity = float(visual.get("opacity", 1.0))
    if min(visual_scale) <= 0:
        raise ValueError("Visual mesh scale must be positive")
    if not np.isfinite(visual_opacity) or not 0 <= visual_opacity <= 1:
        raise ValueError("Visual mesh opacity must be between 0 and 1")
    if h["model"] != "benzon2022_fossen":
        raise ValueError("Unsupported hydrodynamics model; legacy synthetic model has been retired")
    if actuation["model"] not in ("benzon2022_t200", "piecewise_static"):
        raise ValueError(f"Unsupported actuation model {actuation['model']!r}")
    command_knots = tuple(float(v) for v in actuation.get("command_knots", ()))
    force_knots = tuple(float(v) for v in actuation.get("force_knots_n", ()))
    if actuation["model"] == "piecewise_static":
        if (
            len(command_knots) < 3
            or len(command_knots) != len(force_knots)
            or not np.isfinite((*command_knots, *force_knots)).all()
            or not np.all(np.diff(command_knots) > 0)
            or not np.all(np.diff(force_knots) > 0)
            or command_knots[0] > -1
            or command_knots[-1] < 1
            or not np.isclose(np.interp(0, command_knots, force_knots), 0)
        ):
            raise ValueError(
                "Static thrust map needs increasing knots spanning [-1, 1] and zero at neutral"
            )
        if actuation.get("response") != "instantaneous_unidentified":
            raise ValueError("A static thrust map must explicitly declare its unidentified response")
    elif command_knots or force_knots:
        raise ValueError("Thrust knots are only valid for piecewise_static actuation")
    cfg = ROVCfg(
        mass=float(r["mass_kg"]),
        moving_mass=float(rail.get("mass_kg", 0)),
        volume=float(r["displaced_volume_m3"]),
        water_density=float(r["water_density_kg_m3"]),
        gravity=float(r["gravity_m_s2"]),
        buoyancy_center=_tuple(r["buoyancy_center_body_m"]),
        radii=_tuple(r["hull_half_extents_m"]),
        total_inertia=_tuple(r["inertia_diagonal_kg_m2"]),
        moving_dimensions=_tuple(rail.get("dimensions_m", [0, 0, 0])),
        rail_range=tuple(float(v) for v in rail.get("range_m", [0, 0])),
        rail_reference_slew_rate=float(rail.get("reference_slew_m_s", 0)),
        rail_kp=float(rail.get("servo_kp_n_m", 0)),
        rail_kv=float(rail.get("servo_kv_n_s_m", 0)),
        rail_max_force=float(rail.get("servo_max_force_n", 0)),
        thrusters=tuple(_thruster(t) for t in raw["thrusters"]),
        added_mass=tuple(float(v) for v in h["added_mass_diagonal"]),
        drag_linear_v=_tuple(h["linear_translation_n_per_m_s"]),
        drag_quadratic_v=_tuple(h["quadratic_translation_n_per_m2_s2"]),
        drag_linear_w=_tuple(h["linear_rotation_nm_per_rad_s"]),
        drag_quadratic_w=_tuple(h["quadratic_rotation_nm_per_rad2_s2"]),
        current=_tuple(h["current_world_m_s"]),
        timestep=float(s["timestep_s"]),
        control_hz=float(s["control_hz"]),
        initial_position=_tuple(s["initial_position_world_m"]),
        initial_yaw=float(s["initial_yaw_rad"]),
        pool_depth=float(s["pool_depth_m"]),
        seed=int(s["seed"]),
        provenance=raw["provenance"],
        actuation_model=actuation["model"],
        thrust_command_knots=command_knots,
        thrust_force_knots=force_knots,
        visual_mesh_path=visual_mesh.as_posix() if visual_mesh is not None else None,
        visual_mesh_scale=visual_scale,
        visual_mesh_offset=visual_offset,
        visual_mesh_rotation_deg=visual_rotation_deg,
        visual_mesh_opacity=visual_opacity,
    )
    scalars = (
        cfg.mass,
        cfg.moving_mass,
        cfg.volume,
        cfg.water_density,
        cfg.gravity,
        cfg.rail_reference_slew_rate,
        cfg.rail_kp,
        cfg.rail_kv,
        cfg.rail_max_force,
        cfg.timestep,
        cfg.control_hz,
        cfg.initial_yaw,
        cfg.pool_depth,
    )
    if not np.isfinite(scalars).all() or cfg.moving_mass < 0:
        raise ValueError("Physical and timing parameters must be finite; masses nonnegative")
    if (
        cfg.mass <= cfg.moving_mass
        or min(cfg.volume, cfg.water_density, cfg.gravity, cfg.timestep, cfg.control_hz) <= 0
    ):
        raise ValueError("Invalid mass, displaced volume, density or timestep")
    if min(cfg.base_inertia) <= 0 or 2 * max(cfg.base_inertia) >= sum(cfg.base_inertia):
        raise ValueError("Hull inertia must be positive and obey triangle inequalities")
    if len(cfg.added_mass) != 6 or not np.isfinite(cfg.added_mass).all() or min(cfg.added_mass) < 0:
        raise ValueError("Added mass must be six nonnegative diagonal entries")
    if (
        min((*cfg.drag_linear_v, *cfg.drag_linear_w, *cfg.drag_quadratic_v, *cfg.drag_quadratic_w))
        < 0
    ):
        raise ValueError("Damping magnitudes must be nonnegative")
    if not np.isclose(1 / cfg.control_hz / cfg.timestep, round(1 / cfg.control_hz / cfg.timestep)):
        raise ValueError("Control period must contain an integer number of physics steps")
    if cfg.timestep > 1 / cfg.control_hz or min(cfg.radii) <= 0 or cfg.pool_depth <= 0:
        raise ValueError("Invalid hull bounds, pool depth or physics/control periods")
    if (
        len(cfg.rail_range) != 2
        or not np.isfinite(cfg.rail_range).all()
        or min(cfg.rail_kp, cfg.rail_kv) < 0
    ):
        raise ValueError("Invalid carriage limits or feedback gains")
    if cfg.moving_mass > 0 and (
        cfg.rail_range[0] >= cfg.rail_range[1]
        or min(cfg.rail_reference_slew_rate, cfg.rail_max_force) <= 0
    ):
        raise ValueError("Invalid moving-mass rail")
    if cfg.moving_mass > 0 and (
        min(cfg.moving_dimensions) <= 0
        or max(abs(x) for x in cfg.rail_range) + cfg.moving_dimensions[0] / 2 > cfg.radii[0]
    ):
        raise ValueError("Moving mass must fit inside the hull at both rail endpoints")
    if not cfg.thrusters or any(
        not np.isclose(np.linalg.norm(t.direction), 1) for t in cfg.thrusters
    ):
        raise ValueError("Thruster directions must be unit vectors")
    return cfg


def _thruster(t) -> ThrusterCfg:
    if "position_body_m" in t:
        return ThrusterCfg(_tuple(t["position_body_m"]), _tuple(t["direction_body"]))

    def convert(seed, angle):
        c, s = np.cos(angle), np.sin(angle)
        rotated = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ seed
        return _tuple(rotated * [1, -1, -1])  # paper FRD -> local FLU, a proper rotation.

    return ThrusterCfg(
        convert(t["position_seed_frd_m"], t["position_angle_rad"]),
        convert(t["direction_seed_frd"], t["direction_angle_rad"]),
    )
