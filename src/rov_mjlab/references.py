"""Smooth, time-indexed position references with explicit velocity and preview."""

from dataclasses import dataclass
from itertools import pairwise
from math import isfinite

import numpy as np

_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(24)


@dataclass(frozen=True)
class Maneuver:
    speed_m_s: float = 0.15
    turn_amplitude_m: float = 0.4
    depth_amplitude_m: float = 0.25
    period_s: float = 20.0
    phase_rad: float = 0.0
    depth_m: float = 3.0
    ramp_s: float = 3.0

    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all():
            raise ValueError("Reference parameters must be finite")
        if min(self.period_s, self.depth_m, self.ramp_s) <= 0:
            raise ValueError("Reference period, depth and startup duration must be positive")

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        """C2 startup blends stationary initial position into a cruising maneuver.

        Acceleration demand and physical trackability still need pilot evaluation;
        smoothness does not guarantee feasibility for an underactuated vehicle.
        """
        t = float(time_s)
        if not np.isfinite(t) or t < 0:
            raise ValueError("Reference time must be finite and nonnegative")
        a = min(t / self.ramp_s, 1.0)
        blend = 10 * a**3 - 15 * a**4 + 6 * a**5
        blend_dot = (30 * a**2 - 60 * a**3 + 30 * a**4) / self.ramp_s if a < 1 else 0.0
        w = 2 * np.pi / self.period_s
        p = np.array(
            [
                self.speed_m_s * t,
                self.turn_amplitude_m * np.sin(w * t),
                self.depth_amplitude_m * (np.sin(w * t + self.phase_rad) - np.sin(self.phase_rad)),
            ]
        )
        v = np.array(
            [
                self.speed_m_s,
                self.turn_amplitude_m * w * np.cos(w * t),
                self.depth_amplitude_m * w * np.cos(w * t + self.phase_rad),
            ]
        )
        return np.array([0.0, 0.0, -self.depth_m]) + blend * p, blend * v + blend_dot * p

    def preview(self, times_s) -> tuple[np.ndarray, np.ndarray]:
        samples = [self.sample(t) for t in times_s]
        return np.stack([s[0] for s in samples]), np.stack([s[1] for s in samples])


@dataclass(frozen=True)
class StraightDepthManeuver:
    """Reproducible straight advance followed by a smooth depth change.

    Position, velocity, and acceleration are continuous at every phase
    boundary. The trajectory is a task definition, not a claim that the
    provisional vehicle can track it within its current actuator limits.
    """

    start_position_world_m: tuple[float, float, float] = (0.0, 0.0, -3.0)
    forward_speed_m_s: float = 0.18
    acceleration_ramp_s: float = 6.0
    descent_start_s: float = 8.0
    descent_duration_s: float = 18.0
    descent_distance_m: float = 0.12
    duration_s: float = 30.0

    def __post_init__(self):
        values = np.asarray(
            [*self.start_position_world_m, self.forward_speed_m_s,
             self.acceleration_ramp_s, self.descent_start_s,
             self.descent_duration_s, self.descent_distance_m, self.duration_s],
            dtype=float,
        )
        if values.shape != (9,) or not np.isfinite(values).all():
            raise ValueError("Straight-depth reference parameters must be finite")
        if min(
            self.forward_speed_m_s,
            self.acceleration_ramp_s,
            self.descent_duration_s,
            self.descent_distance_m,
            self.duration_s,
        ) <= 0 or self.descent_start_s < 0:
            raise ValueError("Reference speed and durations must be positive")
        if self.acceleration_ramp_s > self.duration_s:
            raise ValueError("Acceleration ramp must finish before the reference ends")
        if self.descent_start_s < self.acceleration_ramp_s:
            raise ValueError("Depth change must start after the acceleration ramp")
        if self.descent_start_s + self.descent_duration_s > self.duration_s:
            raise ValueError("Descent must finish before the reference ends")

    @staticmethod
    def _smoothstep5(sigma: float) -> tuple[float, float, float]:
        s = float(np.clip(sigma, 0.0, 1.0))
        value = 10 * s**3 - 15 * s**4 + 6 * s**5
        first = 30 * s**2 * (1 - s) ** 2
        second = 60 * s * (1 - s) * (1 - 2 * s)
        return value, first, second

    def _time(self, time_s: float) -> float:
        t = float(time_s)
        if not np.isfinite(t) or t < 0:
            raise ValueError("Reference time must be finite and nonnegative")
        return min(t, self.duration_s)

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Return world-frame position and velocity at ``time_s``."""
        t = self._time(time_s)
        x0, y0, z0 = self.start_position_world_m

        ramp_sigma = min(t / self.acceleration_ramp_s, 1.0)
        ramp, _, _ = self._smoothstep5(ramp_sigma)
        if t <= self.acceleration_ramp_s:
            integral = (
                2.5 * ramp_sigma**4 - 3.0 * ramp_sigma**5 + ramp_sigma**6
            )
            x = x0 + self.forward_speed_m_s * self.acceleration_ramp_s * integral
        else:
            x = x0 + self.forward_speed_m_s * (
                t - self.acceleration_ramp_s / 2
            )
        vx = self.forward_speed_m_s * ramp
        descent_sigma = (t - self.descent_start_s) / self.descent_duration_s
        descent, descent_d, _ = self._smoothstep5(descent_sigma)
        z = z0 - self.descent_distance_m * descent
        vz = -self.descent_distance_m / self.descent_duration_s * descent_d
        return np.array([x, y0, z]), np.array([vx, 0.0, vz])

    def acceleration(self, time_s: float) -> np.ndarray:
        """Return the analytic world-frame acceleration."""
        t = self._time(time_s)
        ax = 0.0
        if t < self.acceleration_ramp_s:
            sigma = t / self.acceleration_ramp_s
            _, ramp_d, _ = self._smoothstep5(sigma)
            ax = self.forward_speed_m_s / self.acceleration_ramp_s * ramp_d
        descent_sigma = (t - self.descent_start_s) / self.descent_duration_s
        _, _, descent_dd = self._smoothstep5(descent_sigma)
        az = -self.descent_distance_m / self.descent_duration_s**2 * descent_dd
        return np.array([ax, 0.0, az])

    def preview(self, times_s) -> tuple[np.ndarray, np.ndarray]:
        samples = [self.sample(t) for t in times_s]
        return np.stack([sample[0] for sample in samples]), np.stack(
            [sample[1] for sample in samples]
        )

    @property
    def phases(self) -> tuple[tuple[str, float, float], ...]:
        return (
            ("acceleration", 0.0, self.acceleration_ramp_s),
            ("level_advance", self.acceleration_ramp_s, self.descent_start_s),
            (
                "descent",
                self.descent_start_s,
                self.descent_start_s + self.descent_duration_s,
            ),
            (
                "depth_hold",
                self.descent_start_s + self.descent_duration_s,
                self.duration_s,
            ),
        )


@dataclass(frozen=True)
class ManeuverBenchmark:
    """Deterministic primitives for separating and combining yaw/depth demand.

    The horizontal path is generated by integrating forward speed along a
    smooth heading change. The vertical profile is an independent quintic
    depth transition, so the combined cases differ only in its timing relative
    to the same turn. Values define a simulation benchmark; they are not
    measured vehicle limits or a published standard.
    """

    start_position_world_m: tuple[float, float, float] = (0.0, 0.0, -3.0)
    forward_speed_m_s: float = 0.18
    acceleration_ramp_s: float = 6.0
    turn_start_s: float = 14.0
    turn_duration_s: float = 8.0
    turn_angle_rad: float = np.pi / 2
    depth_start_s: float = 10.0
    depth_duration_s: float = 8.0
    depth_distance_m: float = 0.12
    depth_reversal: bool = False
    deceleration_start_s: float = 36.0
    deceleration_duration_s: float = 4.0
    duration_s: float = 40.0

    def __post_init__(self):
        values = np.asarray(
            [
                *self.start_position_world_m,
                self.forward_speed_m_s,
                self.acceleration_ramp_s,
                self.turn_start_s,
                self.turn_duration_s,
                self.turn_angle_rad,
                self.depth_start_s,
                self.depth_duration_s,
                self.depth_distance_m,
                self.deceleration_start_s,
                self.deceleration_duration_s,
                self.duration_s,
            ],
            dtype=float,
        )
        if values.shape != (14,) or not np.isfinite(values).all():
            raise ValueError("Benchmark trajectory parameters must be finite")
        if min(
            self.forward_speed_m_s,
            self.acceleration_ramp_s,
            self.turn_duration_s,
            self.depth_duration_s,
            self.deceleration_duration_s,
            self.duration_s,
        ) <= 0:
            raise ValueError("Benchmark speeds and durations must be positive")
        if self.turn_start_s < self.acceleration_ramp_s:
            raise ValueError("Turn must start after the acceleration ramp")
        if self.deceleration_start_s < self.acceleration_ramp_s:
            raise ValueError("Deceleration must start after acceleration")
        if self.deceleration_start_s + self.deceleration_duration_s != self.duration_s:
            raise ValueError("Deceleration must end exactly at the benchmark duration")
        if self.turn_start_s + self.turn_duration_s > self.deceleration_start_s:
            raise ValueError("Turn must finish before deceleration starts")
        if self.depth_start_s < self.acceleration_ramp_s:
            raise ValueError("Depth change must start after acceleration")
        depth_end = self.depth_start_s + self.depth_duration_s * (2 if self.depth_reversal else 1)
        if depth_end > self.deceleration_start_s:
            raise ValueError("Depth change must finish before deceleration starts")
        if self.depth_distance_m < 0:
            raise ValueError("Depth-change distance must be nonnegative")

    @staticmethod
    def _smoothstep5(sigma: float) -> tuple[float, float, float]:
        s = float(np.clip(sigma, 0.0, 1.0))
        return (
            10 * s**3 - 15 * s**4 + 6 * s**5,
            30 * s**2 * (1 - s) ** 2,
            60 * s * (1 - s) * (1 - 2 * s),
        )

    def _time(self, time_s: float) -> float:
        t = float(time_s)
        if not np.isfinite(t) or t < 0:
            raise ValueError("Reference time must be finite and nonnegative")
        return min(t, self.duration_s)

    def _speed(self, time_s: float) -> tuple[float, float]:
        if time_s < self.acceleration_ramp_s:
            value, first, _ = self._smoothstep5(time_s / self.acceleration_ramp_s)
            return (
                self.forward_speed_m_s * value,
                self.forward_speed_m_s * first / self.acceleration_ramp_s,
            )
        if time_s < self.deceleration_start_s:
            return self.forward_speed_m_s, 0.0
        sigma = (time_s - self.deceleration_start_s) / self.deceleration_duration_s
        value, first, _ = self._smoothstep5(sigma)
        return (
            self.forward_speed_m_s * (1 - value),
            -self.forward_speed_m_s * first / self.deceleration_duration_s,
        )

    def _heading(self, time_s: float) -> tuple[float, float]:
        sigma = (time_s - self.turn_start_s) / self.turn_duration_s
        value, first, _ = self._smoothstep5(sigma)
        return (
            self.turn_angle_rad * value,
            self.turn_angle_rad * first / self.turn_duration_s
            if 0.0 < sigma < 1.0
            else 0.0,
        )

    def _horizontal_position(self, time_s: float) -> np.ndarray:
        if time_s == 0:
            return np.zeros(2)
        boundaries = sorted(
            {0.0, time_s, self.acceleration_ramp_s, self.turn_start_s,
             self.turn_start_s + self.turn_duration_s, self.deceleration_start_s}
        )
        boundaries = [float(np.clip(value, 0.0, time_s)) for value in boundaries]
        position = np.zeros(2)
        for start, end in pairwise(boundaries):
            if end <= start:
                continue
            nodes = 0.5 * (end - start) * _GAUSS_NODES + 0.5 * (end + start)
            headings = np.asarray([self._heading(t)[0] for t in nodes])
            speeds = np.asarray([self._speed(t)[0] for t in nodes])
            integrand = np.column_stack((np.cos(headings), np.sin(headings))) * speeds[:, None]
            position += 0.5 * (end - start) * (_GAUSS_WEIGHTS @ integrand)
        return position

    def _depth_transitions(self) -> tuple[tuple[float, float, float], ...]:
        transitions = ((self.depth_start_s, self.depth_duration_s, self.depth_distance_m),)
        if self.depth_reversal:
            transitions += ((
                self.depth_start_s + self.depth_duration_s,
                self.depth_duration_s,
                -self.depth_distance_m,
            ),)
        return transitions

    def _depth_state(self, time_s: float) -> tuple[float, float, float]:
        displacement = rate = acceleration = 0.0
        for start, duration, distance in self._depth_transitions():
            value, first, second = self._smoothstep5((time_s - start) / duration)
            displacement += distance * value
            rate += distance / duration * first
            acceleration += distance / duration**2 * second
        return displacement, rate, acceleration

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the smooth world-frame position and velocity reference."""
        t = self._time(time_s)
        speed, _ = self._speed(t)
        heading, _ = self._heading(t)
        z0 = self.start_position_world_m[2]
        depth, depth_rate, _ = self._depth_state(t)
        position = np.asarray(self.start_position_world_m, dtype=float).copy()
        position[:2] += self._horizontal_position(t)
        position[2] = z0 - depth
        velocity = np.array(
            [speed * np.cos(heading), speed * np.sin(heading),
             -depth_rate]
        )
        return position, velocity

    def acceleration(self, time_s: float) -> np.ndarray:
        t = self._time(time_s)
        speed, speed_rate = self._speed(t)
        heading, yaw_rate = self._heading(t)
        _, _, depth_acceleration = self._depth_state(t)
        return np.array(
            [
                speed_rate * np.cos(heading) - speed * yaw_rate * np.sin(heading),
                speed_rate * np.sin(heading) + speed * yaw_rate * np.cos(heading),
                -depth_acceleration,
            ]
        )

    def preview(self, times_s) -> tuple[np.ndarray, np.ndarray]:
        samples = [self.sample(t) for t in times_s]
        return np.stack([sample[0] for sample in samples]), np.stack(
            [sample[1] for sample in samples]
        )

    @property
    def phases(self) -> tuple[tuple[str, float, float], ...]:
        phases = [("acceleration", 0.0, self.acceleration_ramp_s)]
        if self.turn_angle_rad != 0:
            phases.append(("turn", self.turn_start_s,
                           self.turn_start_s + self.turn_duration_s))
        if self.depth_distance_m > 0:
            phases.append(("depth_descent", self.depth_start_s,
                           self.depth_start_s + self.depth_duration_s))
            if self.depth_reversal:
                phases.append(("depth_ascent", self.depth_start_s + self.depth_duration_s,
                               self.depth_start_s + 2 * self.depth_duration_s))
        phases.append(("recovery", self.deceleration_start_s, self.duration_s))
        return tuple(phases)

    @property
    def reference_demand_overlap_s(self) -> float:
        """Integral of normalized absolute yaw-rate and vertical-rate demand.

        This is a reference-level overlap index in seconds, not a measure of
        realized actuator-force overlap. The latter must be computed from logs.
        """
        yaw_peak = 1.875 * abs(self.turn_angle_rad) / self.turn_duration_s
        depth_peak = 1.875 * abs(self.depth_distance_m) / self.depth_duration_s
        if yaw_peak <= 0 or depth_peak <= 0:
            return 0.0
        # Smooth profiles are sampled densely enough to report a stable design
        # index; this does not replace actuator-demand measurements.
        total = 0.0
        turn_start = self.turn_start_s
        turn_end = turn_start + self.turn_duration_s
        for depth_start, duration, _distance in self._depth_transitions():
            start = max(turn_start, depth_start)
            end = min(turn_end, depth_start + duration)
            if end <= start:
                continue
            times = np.linspace(start, end, 2001)
            yaw_rates = np.asarray([abs(self._heading(t)[1]) / yaw_peak for t in times])
            vertical_rates = np.asarray(
                [abs(self._depth_state(t)[1]) / depth_peak for t in times]
            )
            total += float(np.trapezoid(yaw_rates * vertical_rates, times))
        return total


@dataclass(frozen=True)
class ArcDescentManeuver:
    """Matched straight, circular, or descending-helical one-revolution path."""

    start_position_world_m: tuple[float, float, float] = (0.0, 0.0, -3.0)
    mode: str = "helix"
    radius_m: float = 0.75
    forward_speed_m_s: float = 0.18
    depth_distance_m: float = 0.40
    ramp_s: float = 4.0

    def __post_init__(self):
        values = np.asarray(
            [*self.start_position_world_m, self.radius_m, self.forward_speed_m_s,
             self.depth_distance_m, self.ramp_s], dtype=float
        )
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError("Arc/descent parameters must be finite")
        if self.mode not in {"helix", "circle-control", "straight-descent-control"}:
            raise ValueError("Unknown arc/descent path mode")
        if min(self.radius_m, self.forward_speed_m_s, self.ramp_s) <= 0:
            raise ValueError("Radius, speed and ramp must be positive")
        if self.depth_distance_m < 0 or self.ramp_s >= self.period_s:
            raise ValueError("Depth must be nonnegative and ramp shorter than one revolution")

    @property
    def period_s(self) -> float:
        return 2 * np.pi * self.radius_m / self.forward_speed_m_s

    @property
    def duration_s(self) -> float:
        return self.period_s + self.ramp_s

    @staticmethod
    def _smoothstep5(sigma: float) -> tuple[float, float]:
        s = float(np.clip(sigma, 0.0, 1.0))
        return 10 * s**3 - 15 * s**4 + 6 * s**5, 30 * s**2 * (1 - s) ** 2

    def _phase_state(self, time_s: float) -> tuple[float, float, float]:
        t = float(time_s)
        if not np.isfinite(t) or t < 0:
            raise ValueError("Reference time must be finite and nonnegative")
        t = min(t, self.duration_s)
        omega = 2 * np.pi / self.period_s
        if t < self.ramp_s:
            sigma = t / self.ramp_s
            speed, speed_d = self._smoothstep5(sigma)
            integral = 2.5 * sigma**4 - 3 * sigma**5 + sigma**6
            phase_time = self.ramp_s * integral
            rate, acceleration = speed, speed_d / self.ramp_s
        elif t <= self.duration_s - self.ramp_s:
            phase_time = self.ramp_s / 2 + t - self.ramp_s
            rate, acceleration = 1.0, 0.0
        else:
            sigma = (t - (self.duration_s - self.ramp_s)) / self.ramp_s
            speed, speed_d = self._smoothstep5(sigma)
            integral = 2.5 * sigma**4 - 3 * sigma**5 + sigma**6
            phase_time = self.period_s - self.ramp_s / 2 + self.ramp_s * (sigma - integral)
            rate, acceleration = 1 - speed, -speed_d / self.ramp_s
        return omega * phase_time, omega * rate, omega * acceleration

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        phase, rate, _ = self._phase_state(time_s)
        x0, y0, z0 = self.start_position_world_m
        if self.mode == "straight-descent-control":
            x, y = x0 + self.radius_m * phase, y0
            vx, vy = self.radius_m * rate, 0.0
        else:
            x = x0 + self.radius_m * np.sin(phase)
            y = y0 + self.radius_m * (1 - np.cos(phase))
            vx = self.radius_m * np.cos(phase) * rate
            vy = self.radius_m * np.sin(phase) * rate
        depth = self.depth_distance_m if self.mode != "circle-control" else 0.0
        position = np.array([x, y, z0 - depth * phase / (2 * np.pi)])
        velocity = np.array([vx, vy, -depth * rate / (2 * np.pi)])
        return position, velocity

    def acceleration(self, time_s: float) -> np.ndarray:
        phase, rate, acceleration = self._phase_state(time_s)
        if self.mode == "straight-descent-control":
            ax, ay = self.radius_m * acceleration, 0.0
        else:
            ax = self.radius_m * (-np.sin(phase) * rate**2 + np.cos(phase) * acceleration)
            ay = self.radius_m * (np.cos(phase) * rate**2 + np.sin(phase) * acceleration)
        depth = self.depth_distance_m if self.mode != "circle-control" else 0.0
        return np.array([ax, ay, -depth * acceleration / (2 * np.pi)])

    def preview(self, times_s) -> tuple[np.ndarray, np.ndarray]:
        samples = [self.sample(t) for t in times_s]
        return np.stack([sample[0] for sample in samples]), np.stack(
            [sample[1] for sample in samples]
        )

    @property
    def phases(self) -> tuple[tuple[str, float, float], ...]:
        phases = []
        if self.mode != "straight-descent-control":
            phases.append(("turn", 0.0, self.duration_s))
        if self.mode != "circle-control":
            phases.append(("depth_descent", 0.0, self.duration_s))
        return tuple(phases)


@dataclass(frozen=True)
class SReversalManeuver:
    """Smooth S-turn with an optional, time-matched down/up depth reversal."""

    start_position_world_m: tuple[float, float, float] = (0.0, 0.0, -3.0)
    forward_speed_m_s: float = 0.18
    turn_enabled: bool = True
    depth_distance_m: float = 0.25
    depth_start_s: float = 4.0
    acceleration_ramp_s: float = 4.0
    turn_start_s: float = 4.0
    first_turn_duration_s: float = 16.0
    second_turn_duration_s: float = 16.0
    depth_duration_s: float = 16.0
    deceleration_start_s: float = 40.0
    deceleration_duration_s: float = 4.0
    duration_s: float = 44.0

    def __post_init__(self):
        values = np.asarray(
            [*self.start_position_world_m, self.forward_speed_m_s,
             self.depth_distance_m, self.depth_start_s, self.acceleration_ramp_s,
             self.turn_start_s, self.first_turn_duration_s, self.second_turn_duration_s,
             self.depth_duration_s, self.deceleration_start_s,
             self.deceleration_duration_s, self.duration_s], dtype=float
        )
        if values.shape != (14,) or not np.isfinite(values).all():
            raise ValueError("S-maneuver parameters must be finite")
        if min(self.forward_speed_m_s, self.acceleration_ramp_s,
               self.first_turn_duration_s, self.second_turn_duration_s,
               self.depth_duration_s, self.deceleration_duration_s,
               self.duration_s) <= 0 or self.depth_distance_m < 0:
            raise ValueError("S-maneuver speeds and durations must be positive")
        if self.turn_start_s < self.acceleration_ramp_s:
            raise ValueError("S-turn must start after the speed ramp")
        if self.turn_start_s + self.first_turn_duration_s + self.second_turn_duration_s > self.deceleration_start_s:
            raise ValueError("S-turn must finish before deceleration")
        if self.depth_start_s + 2 * self.depth_duration_s > self.deceleration_start_s:
            raise ValueError("Depth reversal must finish before deceleration")
        if self.deceleration_start_s + self.deceleration_duration_s != self.duration_s:
            raise ValueError("Deceleration must end at the S-maneuver duration")

    @staticmethod
    def _smoothstep5(sigma: float) -> tuple[float, float, float]:
        s = float(np.clip(sigma, 0.0, 1.0))
        return (10 * s**3 - 15 * s**4 + 6 * s**5,
                30 * s**2 * (1 - s) ** 2,
                60 * s * (1 - s) * (1 - 2 * s))

    def _time(self, time_s: float) -> float:
        t = float(time_s)
        if not np.isfinite(t) or t < 0:
            raise ValueError("Reference time must be finite and nonnegative")
        return min(t, self.duration_s)

    def _speed(self, t: float) -> tuple[float, float]:
        if t < self.acceleration_ramp_s:
            value, first, _ = self._smoothstep5(t / self.acceleration_ramp_s)
            return self.forward_speed_m_s * value, self.forward_speed_m_s * first / self.acceleration_ramp_s
        if t < self.deceleration_start_s:
            return self.forward_speed_m_s, 0.0
        sigma = (t - self.deceleration_start_s) / self.deceleration_duration_s
        value, first, _ = self._smoothstep5(sigma)
        return self.forward_speed_m_s * (1 - value), -self.forward_speed_m_s * first / self.deceleration_duration_s

    def _heading(self, t: float) -> tuple[float, float]:
        if not self.turn_enabled:
            return 0.0, 0.0
        first_start = self.turn_start_s
        second_start = first_start + self.first_turn_duration_s
        a1 = np.pi / 3
        a2 = -np.pi / 3
        heading = rate = 0.0
        for start, duration, angle in (
            (first_start, self.first_turn_duration_s, a1),
            (second_start, self.second_turn_duration_s, a2),
        ):
            sigma = (t - start) / duration
            value, first, _ = self._smoothstep5(sigma)
            heading += angle * value
            if 0.0 < sigma < 1.0:
                rate += angle * first / duration
        return heading, rate

    def _horizontal_position(self, t: float) -> np.ndarray:
        if t <= 0:
            return np.zeros(2)
        boundaries = sorted({
            0.0, t, self.acceleration_ramp_s, self.turn_start_s,
            self.turn_start_s + self.first_turn_duration_s,
            self.turn_start_s + self.first_turn_duration_s + self.second_turn_duration_s,
            self.deceleration_start_s,
        })
        boundaries = [float(np.clip(v, 0.0, t)) for v in boundaries]
        position = np.zeros(2)
        for start, end in pairwise(boundaries):
            if end <= start:
                continue
            nodes = 0.5 * (end - start) * _GAUSS_NODES + 0.5 * (end + start)
            headings = np.asarray([self._heading(float(v))[0] for v in nodes])
            speeds = np.asarray([self._speed(float(v))[0] for v in nodes])
            integrand = np.column_stack((np.cos(headings), np.sin(headings))) * speeds[:, None]
            position += 0.5 * (end - start) * (_GAUSS_WEIGHTS @ integrand)
        return position

    def _depth_state(self, t: float) -> tuple[float, float, float]:
        if self.depth_distance_m == 0:
            return 0.0, 0.0, 0.0
        displacement = rate = acceleration = 0.0
        for start, distance in (
            (self.depth_start_s, self.depth_distance_m),
            (self.depth_start_s + self.depth_duration_s, -self.depth_distance_m),
        ):
            value, first, second = self._smoothstep5((t - start) / self.depth_duration_s)
            displacement += distance * value
            rate += distance / self.depth_duration_s * first
            acceleration += distance / self.depth_duration_s**2 * second
        return displacement, rate, acceleration

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        t = self._time(time_s)
        z0 = self.start_position_world_m[2]
        speed, _ = self._speed(t)
        heading, _ = self._heading(t)
        depth, depth_rate, _ = self._depth_state(t)
        position = np.asarray(self.start_position_world_m, dtype=float).copy()
        position[:2] += self._horizontal_position(t)
        position[2] = z0 - depth
        velocity = np.array([speed * np.cos(heading), speed * np.sin(heading), -depth_rate])
        return position, velocity

    def acceleration(self, time_s: float) -> np.ndarray:
        t = self._time(time_s)
        speed, speed_rate = self._speed(t)
        heading, yaw_rate = self._heading(t)
        _, _, depth_acceleration = self._depth_state(t)
        return np.array([
            speed_rate * np.cos(heading) - speed * yaw_rate * np.sin(heading),
            speed_rate * np.sin(heading) + speed * yaw_rate * np.cos(heading),
            -depth_acceleration,
        ])

    def preview(self, times_s) -> tuple[np.ndarray, np.ndarray]:
        samples = [self.sample(t) for t in times_s]
        return np.stack([sample[0] for sample in samples]), np.stack(
            [sample[1] for sample in samples]
        )

    @property
    def phases(self) -> tuple[tuple[str, float, float], ...]:
        phases = []
        if self.turn_enabled:
            phases.append(("turn", self.turn_start_s,
                           self.turn_start_s + self.first_turn_duration_s + self.second_turn_duration_s))
        if self.depth_distance_m > 0:
            phases.extend((
                ("depth_descent", self.depth_start_s,
                 self.depth_start_s + self.depth_duration_s),
                ("depth_ascent", self.depth_start_s + self.depth_duration_s,
                 self.depth_start_s + 2 * self.depth_duration_s),
            ))
        phases.append(("recovery", self.deceleration_start_s, self.duration_s))
        return tuple(phases)


BenchmarkReference = ManeuverBenchmark | ArcDescentManeuver | SReversalManeuver


@dataclass(frozen=True)
class RetimedManeuver:
    """Follow the same spatial curve at a different pace."""

    base: BenchmarkReference
    forward_speed_m_s: float

    def __post_init__(self):
        if not isfinite(self.forward_speed_m_s) or self.forward_speed_m_s <= 0:
            raise ValueError("Forward speed must be finite and positive")

    @property
    def time_scale(self) -> float:
        return self.forward_speed_m_s / self.base.forward_speed_m_s

    @property
    def duration_s(self) -> float:
        return self.base.duration_s / self.time_scale

    @property
    def phases(self) -> tuple[tuple[str, float, float], ...]:
        scale = self.time_scale
        return tuple((name, start / scale, end / scale) for name, start, end in self.base.phases)

    @property
    def reference_demand_overlap_s(self) -> float | None:
        overlap = getattr(self.base, "reference_demand_overlap_s", None)
        return overlap / self.time_scale if overlap is not None else None

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        position, velocity = self.base.sample(time_s * self.time_scale)
        return position, velocity * self.time_scale

    def acceleration(self, time_s: float) -> np.ndarray:
        return self.base.acceleration(time_s * self.time_scale) * self.time_scale**2

    def preview(self, times_s) -> tuple[np.ndarray, np.ndarray]:
        positions, velocities = self.base.preview(np.asarray(times_s) * self.time_scale)
        return positions, velocities * self.time_scale


ReferenceTrajectory = Maneuver | StraightDepthManeuver | BenchmarkReference | RetimedManeuver


MANEUVER_BENCHMARK_CASES = (
    "depth-only",
    "depth-reversal",
    "turn-only",
    "combined-separated",
    "combined-partial",
    "combined-overlap",
    "combined-reversal",
    "helix",
    "circle-control",
    "straight-descent-control",
    "s-planar",
    "s-depth-control",
    "s-aligned",
    "s-offset",
)

COORDINATION_CASES = (
    "depth-only", "turn-only", "combined-separated", "combined-overlap",
)


def make_coordination_benchmark(
    case: str,
    start_position_world_m: tuple[float, float, float],
    *,
    turn_angle_rad: float,
    turn_duration_s: float,
    depth_duration_s: float,
    depth_distance_m: float,
    separation_s: float,
) -> ManeuverBenchmark:
    """Hold the depth profile fixed while varying turn amplitude and timing."""
    if case not in COORDINATION_CASES:
        raise ValueError(f"Unknown coordination case {case!r}")
    values = (turn_angle_rad, turn_duration_s, depth_duration_s, depth_distance_m, separation_s)
    if not np.isfinite(values).all() or min(values[:-1]) <= 0 or separation_s < 0:
        raise ValueError("Coordination parameters must be positive, with a nonnegative gap")

    ramp_s = 6.0
    depth_start_s = max(14.0, ramp_s + turn_duration_s + separation_s)
    if case == "combined-separated":
        turn_start_s = depth_start_s - separation_s - turn_duration_s
    else:
        turn_start_s = depth_start_s + (depth_duration_s - turn_duration_s) / 2
    turn_end_s = depth_start_s + (depth_duration_s + turn_duration_s) / 2
    stop_s = max(turn_end_s, depth_start_s + depth_duration_s) + 6.0
    return ManeuverBenchmark(
        start_position_world_m=start_position_world_m,
        acceleration_ramp_s=ramp_s,
        turn_start_s=turn_start_s,
        turn_duration_s=turn_duration_s,
        turn_angle_rad=0.0 if case == "depth-only" else turn_angle_rad,
        depth_start_s=depth_start_s,
        depth_duration_s=depth_duration_s,
        depth_distance_m=0.0 if case == "turn-only" else depth_distance_m,
        deceleration_start_s=stop_s,
        duration_s=stop_s + 4.0,
    )



def make_maneuver_benchmark(
    case: str,
    start_position_world_m: tuple[float, float, float] = (0.0, 0.0, -3.0),
):
    """Build a deterministic reference for any registered benchmark case."""
    if case not in MANEUVER_BENCHMARK_CASES:
        raise ValueError(f"Unknown benchmark case {case!r}; choose from {MANEUVER_BENCHMARK_CASES}")
    if case in {"helix", "circle-control", "straight-descent-control"}:
        return ArcDescentManeuver(
            start_position_world_m=start_position_world_m,
            mode=case,
            depth_distance_m=0.0 if case == "circle-control" else 0.40,
        )
    if case in {"s-planar", "s-depth-control", "s-aligned", "s-offset"}:
        return SReversalManeuver(
            start_position_world_m=start_position_world_m,
            turn_enabled=case != "s-depth-control",
            depth_distance_m=0.0 if case == "s-planar" else 0.25,
            depth_start_s=6.0 if case == "s-offset" else 4.0,
        )
    depth_starts = {
        "depth-only": 14.0,
        "depth-reversal": 10.0,
        "combined-separated": 22.0,
        "combined-partial": 16.0,
        "combined-overlap": 14.0,
        "combined-reversal": 10.0,
    }
    return ManeuverBenchmark(
        start_position_world_m=start_position_world_m,
        turn_start_s=14.0,
        turn_angle_rad=0.0 if case in {"depth-only", "depth-reversal"} else np.pi / 2,
        depth_start_s=depth_starts.get(case, 10.0),
        depth_distance_m=0.0 if case == "turn-only" else 0.12,
        depth_reversal=case in {"depth-reversal", "combined-reversal"},
    )
