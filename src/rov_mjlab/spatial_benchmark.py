"""Time-indexed spatial references for the moving-mass maneuver study."""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise

import numpy as np

from .references import _GAUSS_NODES, _GAUSS_WEIGHTS


def smooth(t, start, duration):
    s = min(max((t - start) / duration, 0.0), 1.0)
    return (
        10 * s**3 - 15 * s**4 + 6 * s**5,
        30 * s**2 * (1 - s) ** 2 / duration,
        60 * s * (1 - s) * (1 - 2 * s) / duration**2,
    )


def smooth_integral(t, start, duration):
    s = min(max((t - start) / duration, 0.0), 1.0)
    return duration * (2.5 * s**4 - 3 * s**5 + s**6) + max(t - start - duration, 0)


@dataclass(frozen=True)
class SpatialReference:
    """Smooth speed, course and depth profiles expressed as transition lists."""

    turns: tuple
    depths: tuple
    duration_s: float
    speed: float = 0.18
    ramp: float = 6.0
    stop: float = 4.0
    start: tuple = (0.0, 0.0, -3.0)
    name: str = "spatial"
    cruise_rates: tuple = ()

    def __post_init__(self):
        if self.speed <= 0 or self.ramp <= 0 or self.stop <= 0:
            raise ValueError("Speed and ramp durations must be positive")
        if self.duration_s <= self.ramp + self.stop:
            raise ValueError("Insufficient time for speed ramps")
        for start, duration, amplitude in self.turns + self.depths:
            if duration <= 0 or start < self.ramp or start + duration > self.duration_s - self.stop:
                raise ValueError("Transitions must fit between speed ramps")
            if not np.isfinite([start, duration, amplitude]).all():
                raise ValueError("Transition parameters must be finite")
        for start, ramp, hold, yaw_rate, depth_rate in self.cruise_rates:
            if (
                not np.isfinite([start, ramp, hold, yaw_rate, depth_rate]).all()
                or ramp <= 0
                or hold < 0
                or start < self.ramp
                or start + 2 * ramp + hold > self.duration_s - self.stop
            ):
                raise ValueError("Cruise-rate profile must fit between speed ramps")

    def _components(self, t):
        t = min(max(float(t), 0.0), self.duration_s)
        up, up_d, _ = smooth(t, 0, self.ramp)
        down, down_d, _ = smooth(t, self.duration_s - self.stop, self.stop)
        speed = self.speed * (up - down)
        speed_d = self.speed * (up_d - down_d)
        course = course_d = depth = depth_d = depth_dd = 0.0
        for start, duration, change in self.turns:
            value, rate, _ = smooth(t, start, duration)
            course += change * value
            course_d += change * rate
        for start, duration, change in self.depths:
            value, rate, accel = smooth(t, start, duration)
            depth += change * value
            depth_d += change * rate
            depth_dd += change * accel
        for start, ramp, hold, yaw_rate, depth_rate in self.cruise_rates:
            up, up_d, _ = smooth(t, start, ramp)
            down, down_d, _ = smooth(t, start + ramp + hold, ramp)
            integral = smooth_integral(t, start, ramp) - smooth_integral(
                t, start + ramp + hold, ramp
            )
            course += yaw_rate * integral
            course_d += yaw_rate * (up - down)
            depth += depth_rate * integral
            depth_d += depth_rate * (up - down)
            depth_dd += depth_rate * (up_d - down_d)
        return speed, speed_d, course, course_d, depth, depth_d, depth_dd

    @lru_cache(maxsize=32768)  # noqa: B019 - bounded cache for repeated controller previews
    def sample(self, time_s):
        if not np.isfinite(time_s) or time_s < 0:
            raise ValueError("Time must be finite and nonnegative")
        t = min(float(time_s), self.duration_s)
        boundaries = [0, t, self.ramp, self.duration_s - self.stop]
        for start, duration, _ in self.turns:
            boundaries.extend((start, start + duration))
        for start, ramp, hold, _, _ in self.cruise_rates:
            boundaries.extend((start, start + ramp, start + ramp + hold, start + 2 * ramp + hold))
        boundaries = sorted(set(np.clip(boundaries, 0, t)))
        xy = np.zeros(2)
        for left, right in pairwise(boundaries):
            nodes = (right - left) * _GAUSS_NODES / 2 + (right + left) / 2

            def smooth_values(start, duration, nodes=nodes):
                fraction = np.clip((nodes - start) / duration, 0.0, 1.0)
                return 10 * fraction**3 - 15 * fraction**4 + 6 * fraction**5

            speeds = self.speed * (
                smooth_values(0, self.ramp) - smooth_values(self.duration_s - self.stop, self.stop)
            )
            courses = np.zeros_like(nodes)
            for start, duration, change in self.turns:
                courses += change * smooth_values(start, duration)
            for start, ramp, hold, yaw_rate, _ in self.cruise_rates:

                def integrated_ramp(ramp_start, nodes=nodes, ramp=ramp):
                    fraction = np.clip((nodes - ramp_start) / ramp, 0.0, 1.0)
                    return ramp * (2.5 * fraction**4 - 3 * fraction**5 + fraction**6) + np.maximum(
                        nodes - ramp_start - ramp, 0.0
                    )

                courses += yaw_rate * (
                    integrated_ramp(start) - integrated_ramp(start + ramp + hold)
                )
            velocities = np.column_stack((speeds * np.cos(courses), speeds * np.sin(courses)))
            xy += (right - left) / 2 * (_GAUSS_WEIGHTS @ velocities)
        speed, _, course, _, depth, rate, _ = self._components(t)
        position = np.array(self.start, dtype=float) + [*xy, -depth]
        velocity = np.array([speed * np.cos(course), speed * np.sin(course), -rate])
        return position, velocity

    def acceleration(self, time_s):
        speed, speed_d, course, course_d, _, _, depth_dd = self._components(time_s)
        return np.array(
            [
                speed_d * np.cos(course) - speed * course_d * np.sin(course),
                speed_d * np.sin(course) + speed * course_d * np.cos(course),
                -depth_dd,
            ]
        )

    def preview(self, times_s):
        samples = [self.sample(t) for t in times_s]
        return np.stack([p for p, _ in samples]), np.stack([v for _, v in samples])

    @property
    def phases(self):
        phases = [("acceleration", 0.0, self.ramp)]
        phases.extend((f"turn_{i + 1}", t, t + d) for i, (t, d, _) in enumerate(self.turns))
        phases.extend((f"depth_{i + 1}", t, t + d) for i, (t, d, _) in enumerate(self.depths))
        phases.extend(
            (f"turn_cruise_{i + 1}", t, t + 2 * r + h)
            for i, (t, r, h, _, _) in enumerate(self.cruise_rates)
        )
        phases.append(("recovery", self.duration_s - self.stop, self.duration_s))
        return tuple(phases)

    def overlap(self):
        if not (self.turns or self.cruise_rates) or not (self.depths or self.cruise_rates):
            return None
        times = np.linspace(0, self.duration_s, 2001)
        rates = np.array([self._components(t) for t in times])
        yaw = np.abs(rates[:, 3])
        vertical = np.abs(rates[:, 5])
        denom = np.sqrt(np.trapezoid(yaw * yaw, times) * np.trapezoid(vertical * vertical, times))
        return float(np.trapezoid(yaw * vertical, times) / denom) if denom else None


def factorial(turn_duration=8.0, depth_duration=16.0, depth=0.25, gap=4.0, turn_direction=1):
    """Five phases share the same horizontal reference and episode length."""
    half = (turn_duration + depth_duration) / 2
    offsets = (-half - gap, -half / 2, 0, half / 2, half + gap)
    # The earliest depth transition must begin after the six-second speed ramp.
    turn_start = max(12 + half + gap, 6 + depth_duration + gap)
    center = turn_start + turn_duration / 2
    end = center + half + gap + depth_duration / 2
    duration = end + 8
    return {
        name: SpatialReference(
            ((turn_start, turn_duration, turn_direction * np.pi / 2),),
            ((center + offset - depth_duration / 2, depth_duration, depth),),
            duration,
            name=name,
        )
        for name, offset in zip(
            ("depth_first", "depth_leads", "aligned", "depth_lags", "turn_first"), offsets
        )
    }


def isolated_factorial(turn_duration=8.0, depth_duration=16.0, depth=0.25, gap=4.0, turn_direction=1):
    """Remove one primitive while preserving the other's clock and episode."""
    combined = factorial(turn_duration, depth_duration, depth, gap, turn_direction)
    isolated = {}
    for phase, reference in combined.items():
        turn_name = f"{phase}_turn_only"
        depth_name = f"{phase}_depth_only"
        isolated[turn_name] = replace(reference, depths=(), name=turn_name)
        isolated[depth_name] = replace(reference, turns=(), name=depth_name)
    return isolated


@dataclass(frozen=True)
class TimeWarpedReference:
    """Traverse the same path with a smooth reduction of speed near its middle."""

    base: SpatialReference
    amplitude_s: float = 3.0
    name: str = "spatial_s_variable_speed"

    def __post_init__(self):
        if (
            not np.isfinite(self.amplitude_s)
            or abs(self.amplitude_s) * 2 * np.pi >= self.base.duration_s
        ):
            raise ValueError("Time warp must be finite and strictly increasing")

    @property
    def duration_s(self):
        return self.base.duration_s

    def _clock(self, t):
        omega = 2 * np.pi / self.duration_s
        return (
            t + self.amplitude_s * np.sin(omega * t),
            1 + self.amplitude_s * omega * np.cos(omega * t),
            -self.amplitude_s * omega**2 * np.sin(omega * t),
        )

    def _inverse_clock(self, target):
        left, right = 0.0, self.duration_s
        for _ in range(50):
            middle = (left + right) / 2
            if self._clock(middle)[0] < target:
                left = middle
            else:
                right = middle
        return (left + right) / 2

    def sample(self, time_s):
        if not np.isfinite(time_s) or time_s < 0:
            raise ValueError("Time must be finite and nonnegative")
        t = min(max(float(time_s), 0), self.duration_s)
        clock, rate, _ = self._clock(t)
        position, velocity = self.base.sample(max(0, clock))
        return position, velocity * rate

    def acceleration(self, time_s):
        clock, rate, rate_change = self._clock(min(max(float(time_s), 0), self.duration_s))
        _, velocity = self.base.sample(max(0, clock))
        return self.base.acceleration(clock) * rate**2 + velocity * rate_change

    def preview(self, times_s):
        samples = [self.sample(t) for t in times_s]
        return np.stack([p for p, _ in samples]), np.stack([v for _, v in samples])

    @property
    def phases(self):
        return tuple(
            (name, self._inverse_clock(begin), self._inverse_clock(end))
            for name, begin, end in self.base.phases
        )

    @property
    def stop(self):
        return self.duration_s - self._inverse_clock(self.duration_s - self.base.stop)

    def overlap(self):
        times = np.linspace(0, self.duration_s, 2001)
        rates = []
        for time in times:
            clock, rate, _ = self._clock(time)
            components = self.base._components(clock)
            rates.append((abs(components[3] * rate), abs(components[5] * rate)))
        rates = np.asarray(rates)
        yaw, vertical = rates[:, 0], rates[:, 1]
        denominator = np.sqrt(
            np.trapezoid(yaw * yaw, times) * np.trapezoid(vertical * vertical, times)
        )
        return float(np.trapezoid(yaw * vertical, times) / denominator) if denominator else None


def suite():
    cases = factorial()
    cases["turn_left"] = SpatialReference(((14, 8, np.pi / 2),), (), 40, name="turn_left")
    cases["turn_right"] = SpatialReference(((14, 8, -np.pi / 2),), (), 40, name="turn_right")
    cases["dive"] = SpatialReference((), ((14, 16, 0.25),), 42, name="dive")
    cases["ascent"] = SpatialReference((), ((14, 16, -0.25),), 42, name="ascent")
    cases["depth_reversal"] = SpatialReference(
        (), ((14, 16, 0.25), (30, 16, -0.25)), 54, name="depth_reversal"
    )
    cases["spatial_s"] = SpatialReference(
        ((12, 8, np.pi / 4), (24, 16, -np.pi / 2), (44, 8, np.pi / 4)),
        ((14, 16, 0.25), (32, 16, -0.25)),
        60,
        name="spatial_s",
    )
    cases["spatial_s_mirror"] = SpatialReference(
        tuple((t, d, -a) for t, d, a in cases["spatial_s"].turns),
        cases["spatial_s"].depths,
        60,
        name="spatial_s_mirror",
    )
    cases["spatial_s_variable_speed"] = TimeWarpedReference(cases["spatial_s"])
    cases["helical_inspection"] = SpatialReference(
        (), (), 60, name="helical_inspection", cruise_rates=((12, 4, 32, 2 * np.pi / 36, 0.5 / 36),)
    )
    return cases
