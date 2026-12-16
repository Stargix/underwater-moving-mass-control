"""Run the panel-d replacement with the original campaign settings."""

import hashlib
import multiprocessing
from pathlib import Path
import sys

import campana_nocturna_acotada as campaign
from rov_mjlab.spatial_benchmark import SpatialReference


class LateDescentSpiral(SpatialReference):
    def _components(self, t):
        speed, speed_d, course, course_d, *_ = super()._components(t)
        u = min(max((t - 16.0) / 40.0, 0.0), 1.0)
        # Beta(4, 3) cumulative curve, as shown in candidate 3.
        depth = 0.25 * u**4 * (15 - 24 * u + 10 * u**2)
        depth_d = 0.25 / 40 * 60 * u**3 * (1 - u)**2
        depth_dd = 0.25 / 40**2 * 60 * u**2 * (1 - u) * (3 - 5 * u)
        return speed, speed_d, course, course_d, depth, depth_d, depth_dd


original_trajectory_set = campaign.trajectory_set
original_code_hash = campaign.code_hash


def replacement():
    original = original_trajectory_set()['progressive_spiral']
    yaw_profile = tuple((t, ramp, hold, yaw, 0.0)
                        for t, ramp, hold, yaw, _ in original.cruise_rates)
    return {'spiral_late_smooth': LateDescentSpiral(
        turns=original.turns, depths=(), duration_s=original.duration_s,
        speed=original.speed, ramp=original.ramp, stop=original.stop,
        start=original.start, name='spiral_late_smooth', cruise_rates=yaw_profile,
    )}


def replacement_code_hash():
    digest = hashlib.sha256(original_code_hash().encode())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


if __name__ == '__main__':
    # Use the same worker, controller factories, and logging as the original.
    multiprocessing.set_start_method('fork')
    campaign.trajectory_set = replacement
    campaign.code_hash = replacement_code_hash
    campaign.DEFAULT_OUTPUT = campaign.ROOT / 'outputs/rail-spiral-late-v1'
    if '--smoke' in sys.argv or '--pilot' in sys.argv or '--output' in sys.argv:
        raise SystemExit('Use the fixed separate output and full matched seed set.')
    campaign.main()
