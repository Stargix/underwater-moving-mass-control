"""Run the symmetric candidate under the matched campaign protocol."""
import hashlib
import multiprocessing
from pathlib import Path

import campana_nocturna_acotada as campaign
from evaluar_espiral_tardia import LateDescentSpiral, original_trajectory_set, original_code_hash


class SymmetricSpiral(LateDescentSpiral):
    def _components(self, t):
        speed, speed_d, course, course_d, *_ = super()._components(t)
        u = min(max((t - 16.0) / 40.0, 0.0), 1.0)
        depth = .25 * (10*u**3 - 15*u**4 + 6*u**5)
        rate = .25 / 40 * 30*u**2 * (1-u)**2
        acceleration = .25 / 40**2 * 60*u*(1-u)*(1-2*u)
        return speed, speed_d, course, course_d, depth, rate, acceleration


def references():
    old = original_trajectory_set()['progressive_spiral']
    yaw = tuple((t, ramp, hold, rate, 0.0) for t, ramp, hold, rate, _ in old.cruise_rates)
    return {'spiral_symmetric': SymmetricSpiral(turns=(), depths=(), duration_s=old.duration_s,
        speed=old.speed, ramp=old.ramp, stop=old.stop, start=old.start,
        name='spiral_symmetric', cruise_rates=yaw)}


def source_hash():
    digest = hashlib.sha256(original_code_hash().encode())
    digest.update(Path(__file__).read_bytes())
    digest.update(Path(__file__).with_name('evaluar_espiral_tardia.py').read_bytes())
    return digest.hexdigest()


if __name__ == '__main__':
    multiprocessing.set_start_method('fork')
    campaign.trajectory_set = references
    campaign.code_hash = source_hash
    campaign.DEFAULT_OUTPUT = campaign.ROOT / 'outputs/rail-spiral-symmetric-v1'
    campaign.main()
