"""Causal scalar carriage-response adaptation for the offline MPC."""
from collections import deque

import numpy as np

from .mpc import MPCController, MPCSettings
from .mpc_predictor import ReducedPredictor


class AdaptiveRailMPC(MPCController):
    """Estimate a bounded first-order coefficient from encoder and commanded history."""

    def __init__(self, vehicle, *, adapt=True, delay_s=.06):
        self.adapt = adapt
        self.delay_ticks = round(delay_s * vehicle.control_hz)
        self.initial_tau = .1751145493
        super().__init__(vehicle, settings=MPCSettings(solver_budget_s=.5, max_iterations=60),
                         predictor=ReducedPredictor(vehicle, rail_lag_s=self.initial_tau))

    def reset(self):
        super().reset()
        self.predictor.rail_lag_s = self.initial_tau
        self.command_queue = deque([self.rail_mid] * self.delay_ticks)
        self.applied_reference = self.rail_mid
        self.samples = deque(maxlen=100)
        self.previous_encoder = None
        self.previous_stamp = None
        self.reference_for_interval = None

    def __call__(self, observation, reference):
        stamp = observation.get("encoder_sample_time_s")
        encoder = observation.get("rail_position_m")
        reason = "initial"
        innovation = None
        if stamp is not None and encoder is not None and np.isfinite([stamp, encoder]).all():
            if self.previous_stamp is not None and np.isclose(stamp-self.previous_stamp, self.control_dt):
                x = self.reference_for_interval - self.previous_encoder
                y = encoder - self.previous_encoder
                innovation = float(y - (-np.expm1(-self.control_dt/self.predictor.rail_lag_s))*x)
                low, high = self.vehicle.rail_range
                at_stop = encoder <= low + .002 or encoder >= high - .002
                if at_stop:
                    self.samples.clear()
                    reason = "near_stop"
                elif abs(x) < .0005:
                    reason = "insufficient_excitation"
                else:
                    self.samples.append((x, y))
                    reason = "insufficient_excitation"
                    if self.adapt and len(self.samples) >= 20:
                        data = np.asarray(self.samples)
                        energy = float(data[:, 0] @ data[:, 0])
                        if energy > 1e-5:
                            alpha = float(np.clip(data[:, 0] @ data[:, 1] / energy,
                                                  1-np.exp(-self.control_dt/1.0),
                                                  1-np.exp(-self.control_dt/.05)))
                            self.predictor.rail_lag_s = float(-self.control_dt/np.log1p(-alpha))
                            reason = "updated"
                    elif not self.adapt:
                        reason = "frozen"
            elif self.previous_stamp is not None:
                self.samples.clear()
                reason = "invalid_timestamp"
            self.previous_stamp = float(stamp)
            self.previous_encoder = float(encoder)
        else:
            self.samples.clear()
            self.previous_stamp = None
            self.previous_encoder = None
            reason = "invalid_encoder"
        command = super().__call__(observation, reference)
        self.command_queue.append(command.rail_position)
        target = self.command_queue.popleft()
        target = float(np.clip(target, *self.vehicle.rail_range))
        substeps = round(self.control_dt / self.vehicle.timestep)
        refs = []
        for _ in range(substeps):
            increment = self.vehicle.rail_reference_slew_rate * self.vehicle.timestep
            self.applied_reference += float(np.clip(target-self.applied_reference, -increment, increment))
            refs.append(self.applied_reference)
        self.reference_for_interval = float(np.mean(refs))
        self.last_diagnostics.update(rail_tau_s=float(self.predictor.rail_lag_s),
            rail_adaptation_status=reason, rail_innovation_m=innovation,
            reconstructed_rail_reference_m=self.applied_reference)
        return command


def offline_adaptive_rail_mpc(vehicle):
    return AdaptiveRailMPC(vehicle)


def offline_frozen_rail_mpc(vehicle):
    return AdaptiveRailMPC(vehicle, adapt=False)
