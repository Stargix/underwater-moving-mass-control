import numpy as np
import pytest

from rov_mjlab import experiments
from rov_mjlab.experiments import TrialCfg, run_trial
from rov_mjlab.params import load_config
from rov_mjlab.references import Maneuver
from rov_mjlab.scenarios import Command


def test_deadline_holds_last_accepted_before_normal_delay(monkeypatch):
    times = iter([0.0, 0.01, 1.0, 1.03, 2.0, 2.01])
    monkeypatch.setattr(experiments, "perf_counter", lambda: next(times))
    commands = iter([Command(0.1, 0.1, 0.01), Command(0.2, 0.2, 0.02), Command(0.3, 0.3, 0.03)])
    result = run_trial(
        load_config("configs/generic_rov.yaml"),
        TrialCfg(duration_s=0.06, command_delay_s=0.02, deadline_s=0.02),
        Maneuver(),
        lambda obs, ref: next(commands),
        controller_name="scripted",
    )
    assert [x["deadline_missed"] for x in result.actions] == [False, True, False]
    np.testing.assert_allclose([x["requested_motors"][0] for x in result.actions], [0.1, 0.2, 0.3])
    np.testing.assert_allclose([x["submitted_motors"][0] for x in result.actions], [0.1, 0.1, 0.3])
    np.testing.assert_allclose([x["applied_motors"][0] for x in result.actions], [0, 0.1, 0.1])
    np.testing.assert_allclose([x["submitted_rail_m"] for x in result.actions], [0.01, 0.01, 0.03])


@pytest.mark.parametrize("deadline", [0, -1, float("nan"), float("inf")])
def test_deadline_must_be_positive_and_finite(deadline):
    with pytest.raises(ValueError):
        TrialCfg(deadline_s=deadline)
