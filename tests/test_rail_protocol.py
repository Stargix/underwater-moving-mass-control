import importlib
import sys
from pathlib import Path

import pytest

from rov_mjlab.controllers import rail_horizon_sensitivity as sensitivity
from rov_mjlab.params import load_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
study = importlib.import_module("run_rail_predictor_study")


@pytest.mark.parametrize("horizon", [8, 12])
@pytest.mark.parametrize(
    "method,lag", [("zero", 0.0), ("generic", 0.25), ("calibrated", 0.1751145493)]
)
def test_horizon_changes_only_shared_mpc_setting(method, lag, horizon):
    vehicle = load_config("configs/thibault_rov_provisional.yaml")
    c = getattr(sensitivity, f"{method}_h{horizon}")(vehicle)
    assert c.settings.horizon == horizon
    assert c.settings.prediction_dt == 0.2
    assert c.settings.max_iterations == 60
    assert c.settings.solver_budget_s == 0.5
    assert c.predictor.rail_lag_s == lag


def test_descent_and_combined_are_distinct_without_touching_reserved_seeds():
    refs = study.references()
    assert len(refs["descent"].depths) == 1
    assert not refs["descent"].turns
    assert len(refs["combined"].depths) == 2
    assert len(refs["combined"].turns) == 1


def test_freeze_writes_manifest_without_starting_workers(tmp_path, monkeypatch):
    import json

    class ForbiddenPool:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Freeze must not start workers")

    monkeypatch.setattr(study, "ProcessPoolExecutor", ForbiddenPool)
    output = tmp_path / "frozen"
    monkeypatch.setattr(
        sys, "argv", ["runner", "--phase", "reserved-a", "--output", str(output), "--freeze"]
    )
    study.main()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["seeds"] == list(range(401, 411))
    assert manifest["cases"] == ["combined", "descent"]
    assert manifest["protocol"]["corridor_m"] == {"lateral": 0.05, "vertical": 0.04}
    assert sorted(p.name for p in output.iterdir()) == ["manifest.json"]


def test_runner_logs_all_outcomes_even_if_a_job_raises(tmp_path, monkeypatch):
    import json
    from concurrent.futures import Future

    class SynchronousPool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, job):
            future = Future()
            try:
                future.set_result(fn(job))
            except ValueError as exc:
                future.set_exception(exc)
            return future

    def fake_run(job):
        if job[1] == "zero" and job[3] == "combined" and job[4] == 401:
            raise ValueError("controlled worker failure")
        return {"simulation_status": "completed"}

    monkeypatch.setattr(study, "ProcessPoolExecutor", SynchronousPool)
    monkeypatch.setattr(study, "run_one", fake_run)
    output = tmp_path / "campaign"
    monkeypatch.setattr(sys, "argv", ["runner", "--phase", "reserved-a", "--output", str(output)])
    with pytest.raises(RuntimeError, match="campaign jobs failed"):
        study.main()
    outcomes = [json.loads(x) for x in (output / "job_outcomes.jsonl").read_text().splitlines()]
    assert len(outcomes) == 120
    assert sum(x["status"] == "error" for x in outcomes) == 2
    assert all("traceback" in x for x in outcomes if x["status"] == "error")
