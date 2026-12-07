import importlib.util
import json
import sys
from pathlib import Path


def test_resume_preserves_completed_trial_and_executes_only_missing(monkeypatch, tmp_path):
    script = Path("scripts/run_spatial_benchmark.py")
    spec = importlib.util.spec_from_file_location("spatial_runner", script)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    commands = []

    def simulate(_plant, settings, *_args, **_kwargs):
        commands.append(settings.seed)

    monkeypatch.setattr(runner, "run_trial", simulate)
    monkeypatch.setattr(runner, "evaluate", lambda *_: {"tracking_success": True})
    monkeypatch.setattr(runner, "save_trial", lambda _trial, path: path.mkdir(parents=True))
    output = tmp_path / "campaign"
    argv = [
        str(script),
        "--controller",
        "rov_mjlab.controllers:CascadeController",
        "--seeds",
        "41",
        "42",
        "--output",
        str(output),
    ]
    settings = runner.trial_settings(runner.argument_parser().parse_args(argv[1:]))
    output.mkdir()
    (output / "settings.json").write_text(json.dumps(settings))
    saved = {
        "case": "aligned_turn8_depth16_dir1",
        "plant": settings["config"],
        "seed": 41,
        "controller": settings["controller"][0],
        "metrics": {"tracking_success": False},
    }
    summary = output / "summary.json"
    summary.write_text(json.dumps([saved]))
    previous = output / saved["case"] / "plant_0" / "41" / "0"
    previous.mkdir(parents=True)
    marker = previous / "keep.txt"
    marker.write_text("original trace")
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])

    runner.main()
    runner.main()

    assert commands == [42]
    assert json.loads(summary.read_text())[0] == saved
    assert marker.read_text() == "original trace"
