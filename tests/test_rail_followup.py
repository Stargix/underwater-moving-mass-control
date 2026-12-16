import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_analysis_pairs_same_case_seed_and_controller(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"seeds": [101]}))
    for stage, peak in (("phase_nominal_model", 0.2), ("phase_matched_model", 0.1)):
        folder = tmp_path / stage
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps([{
            "case": "aligned_turn8_depth16_dir1", "seed": 101, "controller": "mpc",
            "metrics": {"tracking_success": peak < 0.15, "peak_absolute_error_m": peak},
        }]))
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_rail_followup.py"), str(tmp_path)], check=True)
    with (tmp_path / "matched_model_pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 1
    assert float(pairs[0]["peak_error_delta_matched_minus_nominal_m"]) == -0.1
    assert pairs[0]["success_nominal_model"] == "0"
    assert pairs[0]["success_matched_model"] == "1"
