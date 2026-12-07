import json
import subprocess
import sys


def test_analysis_pairs_within_plant_and_builds_rate_grid(tmp_path):
    rows = []
    for plant, baseline, candidate in (("plant_a", True, False), ("plant_b", False, True)):
        for controller, success in (("baseline", baseline), ("candidate", candidate)):
            rows.append(
                {
                    "plant": plant,
                    "case": "aligned_turn8_depth16_dir1",
                    "seed": 7,
                    "controller": controller,
                    "metrics": {"tracking_success": success, "peak_absolute_error_m": 0.1},
                }
            )
    (tmp_path / "summary.json").write_text(json.dumps(rows))
    (tmp_path / "settings.json").write_text(json.dumps({"depth_distance": 0.25}))
    subprocess.run(
        [sys.executable, "scripts/analyze_spatial_benchmark.py", str(tmp_path)], check=True
    )
    analysis = json.loads((tmp_path / "analysis.json").read_text())
    assert len(analysis["success_rates"]) == 4
    differences = {
        row["plant"]: row["success_difference"] for row in analysis["paired_differences"]
    }
    assert differences == {"plant_a": -1, "plant_b": 1}
    assert len(list(tmp_path.glob("frontier_*.png"))) == 4


def test_analysis_reports_all_three_controller_pairs(tmp_path):
    rows = [
        {
            "plant": "plant_a", "case": "aligned_turn8_depth16_dir1", "seed": 7,
            "controller": name,
            "metrics": {"tracking_success": success, "peak_absolute_error_m": 0.1},
        }
        for name, success in [("a", False), ("b", True), ("c", True)]
    ]
    (tmp_path / "summary.json").write_text(json.dumps(rows))
    (tmp_path / "settings.json").write_text(json.dumps({"depth_distance": 0.25}))
    subprocess.run([sys.executable, "scripts/analyze_spatial_benchmark.py", str(tmp_path)], check=True)
    result = json.loads((tmp_path / "analysis.json").read_text())
    pairs = {(row["first_controller"], row["second_controller"]) for row in result["paired_differences"]}
    assert pairs == {("a", "b"), ("a", "c"), ("b", "c")}


def test_phase_interaction_uses_only_matching_plant_seed_and_controller(tmp_path):
    rows = []
    for phase, error in [("aligned", 0.05), ("depth_first", 0.02), ("turn_first", 0.04)]:
        rows.append({
            "plant": "plant_a", "case": f"{phase}_turn8_depth16_dir1", "seed": 7,
            "controller": "a", "metrics": {"tracking_success": True,
                "peak_absolute_error_m": 0.1, "phases": {"depth_1": {"vertical_rmse_m": error}}},
        })
    (tmp_path / "summary.json").write_text(json.dumps(rows))
    (tmp_path / "settings.json").write_text(json.dumps({"depth_distance": 0.25}))
    subprocess.run([sys.executable, "scripts/analyze_spatial_benchmark.py", str(tmp_path)], check=True)
    result = json.loads((tmp_path / "analysis.json").read_text())
    assert len(result["phase_interactions"]) == 1
    assert abs(result["phase_interactions"][0]["aligned_minus_separated_vertical_rmse_m"] - 0.02) < 1e-12
