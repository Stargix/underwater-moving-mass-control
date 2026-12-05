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
