import numpy as np

from rov_mjlab.experiments import Trial, TrialCfg
from rov_mjlab.params import load_config
from rov_mjlab.references import make_coordination_benchmark, make_maneuver_benchmark


def test_coordination_angle_sweep_holds_depth_and_phase_timing_fixed():
    def reference(case, angle):
        return make_coordination_benchmark(
            case, (0, 0, -3), turn_angle_rad=np.deg2rad(angle),
            turn_duration_s=8.0, depth_duration_s=16.0, depth_distance_m=0.25,
            separation_s=4.0,
        )

    overlap = reference("combined-overlap", 90)
    separated = reference("combined-separated", 90)
    mild = reference("combined-overlap", 45)
    depth = reference("depth-only", 90)
    turn = reference("turn-only", 90)
    center = overlap.depth_start_s + overlap.depth_duration_s / 2
    assert overlap.turn_start_s + overlap.turn_duration_s / 2 == center
    assert separated.turn_start_s + separated.turn_duration_s + 4 == overlap.depth_start_s
    assert separated.reference_demand_overlap_s == 0
    assert overlap.reference_demand_overlap_s > 0
    assert mild.turn_duration_s == overlap.turn_duration_s
    assert mild.turn_angle_rad == overlap.turn_angle_rad / 2

    times = np.linspace(0, overlap.duration_s, 51)
    positions, _ = overlap.preview(times)
    for matching in (separated, mild, depth):
        assert matching.duration_s == overlap.duration_s
        np.testing.assert_array_equal(matching.preview(times)[0][:, 2], positions[:, 2])
    np.testing.assert_array_equal(turn.preview(times)[0][:, :2], positions[:, :2])


def test_overlap_sweep_measures_reference_rate_coincidence():
    separated = make_maneuver_benchmark("combined-separated")
    partial = make_maneuver_benchmark("combined-partial")
    overlap = make_maneuver_benchmark("combined-overlap")

    assert separated.reference_demand_overlap_s == 0.0
    assert 0.0 < partial.reference_demand_overlap_s < overlap.reference_demand_overlap_s
    assert make_maneuver_benchmark("turn-only").reference_demand_overlap_s == 0.0
    combined_reversal = make_maneuver_benchmark("combined-reversal")
    assert combined_reversal.reference_demand_overlap_s > 0.0


def test_depth_reversal_returns_to_initial_depth_with_smooth_join():
    reference = make_maneuver_benchmark("depth-reversal")
    z0 = reference.start_position_world_m[2]

    assert reference.sample(10.0)[0][2] == z0
    assert reference.sample(18.0)[0][2] == z0 - 0.12
    assert reference.sample(26.0)[0][2] == z0
    np.testing.assert_allclose(reference.sample(18.0)[1][2], 0.0, atol=1e-12)
    np.testing.assert_allclose(reference.acceleration(18.0)[2], 0.0, atol=1e-12)
    assert [phase[0] for phase in reference.phases].count("depth_ascent") == 1


def test_combined_reversal_overlaps_turn_with_descent_and_ascent():
    reference = make_maneuver_benchmark("combined-reversal")
    phase_times = {name: (start, end) for name, start, end in reference.phases}
    assert phase_times["turn"] == (14.0, 22.0)
    assert phase_times["depth_descent"] == (10.0, 18.0)
    assert phase_times["depth_ascent"] == (18.0, 26.0)


def test_success_requires_the_maneuver_to_finish():
    reference = make_maneuver_benchmark("combined-reversal")
    vehicle = load_config("configs/thibault_rov_provisional.yaml")

    def trial_for(times):
        states = [
            {"time_s": time_s, "position_world_m": reference.sample(time_s)[0]} for time_s in times
        ]
        return Trial(
            vehicle,
            TrialCfg(tracking_tolerance_m=0.1),
            reference,
            "test",
            states,
            [],
            [],
            [],
            [],
            {},
            "completed",
            None,
        )

    assert trial_for([0.0, 15.0]).metrics()["tracking_success"] is False
    assert trial_for([0.0, 14.0, 18.0, 22.0, 26.0, 40.0]).metrics()["tracking_success"] is True
    incomplete = trial_for([0.0, 14.0, 18.0, 22.0, 26.0, 35.0])
    assert incomplete.metrics()["tracking_success"] is False
    poor_recovery = trial_for([0.0, 14.0, 18.0, 22.0, 26.0, 38.0, 40.0])
    poor_recovery.states[-2]["position_world_m"] += np.array([0.2, 0.0, 0.0])
    assert poor_recovery.metrics()["tracking_success"] is False


def test_horizontal_reference_derivatives_match_segmented_quadrature():
    reference = make_maneuver_benchmark("combined-overlap")
    for time_s in (5.9, 6.1, 13.9, 14.1, 18.0, 21.9, 22.1, 35.9, 36.1):
        epsilon = 1e-4
        before = reference.sample(time_s - epsilon)
        after = reference.sample(time_s + epsilon)
        numerical_velocity = (after[0] - before[0]) / (2 * epsilon)
        np.testing.assert_allclose(reference.sample(time_s)[1], numerical_velocity, atol=2e-6)
        numerical_acceleration = (after[1] - before[1]) / (2 * epsilon)
        np.testing.assert_allclose(
            reference.acceleration(time_s), numerical_acceleration, atol=2e-5
        )
