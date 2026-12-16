import numpy as np

from rov_mjlab.spatial_benchmark import factorial, isolated_factorial, suite


def test_analytic_derivatives_match_position_and_velocity():
    for ref in suite().values():
        for t in np.linspace(0.1, ref.duration_s - 0.1, 31):
            h = 1e-4
            p0, v0 = ref.sample(t - h)
            p1, v1 = ref.sample(t + h)
            _, v = ref.sample(t)
            np.testing.assert_allclose((p1 - p0) / (2 * h), v, atol=2e-7)
            np.testing.assert_allclose((v1 - v0) / (2 * h), ref.acceleration(t), atol=2e-7)


def test_factorial_has_same_horizontal_path_and_varying_overlap():
    cases = factorial()
    samples = [ref.sample(30)[0][:2] for ref in cases.values()]
    for position in samples[1:]:
        np.testing.assert_allclose(position, samples[0])
    overlaps = {name: ref.overlap() for name, ref in cases.items()}
    assert overlaps["aligned"] > overlaps["depth_leads"] > overlaps["depth_first"]
    assert overlaps["aligned"] > overlaps["depth_lags"] > overlaps["turn_first"]


def test_isolated_controls_keep_primitive_and_episode_clock():
    cases = factorial(6, 12, -0.25, turn_direction=-1)
    controls = isolated_factorial(6, 12, -0.25, turn_direction=-1)
    for name, combined in cases.items():
        turn = controls[f"{name}_turn_only"]
        depth = controls[f"{name}_depth_only"]
        assert turn.turns == combined.turns and not turn.depths
        assert depth.depths == combined.depths and not depth.turns
        assert turn.duration_s == depth.duration_s == combined.duration_s
        for time in np.linspace(0, combined.duration_s, 15):
            np.testing.assert_allclose(turn.sample(time)[0][:2], combined.sample(time)[0][:2])
            np.testing.assert_allclose(depth.sample(time)[0][2], combined.sample(time)[0][2])


def test_factorial_grid_fits_transitions_between_speed_ramps():
    for turn in (12, 8, 6):
        for depth in (24, 16, 12):
            for ref in factorial(turn, depth).values():
                for start, duration, _ in ref.turns + ref.depths:
                    assert start >= ref.ramp
                    assert start + duration <= ref.duration_s - ref.stop


def test_s_mirror_and_depth_reversal():
    cases = suite()
    left, right = cases["spatial_s"], cases["spatial_s_mirror"]
    for t in np.linspace(0, left.duration_s, 20):
        a, _ = left.sample(t)
        b, _ = right.sample(t)
        np.testing.assert_allclose(a, [b[0], -b[1], b[2]], atol=1e-10)
    assert np.isclose(left.sample(left.duration_s)[0][2], left.start[2])


def test_speed_variation_follows_the_same_spatial_path():
    cases = suite()
    warped = cases["spatial_s_variable_speed"]
    for time in np.linspace(0, warped.duration_s, 17):
        clock, rate, _ = warped._clock(time)
        assert rate > 0
        position, _ = warped.sample(time)
        expected, _ = cases["spatial_s"].sample(max(clock, 0))
        np.testing.assert_allclose(position, expected)
