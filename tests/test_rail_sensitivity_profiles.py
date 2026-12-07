from rov_mjlab.params import load_config


def test_rail_sensitivity_profiles_change_one_parameter_each():
    nominal = load_config("configs/thibault_rov_provisional.yaml")
    slower = load_config("configs/charlie_sensitivity_slew_only.yaml")
    weaker = load_config("configs/charlie_sensitivity_servo_only.yaml")
    assert slower.rail_reference_slew_rate == nominal.rail_reference_slew_rate / 2
    assert slower.rail_kp == nominal.rail_kp
    assert slower.rail_max_force == nominal.rail_max_force
    assert weaker.rail_kp == nominal.rail_kp / 2
    assert weaker.rail_reference_slew_rate == nominal.rail_reference_slew_rate
    assert weaker.rail_max_force == nominal.rail_max_force
