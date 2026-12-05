from rov_mjlab.params import load_config
from rov_mjlab.spatial_variants import random_plant


def test_random_plants_are_reproducible_and_preserve_nominal():
    nominal = load_config("configs/thibault_rov_provisional.yaml")
    first = random_plant(nominal, 101)
    assert first == random_plant(nominal, 101)
    assert first != random_plant(nominal, 102)
    assert first.mass == nominal.mass
    assert first.provenance["sensitivity_seed"] == 101
    assert 0.8 <= first.rail_max_force / nominal.rail_max_force <= 1.2
    assert 0.98 <= first.volume / nominal.volume <= 1.02
