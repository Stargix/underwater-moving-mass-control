import numpy as np
import pytest
import torch
from rov_mjlab.sensors import Measurements, SensorCfg
from rov_mjlab.sim.cuda_cruise_sensors import CruisePositionSensor


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")
def test_delayed_position_and_filter_match_cpu():
    seeds=[131,132,133]
    gpu=CruisePositionSensor(seeds,40)
    cpu=[Measurements(SensorCfg(position_std_m=.005,position_delay_s=.08,velocity_filter_s=.5),50,s) for s in seeds]
    for tick in range(40):
        positions=np.array([[.2*tick/50,.01*i,-3+.001*tick] for i in range(3)])
        pos,vel,age,valid=gpu.update(torch.tensor(positions,device="cuda"))
        for i,sensor in enumerate(cpu):
            truth={"time_s":tick/50,"position_world_m":positions[i],"quaternion_wxyz":np.array([1.,0.,0.,0.]),
                   "angular_velocity_world_rad_s":np.zeros(3),"rail_position_m":0.}
            obs=sensor.update(truth)
            if obs.get("linear_velocity_world_m_s") is not None:
                assert valid
                np.testing.assert_allclose(pos[i].cpu().numpy(),obs["position_world_m"],atol=1e-12)
                np.testing.assert_allclose(vel[i].cpu().numpy(),obs["linear_velocity_world_m_s"],atol=1e-12)
                assert abs(age-obs["position_age_s"])<1e-10
            else:
                assert not valid
