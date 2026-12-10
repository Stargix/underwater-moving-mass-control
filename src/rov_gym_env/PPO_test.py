from stable_baselines3 import PPO
import numpy as np
from rov_gym_env.rov_gym_env import ROVTrajectoryEnv, view_policy

trajectory = np.array([[0.0, 0.5, 0.0, 0.0], 
                    [1.0, 1.0, 0.5, 0.0], 
                    [2.0, 1.5, 1.0, 0.0], 
                    [3.0, 2.0, 1.5, 0.0], 
                    [4.0, 2.5, 1.0, 0.0], 
                    [5.0, 3.0, 0.5, 0.0], 
                    [6.0, 3.5, 0.0, 0.0], 
                    [7.0, 4.0, -0.5, 0.0], 
                    [8.0, 4.5, -1.0, 0.0], 
                    [9.0, 5.0, -1.5, 0.0],
                    [10.0, 1.5, 0.0, 0.0]])

env = ROVTrajectoryEnv(trajectory)  # rows: [time_s, x_m, y_m, z_m]
model = PPO.load("path/to/model") # I have to make a model to test this
view_policy(env, model)