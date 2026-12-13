from __future__ import annotations

import mujoco

from .frames import yaw_quaternion
from .params import ROVCfg

cadfilename = "configs/meshes/charlie_model_simplified.stl"

def make_xml(cfg: ROVCfg) -> str:
    def vec(v):
        return " ".join(f"{x:.17g}" for x in v)

    rail, actuator = "", ""
    if cfg.moving_mass > 0:
        lo, hi = cfg.rail_range
        rail = f'''<body name="moving_mass">
          <joint name="rail" type="slide" axis="1 0 0" range="{lo} {hi}"/>
          <inertial pos="0 0 0" mass="{cfg.moving_mass}" diaginertia="{vec(cfg.moving_inertia)}"/>
          <geom name="mass_visual" type="box"
                size="{vec([v / 2 for v in cfg.moving_dimensions])}"
                contype="0" conaffinity="0" mass="0"/>
        </body>'''
        actuator = f"""<actuator>
          <motor name="rail_servo" joint="rail"
                 ctrllimited="true"
                 ctrlrange="-{cfg.rail_max_force} {cfg.rail_max_force}"
                 forcelimited="true"
                 forcerange="-{cfg.rail_max_force} {cfg.rail_max_force}"/>
        </actuator>"""

    sites = "".join(
        f'<site name="thruster_{i}" pos="{vec(t.position)}" size="0.025"/>'
        for i, t in enumerate(cfg.thrusters)
    )

    return f'''<mujoco model="published_rov_reference">
      <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>

      <asset>
        <mesh name="rov_mesh"
              file="{cadfilename}"
              scale="0.001 0.001 0.001"/>
      </asset>

      <option timestep="{cfg.timestep}"
              integrator="Euler"
              gravity="0 0 -{cfg.gravity}"
              density="0" viscosity="0"/>

      <worldbody>
        <body name="rov"
              pos="{vec(cfg.initial_position)}"
              quat="{vec(yaw_quaternion(cfg.initial_yaw))}">
          <freejoint name="root"/>
          <inertial pos="0 0 0"
                    mass="{cfg.base_mass}"
                    diaginertia="{vec(cfg.base_inertia)}"/>

          <geom name="hull_visual"
                type="mesh"
                mesh="rov_mesh"
                contype="0"
                conaffinity="0"
                mass="0"/>

          {sites}
          {rail}
        </body>
      </worldbody>
      {actuator}
    </mujoco>'''



def make_model(cfg: ROVCfg) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(make_xml(cfg))


def write_xml(cfg: ROVCfg, path: str) -> None:
    from pathlib import Path

    Path(path).write_text(make_xml(cfg), encoding="utf-8")
