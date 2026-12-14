"""Open-frame, solid-part visualization; CAD does not define hydrodynamics."""

from dataclasses import dataclass
from functools import lru_cache
from math import radians
from pathlib import Path

import trimesh


@dataclass
class Part:
    name: str
    mesh: trimesh.Trimesh
    color: tuple[int, int, int]


@lru_cache(maxsize=1)
def t200_mesh():
    path = Path(__file__).parent / "assets/t200/T200-display-lod.STL"
    mesh = trimesh.load_mesh(path)
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    mesh.apply_scale(0.001)  # CAD is in mm; T200 axis is +Z.
    return mesh


def assembly_parts(cfg):
    parts = []

    def add(name, mesh, color, position=(0, 0, 0)):
        mesh.apply_translation(position)
        parts.append(Part(name, mesh, color))

    def box(name, extents, position, color=(55, 70, 80)):
        add(name, trimesh.creation.box(extents), color, position)

    def cylinder_x(radius, length):
        mesh = trimesh.creation.cylinder(radius, length, sections=32)
        mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], [1, 0, 0]))
        return mesh

    # Procedural frame, slider guides, lead screw, and rail stops disabled so
    # the configured CAD mesh is the only body geometry shown by assembly_parts.
    # Restore this block if you want those assembly details in the viewer.
    length = 2 * cfg.radii[0] - 0.02
    if cfg.actuation_model == "piecewise_static":
        frame_y = cfg.radii[1] - 0.014
        frame_top = cfg.radii[2] - 0.01
        frame_bottom = -frame_top
        rail_length = min(length, cfg.rail_range[1] - cfg.rail_range[0] + 0.11)
    else:
        frame_y, frame_top, frame_bottom = 0.235, 0.105, -0.115
        rail_length = length
    # for side in (-1, 1):
    #     for z in (frame_bottom, frame_top):
    #         box(f"frame_long_{side}_{z}", (length, 0.014, 0.014), (0, side * frame_y, z))
    #     for x in (-0.19, 0.19):
    #         box(
    #             f"frame_upright_{side}_{x}",
    #             (0.016, 0.014, frame_top - frame_bottom),
    #             (x, side * frame_y, (frame_top + frame_bottom) / 2),
    #         )
    #         box(
    #             f"crossbar_{side}_{x}",
    #             (0.014, frame_y, 0.014),
    #             (x, side * frame_y / 2, frame_bottom),
    #         )
    if cfg.moving_mass:
        for side in (-1, 1):
            add(
                f"slider_guide_{side}",
                cylinder_x(0.003, rail_length),
                (165, 176, 185),
                (0, side * 0.030, 0),
            )
        add(
            "lead_screw",
            cylinder_x(0.002, rail_length),
            (170, 178, 182),
            (0, 0, -0.026),
        )
        for endpoint in cfg.rail_range:
            box(
                f"rail_stop_{endpoint}",
                (0.008, 0.068, 0.012),
                (endpoint, 0, -0.026),
                (225, 103, 48),
            )
    if cfg.visual_mesh_path is not None:
        cad_mesh = trimesh.load_mesh(cfg.visual_mesh_path)
        cad_mesh.apply_scale(cfg.visual_mesh_scale)
        cad_mesh.apply_transform(
            trimesh.transformations.euler_matrix(
                *(radians(angle) for angle in cfg.visual_mesh_rotation_deg), axes="sxyz"
            )
        )
        cad_mesh.apply_translation(cfg.visual_mesh_offset)
        parts.append(Part("cad_visual", cad_mesh, (142, 158, 168)))
    # Procedural thruster meshes disabled; restore this loop to show them again.
    # for i, thruster in enumerate(cfg.thrusters):
    #     if cfg.actuation_model == "piecewise_static":
    #         # U2 Mini envelope only; a CAD mesh is not present in the hardware repo.
    #         mesh = cylinder_x(0.0385, 0.0958)
    #     else:
    #         mesh = t200_mesh().copy()
    #     mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], thruster.direction))
    #     add(f"thruster_{i}", mesh, (56, 63, 73), thruster.position)
    return parts
