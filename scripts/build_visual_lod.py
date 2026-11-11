"""Generate a display LOD; retain unchanged upstream CAD. Physics is untouched.

Run: uv run --with fast-simplification==0.2.0 scripts/build_visual_lod.py
"""

import hashlib
from pathlib import Path

import trimesh

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/rov_mjlab/assets/t200/T200-THRUSTER-R1.STL"
assert (
    hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    == "d92047e8755f28209dd2889493475274c5d4a2162b5a81d01210e54c5ceac796"
)
mesh = trimesh.load_mesh(SOURCE)
lod = mesh.simplify_quadric_decimation(face_count=6000, aggression=7)
assert max(abs((lod.bounds - mesh.bounds).ravel())) < 0.5  # millimetres
destination = SOURCE.with_name("T200-display-lod.STL")
lod.export(destination)
print(f"Display triangles: {len(mesh.faces)} -> {len(lod.faces)}")
print(f"SHA256: {hashlib.sha256(destination.read_bytes()).hexdigest()}")
