# Third-party material

`src/rov_mjlab/_vendor/fossen_gnc.py` is an unchanged copy from Thor I. Fossen's PythonVehicleSimulator, commit `a93d1938ba1f78f2580c24c73f003091b2f03cd0`, under its MIT license. The complete upstream license text is retained in `_vendor/PVS_LICENSE.txt`. Attribution and hashes are recorded in `docs/SOURCES.md` and `docs/source_manifest.json`.

Vehicle parameters and actuator equations are attributed to von Benzon et al. (2022), DOI 10.3390/jmse10121898, CC BY 4.0. The published PDF is retained locally for reference. No MATLAB/Simulink source or executable from the authors' repository is copied into this package.

MuJoCo, MuJoCo Warp, NVIDIA Warp and mjlab are runtime dependencies under their distributed Apache-2.0 licenses. Viser and other dependencies retain their respective distribution licenses. Exact versions/artifacts are recorded in `uv.lock`.
`references/finssim/core.py` is an unmodified FinsSimIsaacLab physics reference,
commit `67652ea3994f0d6bf3204203a07e55c72d555e94`, from
https://github.com/IWIN-FINS/FinsSimIsaacLab, distributed under Apache-2.0.
The license and upstream notice are retained in `references/finssim/`. It is imported
only by optional PyTorch reference tests, not by the simulator runtime.

# Visual assets

T200-THRUSTER-R1.STL is the original Blue Robotics CAD from its public documentation repository,
commit `114ed909b456f78512255c0a0d1b8ec5284e2477`, under the repository's CC-BY-SA-4.0 declaration.
The original file, upstream README and license are included under `src/rov_mjlab/assets/t200/`.
Source: https://github.com/bluerobotics/bluerobotics.github.io/blob/114ed909b456f78512255c0a0d1b8ec5284e2477/thrusters/cad/T200-THRUSTER-R1.STL
Runtime visual transformations: millimetres to metres, centering and rotation to each configured
motor axis. The schematic surrounding assembly is new, visual-only project geometry; any
redistributed derived rendering of the T200 mesh must retain attribution and ShareAlike terms.

`T200-display-lod.STL` is a modified/derived, 6,000-triangle visual-only mesh of that same
Blue Robotics CAD, distributed under CC-BY-SA-4.0 with the same attribution. Its generator
and SHA256 are recorded in `scripts/build_visual_lod.py` and `docs/source_manifest.json`.
The original manufacturer's STL remains unchanged and included alongside the display LOD.
