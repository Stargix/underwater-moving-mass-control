# CAD integration

Start from the paper release and create a feature branch, for example `git switch -c feature/cad-vehicle`. Keep the paper's provisional plant available for reproducing existing experiments.

The team's assembly is in the hardware repository linked from the paper. The source assembly uses Autodesk Inventor IAM and IPT files. Export an assembly with part placements to STEP or meshes before importing it into MuJoCo. Record the source revision, exported units and coordinate transforms.

First add visuals as non-colliding, zero-mass geometries attached to the existing hull and carriage. Verify that mass, inertia, joint limits and trajectories remain unchanged. Rendering the CAD does not validate the dynamics.

For a separate physical plant, document how hull and carriage mass, center of mass, inertias, rail travel and actuator properties were obtained. Hydrodynamics and thrust response require separate evidence. Use a new configuration and run numerical and controller checks before comparing it with the paper results.
