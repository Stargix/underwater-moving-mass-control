# Sources actually used

## Vehicle and actuator parameters

von Benzon, M.; Fogh Sorensen, F.; Uth, E.; Jouffroy, J.; Liniger, J.; Pedersen, S. (2022). **An Open-Source Benchmark Simulator: Control of a BlueROV2 Underwater Robot**, JMSE 10(12), 1898. DOI [10.3390/jmse10121898](https://doi.org/10.3390/jmse10121898).

[Publisher PDF archived by Aalborg University](https://vbn.aau.dk/ws/portalfiles/portal/505520780/jmse_10_01898.pdf), CC BY 4.0. Retained locally in `references/bluerov2_benchmark.pdf`. Table A1 provides the physical/hydrodynamic values and their origin; Table 5 gives dimensions; equations (18)/(19) give the T200 static curve and third-order response; equation (20) gives current-relative dynamics. Appendix A was rendered and visually checked during transcription.

The authors' [MATLAB/Simulink repository](https://github.com/ROV-Simulator/ROV-Simulator) was inspected as provenance, not installed, run or copied. We reproduce the published no-tether equations with independent numerical checks. We have not rerun their experimental trials. The publication's measured damping/thrust validation is distinct from its empirically estimated added-mass coefficients (section 4.3).

## Reused source code

[Thor Fossen's PythonVehicleSimulator](https://github.com/cybergalactic/PythonVehicleSimulator), pinned to `a93d1938ba1f78f2580c24c73f003091b2f03cd0`, MIT.

- Upstream file: `src/python_vehicle_simulator/lib/gnc.py`.
- Local copy: `src/rov_mjlab/_vendor/fossen_gnc.py`, byte-for-byte unchanged.
- License retained at `src/rov_mjlab/_vendor/PVS_LICENSE.txt`.
- CPU hydrodynamics calls its `m2c` directly. The independent FRD/NED oracle also calls `gvect`, `Rzyx` and `Tzyx`. GPU's diagonal-mass Coriolis expression is a port checked against this source.
- SHA256 values and exact URLs are in `docs/source_manifest.json`; a test checks source integrity. The vendored file is excluded from formatting.

[Fossen's marine craft equations](https://www.fossen.biz/html/marineCraftModel.html) explain the rigid-body/added-mass split, Coriolis terms, damping, restoring forces and constant irrotational current. The generalized-coordinate adapter connecting those equations to MuJoCo is local code, verified against the independent body-state oracle.

## Mechanics and stepping

MuJoCo and MuJoCo Warp are pinned at 3.11.0; exact dependency artifacts are in `uv.lock`. The adapter uses the public two-phase step and factorization APIs. `body simple="false"` retains the complete mass-matrix sparsity needed by anisotropic added mass; this option is documented in the [MuJoCo XML reference](https://mujoco.readthedocs.io/en/latest/XMLreference.html#body) and [3.11 changelog](https://mujoco.readthedocs.io/en/stable/changelog.html).

Native fluid forces are disabled so they do not duplicate the published marine model. mjlab is installed for later RL integration; it is not the source of the marine dynamics.

The prototype's internal rail uses standard PD feedback plus gravity feedforward, as described in [Lynch and Park, Modern Robotics, chapter 11.4](https://modernrobotics.northwestern.edu/nu-gm-book-resource/11-4-motion-control-with-torque-or-force-inputs-part-3-of-3/). This is an implemented low-level joint controller, not a published BlueROV2 component or an experimentally identified actuator.

## Independent moving-mass and FinsSim checks

Rambech, Saksvik and Hassani, [Combining Moving Mass Actuators and Manoeuvring Models for Underwater Vehicles](https://arxiv.org/abs/2510.25479), 2025, section 2, motivates checking the coupled kinetic matrix and keeping the hull origin fixed. Our seven-DOF oracle is a local rail-constrained Lagrangian derivation with a finite block inertia and full position derivative of its mass matrix. It is not copied from their source, and does not make their slow-mass approximation. Random accelerations, the kinetic matrix and ideal energy convergence are checked independently of MuJoCo's mechanical equations.

[FinsSimIsaacLab](https://github.com/IWIN-FINS/FinsSimIsaacLab), commit `67652ea3994f0d6bf3204203a07e55c72d555e94`, Apache-2.0: unchanged `physics/core.py`, license and notice retained under `references/finssim/` for tests only. Shared damping and added-mass Coriolis are executed against that actual code with matching parameters and relative flow. Its inverse-quaternion helper fails norm preservation at nonzero inclination in our check, so it is not used as a hydrostatic rotation oracle; our rotations are compared with SciPy. This does not establish an issue in other backends or physical trials. See `RESEARCH_BASE.md` for the isolated discrepancy, engine decision and limits.

## Maneuver selection and guidance

F. Repoulias and E. Papadopoulos, “Planar Trajectory Planning and Tracking Control Design for Underactuated AUVs,” *Ocean Engineering*, vol. 34, nos. 11–12, pp. 1650–1667, 2007, DOI [10.1016/j.oceaneng.2006.11.007](https://doi.org/10.1016/j.oceaneng.2006.11.007). This is the primary support for smooth planar-turn references; it studies constant-depth circular and sinusoidal trajectories.

S. Bhat, C. Panteli, I. Stenius, and D. V. Dimarogonas, “Nonlinear Model Predictive Control for Hydrobatics: Experiments with an Underactuated AUV,” *Journal of Field Robotics*, vol. 40, no. 7, pp. 1840–1859, 2023, DOI [10.1002/rob.22218](https://doi.org/10.1002/rob.22218). Its transit, 90-degree tight turn, vertical positioning, and helical inspection motivate maneuver families and model-based comparison. Its actuation differs from the team's fixed-thruster/moving-mass concept; it does not validate this vehicle or establish novelty for an overlap sweep.

T. I. Fossen and K. Y. Pettersen, “On Uniform Semiglobal Exponential Stability of Proportional Line-of-Sight Guidance Laws,” *Automatica*, vol. 50, no. 11, pp. 2912–2917, 2014, DOI [10.1016/j.automatica.2014.10.018](https://doi.org/10.1016/j.automatica.2014.10.018). This supports the look-ahead line-of-sight guidance structure used in the cascade.

M. Santhakumar and T. Asokan, “Planar Tracking Control of an Underactuated Autonomous Underwater Vehicle,” 2011. This numerical paper is a secondary example of smooth circle and sinusoidal reference use, not a primary validation source.
