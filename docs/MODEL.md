# Dynamics and provenance

## Reference profile

`bluerov2_reference.yaml` describes the BlueROV2 Heavy of von Benzon et al. (2022). The profile keeps the published mass of 13.5 kg and displaced volume of 0.0134 m3. These imply slightly negative buoyancy; the old forced-neutral defaults were removed.

| Parameter | Value | Origin in publication |
|---|---|---|
| Gravity, water density | 9.82 m/s2; 1000 kg/m3 | Table A1 constants |
| Dry mass, displaced volume | 13.5 kg; 0.0134 m3 | Experimental, Table A1 |
| Inertia diagonal | 0.26, 0.23, 0.37 kg m2 | CAD, Table A1 |
| Center of buoyancy in local FLU | 0, 0, +0.01 m | CAD; converted from FRD |
| Added-mass diagonal | 6.36, 7.12, 18.68 kg; 0.189, 0.135, 0.222 kg m2 | Empirical estimate, section 4.3 |
| Linear translation damping | 13.7, 0, 33 | Pool identification, Table A1 |
| Quadratic translation damping | 141, 217, 190 | Pool identification, Table A1 |
| Linear angular damping | 0, 0.8, 0 | Pool identification, Table A1 |
| Quadratic angular damping | 1.19, 0.47, 1.5 | Pool identification, Table A1 |
| Bounding dimensions | 0.46 x 0.58 x 0.38 m (length x width x height) | CAD, Table 5 |

Damping is diagonal, as in equations (10)/(11). Added mass is also diagonal. The benchmark does not assume these coefficients came from CFD or direct added-mass measurements. Section 4.3 explicitly notes uncertainty in their estimate.

The eight motor positions/directions reproduce Table A1 literally. Its third horizontal direction angle is printed as 3*pi/4, which is unusual for a symmetric layout; this is recorded in the configuration rather than silently changed. The allocation therefore reproduces the printed table, not an independently verified current manufacturer CAD. Numerical validation uses prescribed body wrenches to avoid conflating actuator-layout uncertainty with hydrodynamic reproduction.

## Coordinates and water forces

Internal coordinates are X-forward, Y-left, Z-up (FLU); the world is Z-up. The paper/oracle uses X-forward, Y-starboard, Z-down (FRD/NED). Conversion is the proper rotation diag(1,-1,-1), applied to positions, velocities, forces and angular components. Quaternions are wxyz. All units are SI.

MuJoCo supplies articulated rigid-body inertia, gravity and mechanical Coriolis effects. The added-mass term enters the generalized inertia as

```text
M_wet = M_MuJoCo + J_body.T @ M_added @ J_body
```

Every physics substep rebuilds the mechanical matrix via step1, adds this term, refactors it, then calls step2. Gravity still uses the actual dry mass. Added mass is not simulated using the previous acceleration and is not disguised as extra gravitational mass.

For a free-root hull and constant world-frame current, the body-coordinate hydrodynamic bias is

```text
nu_relative = [R.T @ (v_world-current_world), omega_body]
tau_added_bias = M_added @ [omega_body cross v_relative, 0]
                 - C_added(nu_relative) @ nu_relative
tau_damping = -D_linear*nu_relative - D_quadratic*abs(nu_relative)*nu_relative
```

The first term converts the body-velocity derivative into MuJoCo's world-translation/free-joint coordinates. CPU uses the upstream Fossen `m2c` routine to compute C_added. GPU implements its diagonal specialization. The added matrix acts at the hull origin, not at the moving total center of gravity.

Buoyancy is rho*volume*g in world +Z, applied at the published center of buoyancy. The engine handles the weight of the hull and any internal articulated mass. Native density/viscosity fluid terms are zero to avoid counting water forces twice.

The published profile assumes constant, spatially uniform, irrotational current. A rollout rejects a change in current instead of silently ignoring current-acceleration terms. Different constant currents can be assigned to different GPU worlds.

## Actuators

Inputs are normalized voltage in [-1,1], as defined in equation (18), not raw PWM. The T200 target force is

```text
F(u) = -140.3*u^9 +389.9*u^7 -404.1*u^5 +176*u^3 +8.9*u
K(s) = (6136*s +108700)/(s^3 +89*s^2 +9258*s +108700)
```

The third-order state is advanced by exact zero-order-hold discretization of K(s) using scipy.linalg.expm. Body forces/moments are obtained from each configured direction and position, following equations (14)/(15). The demo's pseudoinverse allocation is only a scripted motor test, not a learned controller.

## Moving-mass design variant

`generic_rov.yaml` inherits the reference hull/water model but replaces its actuators with two horizontal motors and redistributes 0.70 kg of its mass to an articulated internal rail. The updated candidate design uses a steel-density block (62 × 40 × 36 mm), ±180 mm joint range and an 80 mm/s limit on the commanded position reference. This is not a physical carriage-speed limit. The complete block fits within the reference 460 mm longitudinal envelope at both endpoints. These remain unmeasured design assumptions. Total mass and centered total inertia are preserved by subtracting the internal block's mass/inertia from the hull. MuJoCo computes the changing inertia and gravity effect when the rail moves.

The web viewer renders an open frame, the slider/guide, and original public Blue Robotics T200
meshes. The tube, end windows, float shapes, battery, camera and electronics blocks were removed
from the display because their layered appearance changed with camera angle and the added
internals were illustrative. The geometry is not a CFD model or a newly calibrated hull. The
slider position shown is the physical joint state, not a magnified animation. The continuous showcase uses classical surge/yaw feedback and
pitch/rail depth guidance with the actual motor/slider actions; it is not a learned policy. Its
depth guard has only been tested in the nominal demonstration, not proved safe under arbitrary
disturbances or hardware conditions.

The rail uses a force-limited joint motor, a slew-limited position reference, and PD feedback with joint-only gravity feedforward. Its commanded joint effort is kp*(reference-position)-kv*velocity + moving_mass*g*R[2,0], clipped to the declared motor-force limit. This standard control law prevents the constant gravity load from displacing the position servo's equilibrium. It does not cancel the weight/torque on the hull or change buoyancy. Gains, reference slew limits and force limits remain candidate design values, not a calibrated real motor. Native soft joint limits can allow small penetration; there is no teleportation or velocity clipping.

The reference hull geometry is fixed when the mass moves, so its water coefficients do not change artificially with internal inertia. These coefficients would need identification or defensible estimates for a differently shaped custom hull.

### Team ROV provisional profile

`configs/thibault_rov_provisional.yaml` describes the Oct. 29 Safe Plan concept.
It replaces the earlier generic 0.70 kg / ±0.18 m design variant with the
current CAD estimates of 5.3 kg total mass, a 0.48 kg lead allowance and
±0.07 m travel. The U2 Mini is represented by a static piecewise map using
only manual full-throttle points at 14 V; the straight-line map and immediate
response are placeholders. This input is a normalized ESC command, not the
T200's normalized-voltage model or an actual PWM waveform.

Buoyancy, inertia, moving-block dimensions, stepper response and all water
coefficients are provisional. The hydrodynamic coefficients still come from
the BlueROV2 reference and require identification for this hull. Use the CPU
backend only; Warp explicitly rejects the U2 profile because its motor kernel
implements the published T200 response. See
`docs/THIBAULT_ROV_PROFILE.md` for the hardware sources and pre-control
measurements. This profile is not validated by the reference CPU oracle.

## Operating scope

This is a fully submerged vehicle-dynamics model for controller development. No tether, surface entry/exit, wall interaction, detailed turbulence or thruster wash is included. Optional causal measurement proxies add declared noise, rates, delay and position dropout; they do not model camera images, refraction, raw IMU physics or fusion. Geometry is a bounding box for visualization/domain checks, not a CFD mesh. Leaving the submerged operating domain or producing nonfinite states raises an error, including in GPU batches.

Independent mathematical reproduction and CPU/GPU agreement verify this implementation. They do not rerun the authors' experimental validation and do not validate our custom hardware.
