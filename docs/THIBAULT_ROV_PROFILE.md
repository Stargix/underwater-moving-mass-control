# Provisional profile for the team's ROV

The profile file is `configs/thibault_rov_provisional.yaml`. The numerical
geometry and mass estimates come from the Oct. 29 Safe Plan concept. The
[hardware repository at aafeca7](https://github.com/LeChatduCheshire/Underwater_swarm_project/tree/aafeca74aafb5fb961a2092062270da390146b61)
contains the November exploded drawing v1.0 and BOM v5.0 reviewed for this profile.

The exploded drawing shows two propulsors, a longitudinal screw and end switches.
Its parts list names two T200 assemblies (B34), while BOM item B39 lists two
ApisQueen U2-45A units. The simulator retains the U2 Mini curve as a provisional
assumption until the team confirms the installed type and exact variant. The
BOM lists a NEMA17 screw assembly with an 8 mm lead and 200 mm screw (B20),
an A4988 driver (B22), two end switches (B31) and a 480 g starting lead
allowance (B28). The screw length does not establish loaded carriage travel.
The November documents do not establish assembled mass, usable travel,
thruster lever arms, inertia or a continuous carriage position measurement.
Those numerical estimates remain provisional.
It is a documented starting point for preparing the simulator. It is not a
calibrated model, and outputs must not be presented as predictions of the built
vehicle until the open parameters below are measured.

## Values transferred from the design

| Quantity | Profile value | Evidence and limit |
| --- | ---: | --- |
| Overall envelope | 513 × 337 × 171 mm | Approximate CAD drawing dimensions; used for the domain box only |
| Estimated total mass | 5.3 kg | CAD title block, not a weighing |
| Moving lead allowance | 0.48 kg | BOM allowance; complete carriage mass is unknown |
| Moving-mass travel | ±70 mm | CAD stroke, concept-stage drawing |
| Thruster lateral offset | ±130 mm | Drawing/proposal geometry |
| Lead screw | 8 mm lead | BOM description; stepper speed and torque remain unknown |
| Thruster | ApisQueen U2 Mini with 45 A ESC | Hardware BOM; [manufacturer listing](https://www.underwaterthruster.com/products/apisqueen-u2-mini-1-3kg-underwater-thruster-16v-130w) gives 12–16 V and 1–2 ms, 50 Hz signal; local manual is in the hardware repo |
| U2 thrust | 1.1 kgf forward, 1.0 kgf reverse at 14 V | Manual full-throttle table only, converted to 10.79 N and 9.81 N |

The simulated normalized motor input is not a PWM pulse width. The manual's
neutral and endpoints do not define the complete force curve, so the profile
uses a straight-line interpolation between neutral and the two 14 V endpoints.
It also uses instantaneous thrust because no motor/ESC response trace is
available. These choices make the current CPU model executable, but they are
explicit approximations. Replace them with separate forward/reverse force and
response measurements before using the profile for controller comparisons.

## Values that are only placeholders

The profile estimates displaced volume from the CAD mass and its intended
slightly positive trim. It estimates inertia from a uniform solid box spanning
the overall CAD envelope, and places the center of buoyancy above the body
origin based on the foam-above/lead-below arrangement. Neither is a CAD mass
property or a measured hydrostatic result. The moving block dimensions are an
approximation used to compute its inertia.

Added mass and damping are inherited from the published BlueROV2 Heavy profile
because this ROV has no identified hydrodynamic coefficients yet. The hull
shape, size, mass, and thruster arrangement differ, so those values are an
initial proxy only. Identify or bound them from this vehicle's tests before
making performance claims. The rail is represented by the existing
force-limited position servo; it does not model an A4988 stepper, screw
friction, discrete step pulses, missed steps, or the driver's torque-speed
curve. Its speed and gains are provisional simulation settings.

The BOM lists a 4S LiPo. A fully charged 4S pack reaches 16.8 V, above the
U2 Mini's listed 16 V maximum. The electrical design must limit thruster input
voltage or select a compatible supply before powering the thrusters. The
14 V thrust point in this profile does not resolve that hardware issue.

The simulation's default observation proxy also needs to be treated carefully.
Its 25 Hz position channel represents external position tracking, not the
onboard Raspberry Pi camera. Attitude represents a fused IMU estimate. The
continuous rail-position channel is only physically available if the AS5600
shown in the CAD is actually installed and integrated; the BOM/electronics
drawings also show end switches, which alone do not measure position between
the ends. If there is no encoder, the controller would only have commanded
step counts plus homing, and the effect of missed steps must be measured.

## Work needed before controller comparisons

1. Confirm the exact thruster/ESC variant, supply voltage under load, neutral
   pulse, deadband, and command limits. Measure force versus command separately
   in forward and reverse, including step response and command delay.
2. Weigh the complete ROV and moving assembly; record actual stroke, screw lead,
   step angle/microstep settings, and carriage travel under load at several
   commanded step rates. Log requested steps and measured position so missed
   steps are visible.
3. Measure displaced volume and trim in water, then estimate the centers of
   gravity and buoyancy with the carriage at center and at both ends.
4. Export CAD mass properties for the assembled vehicle and moving carriage.
   Compare them with a balance test instead of relying on the bounding-box
   inertia estimate.
5. Measure the pool dimensions and test repeatable tether routing. The current
   hydrodynamics omit tether forces, walls, surface crossings, and nonuniform
   flow.
6. Confirm which position and rail sensors will actually be available to the
   controller, and record their rates, timestamps, delay, noise, dropout and
   calibration. Keep external tracking as a separate ground-truth channel if
   it is used only to score pool tests.
7. Replace or bracket the inherited hydrodynamic coefficients using logged
   low-speed motion and decay tests. Keep whole runs aside for prediction
   checks.

The profile uses the CPU backend. Warp currently supports only the published
T200 response and should reject this U2 profile rather than silently simulating
the wrong thruster. The cascade is an initial software baseline; no training task or hardware controller is defined here.
