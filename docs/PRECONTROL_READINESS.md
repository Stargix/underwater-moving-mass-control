# Before implementing a controller

This checklist prepares the model and experiment contract. It does not train a
policy, tune a baseline, or claim that the custom ROV has been calibrated.

## What the current profile says

Run `rov-sim preflight --config configs/thibault_rov_provisional.yaml`. The
report is derived from the selected YAML and the actuator geometry. For the
current two-thruster layout, direct thruster force has only surge and yaw
authority. The moving mass changes pitch, and vertical motion comes from
redirecting thrust while pitched; the vehicle has no direct sway or heave
actuator. The profile's 20 mm/s value limits the simulated position reference,
not the physical stepper. Its full-stroke time is therefore an assumption, not
a measured carriage time.

The initial vehicle depth and default reference now both start at 3 m. Change
them together when the pool depth and safe operating region are confirmed. The
rail-only `rail-characterization` demo exercises a center-to-end-to-end-to-center
reference over 24 seconds. It runs the present servo proxy and helps inspect
axis signs and simulator behavior; it cannot establish the real stepper's speed,
pitch response, or settling time.

## Decisions to settle with the hardware team

1. **Electrical limit before powering a thruster.** The BOM's 4S LiPo can reach
   16.8 V, while the listed U2 Mini maximum is 16 V. Confirm the exact motor and
   ESC revision, then document a regulated or otherwise compatible supply and
   its voltage under load. Do not use the 14 V manual thrust point to infer
   safe operation at 16.8 V.
2. **Carriage feedback.** The CAD drawing shows an AS5600, while the BOM and
   electronics diagram do not establish a complete position-sensing interface.
   Confirm whether it will be installed and how its reading maps to linear
   travel. If the system uses only end switches and step counts, specify homing,
   step rate/acceleration limits, and how missed steps will be detected.
3. **Tracking and signals.** Confirm the overhead/side-camera setup for pool
   position, the IMU/depth signals available on the vehicle, the logging
   computer, common timestamps, and the control-to-actuator update rate. Keep
   external position tracking as evaluation ground truth if it is not onboard
   feedback.
4. **Mechanical properties.** Weigh the complete vehicle and moving assembly;
   measure the loaded rail endpoints; verify buoyancy, trim, center of buoyancy,
   balance, and pitch at rail center and both ends. Replace the CAD-envelope
   inertia estimate with exported CAD mass properties and a balance check.
5. **Thruster behavior.** With the electrical limit resolved, measure each
   motor separately in forward and reverse. Record neutral/deadband, command
   limits, force versus command, response time, and command delay. The current
   linear static interpolation is only an executable placeholder.
6. **Water and tether conditions.** Measure pool dimensions and agree on a
   repeatable slack tether route. Record test depth, nearby boundaries, and
   tether condition. The model omits wall and tether forces.

## Minimum characterization sequence

Use the same sensor mounting, cable routing, battery condition, and timestamp
source across repeated runs. Log raw requests and measurements before fitting
any model. Save complete runs for validation rather than splitting adjacent
samples from one run across fitting and validation.

1. With thrusters disabled, home the carriage and command small positive and
   negative steps, then reversals and the full safe stroke. Record requested
   steps, limit switches, measured carriage position if available, pitch, and
   settling. Repeat at several step rates under the installed load.
2. In a safe fixture, characterize each thruster independently over forward,
   neutral, and reverse commands. Record thrust force, voltage, current, and
   time after each command. Stay within the confirmed motor and ESC ratings.
3. In the pool, verify neutral buoyancy/trim and estimate low-speed drag from
   repeatable motion and coast-down runs. Use short, isolated motor commands
   to verify signs for forward motion and yaw before combining them.
4. Verify camera/IMU/depth timestamps, rates, noise, dropped observations, and
   end-to-end delay against a common clock. Measure the difference between the
   external tracking record and signals actually available to the onboard
   controller.
5. Only after these checks, define a small set of feasible straight, turning,
   depth-change, and combined paths inside the measured pool and actuator
   limits. Confirm their start position agrees with the reference before
   comparing any future controllers.

## Control interface to hold fixed later

The experiment API accepts two normalized motor commands in `[-1, 1]` and a
carriage position reference in metres. This is a simulator interface, not the
PWM pulse sent to an ESC or the STEP/DIR signals sent to a stepper driver. The
future embedded interface must convert these requests into the measured
actuator commands and enforce the measured limits. An observation must contain
only signals actually available at that time, with timestamps/ages and
validity; simulation truth, actual thrust, current, and disturbance schedule
stay hidden from a controller. Trial logs distinguish the requested rail
position, delayed and stroke-clipped target, reference after the simulator's
slew limit, and simulated carriage position. A clipped target is not treated as
achieved carriage motion.

The pool-tracking reference must be adjusted to measured pool geometry and
vehicle limits before using it as a task. Its current smooth sinusoidal path is
a starting reference, not proof of feasibility. No controller comparison or
robustness claim should begin until actuator signs, start-state alignment,
sensor timing, and basic maneuver repeatability are established.
