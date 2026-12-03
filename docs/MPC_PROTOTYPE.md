# Experimental MPC prototype

The prototype exposes separate reduced predictor and SciPy shooting solver
objects through the existing controller factory interface. The predictor
approximates surge, yaw, pitch and carriage slew. It omits heave velocity,
buoyancy-driven translation, cross-coupling and actuator delays. It is a
development model and must not be used to claim physical prediction accuracy.

A single initial decision with the provisional Charlie profile, 10 prediction
steps and 25 L-BFGS-B iterations took approximately 0.40 s in WSL with one
OpenBLAS thread and reported solver_success=false. The controller period is
0.02 s. This is a debugging measurement, not a validated timing benchmark.
The implementation has no timeout, robust solver failure handling or
hardware execution support. Closed-loop tracking and solver convergence are
not established. Compare prediction against held-out plant trajectories,
replace or accelerate the solver and measure complete timing distributions
before using this controller in a research comparison.
