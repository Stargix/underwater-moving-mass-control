from __future__ import annotations

import time
from collections import deque

import numpy as np
import viser

from .scenarios import scenario_command
from .showcase import PERIOD, phase_at
from .visuals import assembly_parts


def reframe_camera(camera, pos):
    # Viser position assignments ALSO translate look_at. Set the target last.
    camera.position = tuple(pos + [0.80, -1.0, 0.65])
    camera.look_at = tuple(pos)


def view_origin(position, previous_origin, following):
    """Floating render origin only. Never writes the simulation's physical pose.

    Following keeps the ROV's rendered translation exactly zero, so browser
    camera reports and camera/pose message timing cannot create a sawtooth.
    When following is disabled, freeze the origin to allow world-relative motion.
    """
    return np.asarray(position if following else previous_origin).copy()


def thrust_arrow_geometry(thrusters, thrust_n):
    """Return a three-segment, body-frame arrow for each signed motor force."""
    points = np.zeros((3 * len(thrusters), 2, 3), dtype=float)
    for i, (thruster, force) in enumerate(zip(thrusters, thrust_n, strict=True)):
        start = np.asarray(thruster.position, dtype=float)
        magnitude = abs(float(force))
        if magnitude < 0.15:
            points[3 * i : 3 * i + 3] = start
            continue

        direction = np.asarray(thruster.direction, dtype=float)
        direction /= max(np.linalg.norm(direction), 1e-12)
        direction *= np.sign(force)
        length = min(0.012 * magnitude, 0.42)  # 1 N = 1.2 cm; max model force stays uncapped.
        end = start + direction * length
        reference = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(direction, reference)) > 0.9:
            reference = np.array([0.0, 1.0, 0.0])
        side = np.cross(direction, reference)
        side /= max(np.linalg.norm(side), 1e-12)
        head_length = min(0.035, length * 0.35)
        head_width = min(0.022, length * 0.22)
        base = end - direction * head_length
        points[3 * i] = (start, end)
        points[3 * i + 1] = (end, base + side * head_width)
        points[3 * i + 2] = (end, base - side * head_width)
    return points


def run_viewer(sim, cfg, scenario, duration, realtime=True, port=8080):
    server = viser.ViserServer(host="127.0.0.1", port=port)
    server.scene.set_up_direction("+z")
    origin = np.asarray(cfg.initial_position)
    render_origin = [origin.copy()]
    world = server.scene.add_frame("/world", show_axes=False, position=tuple(-origin))
    server.scene.add_grid(
        "/world/floor",
        width=12,
        height=12,
        cell_size=1.0,
        plane="xy",
        position=tuple(origin + [0, 0, -cfg.pool_depth]),
    )
    root = server.scene.add_frame("/rov", show_axes=False)
    for part in assembly_parts(cfg):
        server.scene.add_mesh_simple(
            f"/rov/{part.name}",
            part.mesh.vertices,
            part.mesh.faces,
            color=part.color,
            opacity=cfg.visual_mesh_opacity if part.name == "cad_visual" else 1.0,
            side="double",
            cast_shadow=False,
            receive_shadow=False,
        )
    axes = server.scene.add_frame("/rov/axes", axes_length=0.3, axes_radius=0.004, visible=False)
    mass = (
        server.scene.add_box(
            "/rov/moving_mass", dimensions=cfg.moving_dimensions, color=(242, 166, 39)
        )
        if cfg.moving_mass
        else None
    )
    motor_colors = np.asarray(
        [
            (44, 190, 255),
            (255, 164, 45),
            (110, 224, 120),
            (228, 104, 255),
            (255, 104, 112),
            (101, 226, 220),
            (220, 215, 90),
            (168, 150, 255),
        ],
        dtype=np.uint8,
    )
    arrow_colors = np.repeat(
        np.repeat(motor_colors[np.arange(len(cfg.thrusters)) % len(motor_colors)], 3, axis=0)[
            :, None, :
        ],
        2,
        axis=1,
    )
    arrow_points = np.zeros((3 * len(cfg.thrusters), 2, 3))
    arrows = server.scene.add_line_segments(
        "/rov/thrust", points=arrow_points, colors=arrow_colors, thickness=0.008
    )
    thrust_labels = [
        server.scene.add_label(
            f"/rov/thrust_label_{i + 1}",
            f"M{i + 1} 0.0 N",
            position=tuple(np.asarray(t.position) + [0, 0, 0.075]),
            font_screen_scale=0.85,
        )
        for i, t in enumerate(cfg.thrusters)
    ]
    trace = deque(maxlen=700)
    trail = server.scene.add_line_segments(
        "/world/trail", points=np.zeros((1, 2, 3)), colors=(42, 172, 207), thickness=0.003
    )
    continuous = scenario == "showcase"
    title = (
        cfg.provenance.get("vehicle", "Two thrusters + moving mass")
        if cfg.moving_mass
        else "BlueROV2 published reference"
    )
    if cfg.actuation_model == "piecewise_static":
        viewer_model = "U2 Mini-sized visual proxies · provisional U2 thrust map"
        hydro_model = "inherited BlueROV2 hydrodynamics; uncalibrated for this hull"
    else:
        viewer_model = "T200 motors · visual geometry is not a calibrated custom hull"
        hydro_model = "published underwater dynamics"
    server.gui.add_markdown(
        f"**{title}**\n\n{'Continuous manoeuvre showcase' if continuous else scenario} · MuJoCo\n\nOpen frame with moving mass and {viewer_model}. Hydrodynamics: {hydro_model}."
    )
    playing = server.gui.add_checkbox("Play", False)
    follow = server.gui.add_checkbox("Follow robot", True)
    show_axes = server.gui.add_checkbox("Body axes", False)
    show_thrust = server.gui.add_checkbox("Thrust force arrows", True)
    server.gui.add_markdown(
        "Arrow length: **1.2 cm per N** · labels show each motor's signed force."
    )
    restart = server.gui.add_button("Restart from initial state")
    home = server.gui.add_button("Reframe camera")
    info = server.gui.add_markdown("")
    request = {"restart": False, "home": False}
    frame = 0

    @restart.on_click
    def _restart(event):
        request["restart"] = True

    @home.on_click
    def _home(event):
        request["home"] = True

    @show_axes.on_update
    def _axes(event):
        axes.visible = show_axes.value

    @show_thrust.on_update
    def _thrust(event):
        arrows.visible = show_thrust.value
        for label in thrust_labels:
            label.visible = show_thrust.value

    @server.on_client_connect
    def _connect(client):
        pos = sim.state()["position_world_m"]
        client.camera.fov = np.deg2rad(55)
        reframe_camera(client.camera, pos - render_origin[0])
        playing.value = True

    print(f"Viser UI: http://127.0.0.1:{server.get_port()}", flush=True)
    print(
        "Playback starts on connection. Showcase repeats without resetting physics. Ctrl+C stops.",
        flush=True,
    )
    try:
        while True:
            start = time.perf_counter()
            if request["restart"]:
                sim = type(sim)(cfg)
                trace.clear()
                request.update(restart=False, home=True)
                playing.value = True
            if (
                playing.value
                and server.get_clients()
                and (continuous or sim.time < duration - 1e-9)
            ):
                sim.step(scenario_command(scenario, sim.time, cfg, sim.state()))
            elif not continuous and sim.time >= duration - 1e-9:
                playing.value = False
            state = sim.state()
            pos, q = state["position_world_m"], state["quaternion_wxyz"]
            render_origin[0] = view_origin(pos, render_origin[0], follow.value)
            with server.atomic():
                world.position = tuple(-render_origin[0])
                root.position, root.wxyz = tuple(pos - render_origin[0]), tuple(q)
                # Camera changes only for an explicit Reframe/Restart click.
                # No server camera stream, no competition with mouse orbit/zoom.
                if request["home"]:
                    for client in server.get_clients().values():
                        reframe_camera(client.camera, pos - render_origin[0])
                    request["home"] = False
                if mass:
                    mass.position = (state["rail_position_m"], 0, 0)
                arrow_points = thrust_arrow_geometry(cfg.thrusters, state["thrust_n"])
                arrows.points = arrow_points
                if playing.value and frame % 10 == 0:
                    trace.append(pos.copy())
                    if len(trace) > 1:
                        trail.points = np.stack(
                            [np.asarray(trace)[:-1], np.asarray(trace)[1:]], axis=1
                        )
            if frame % 5 == 0:
                angles = np.rad2deg(state["roll_pitch_yaw_rad"])
                forces = " · ".join(
                    f"M{i + 1} {value:+.1f} N" for i, value in enumerate(state["thrust_n"])
                )
                for i, value in enumerate(state["thrust_n"]):
                    thrust_labels[i].text = f"M{i + 1} {value:+.1f} N"
                phase = phase_at(sim.time)[2][1] if continuous else scenario
                clock = (
                    f"cycle {int(sim.time // PERIOD) + 1} · {sim.time % PERIOD:.1f}/{PERIOD} s"
                    if continuous
                    else f"{sim.time:.2f}/{duration:.1f} s"
                )
                info.content = f"**{phase}**\n\n{clock}\n\nDepth: {-pos[2]:.2f} m · pitch: {angles[1]:.1f}° · yaw: {angles[2]:.1f}°\n\nMotor forces: {forces}\n\nWeight position: {100 * state['rail_position_m']:+.1f} cm · available travel: {100 * (cfg.rail_range[1] - cfg.rail_range[0]):.0f} cm\n\nScript + conventional feedback; no trained policy. All motion comes from the motors and slider."
            frame += 1
            time.sleep(
                max(
                    0.001,
                    (1 / cfg.control_hz if realtime else 0.001) - (time.perf_counter() - start),
                )
            )
    except KeyboardInterrupt:
        server.stop()


def run_trial_viewer(trial, *, realtime=True, port=8080):
    """Play back the recorded states and commands from a closed-loop trial."""
    if not trial.states:
        raise ValueError("Cannot display a trial without recorded states")
    cfg = trial.vehicle
    states = trial.states
    times = np.asarray([state["time_s"] for state in states], dtype=float)
    positions = np.stack([state["position_world_m"] for state in states])
    target_positions, _ = trial.reference.preview(times)
    server = viser.ViserServer(host="127.0.0.1", port=port)
    server.scene.set_up_direction("+z")
    origin = np.asarray(cfg.initial_position)
    render_origin = [origin.copy()]
    world = server.scene.add_frame("/world", show_axes=False, position=tuple(-origin))
    server.scene.add_grid(
        "/world/floor",
        width=12,
        height=12,
        cell_size=1.0,
        plane="xy",
        position=tuple(origin + [0, 0, -cfg.pool_depth]),
    )
    root = server.scene.add_frame("/rov", show_axes=False)
    for part in assembly_parts(cfg):
        server.scene.add_mesh_simple(
            f"/rov/{part.name}",
            part.mesh.vertices,
            part.mesh.faces,
            color=part.color,
            opacity=cfg.visual_mesh_opacity if part.name == "cad_visual" else 1.0,
            side="double",
            cast_shadow=False,
            receive_shadow=False,
        )
    axes = server.scene.add_frame("/rov/axes", axes_length=0.3, axes_radius=0.004, visible=False)
    mass = server.scene.add_box(
        "/rov/moving_mass", dimensions=cfg.moving_dimensions, color=(242, 166, 39)
    )
    colors = np.asarray([(44, 190, 255), (255, 164, 45)], dtype=np.uint8)
    colors = np.repeat(np.repeat(colors[:len(cfg.thrusters)], 3, axis=0)[:, None, :], 2, axis=1)
    arrows = server.scene.add_line_segments(
        "/rov/thrust",
        points=np.zeros((3 * len(cfg.thrusters), 2, 3)),
        colors=colors,
        thickness=0.008,
    )
    labels = [
        server.scene.add_label(
            f"/rov/thrust_label_{i + 1}",
            f"M{i + 1} 0.0 N",
            position=tuple(np.asarray(t.position) + [0, 0, 0.075]),
            font_screen_scale=0.85,
        )
        for i, t in enumerate(cfg.thrusters)
    ]
    target_segments = np.stack([target_positions[:-1], target_positions[1:]], axis=1)
    server.scene.add_line_segments(
        "/world/reference", points=target_segments, colors=(235, 173, 55), thickness=0.004
    )
    trail = server.scene.add_line_segments(
        "/world/trail", points=np.zeros((1, 2, 3)), colors=(42, 172, 207), thickness=0.004
    )
    server.gui.add_markdown(
        f"**Recorded {getattr(trial, 'controller', 'trial')}**\n\n"
        f"{cfg.provenance.get('vehicle', 'Two thrusters + moving mass')} · MuJoCo playback\n\n"
        "Amber: timed reference · Cyan: simulated path · Arrows: recorded motor forces"
    )
    playing = server.gui.add_checkbox("Play", False)
    follow = server.gui.add_checkbox("Follow robot", True)
    show_axes = server.gui.add_checkbox("Body axes", False)
    show_thrust = server.gui.add_checkbox("Thrust force arrows", True)
    restart = server.gui.add_button("Restart playback")
    home = server.gui.add_button("Reframe camera")
    slider = server.gui.add_slider(
        "Playback frame", min=0, max=len(states) - 1, step=1, initial_value=0
    )
    info = server.gui.add_markdown("")
    cursor = {"index": 0, "syncing": False, "home": False}

    @restart.on_click
    def _restart(event):
        cursor["index"] = 0
        trace.clear()
        playing.value = True
        cursor["home"] = True

    @home.on_click
    def _home(event):
        cursor["home"] = True

    @show_axes.on_update
    def _axes(event):
        axes.visible = show_axes.value

    @show_thrust.on_update
    def _thrust(event):
        arrows.visible = show_thrust.value
        for label in labels:
            label.visible = show_thrust.value

    @slider.on_update
    def _seek(event):
        if not cursor["syncing"]:
            cursor["index"] = int(slider.value)

    @server.on_client_connect
    def _connect(client):
        pos = positions[cursor["index"]]
        client.camera.fov = np.deg2rad(55)
        reframe_camera(client.camera, pos - render_origin[0])
        playing.value = True

    print(f"Viser UI: http://127.0.0.1:{server.get_port()}", flush=True)
    print("Playing the saved closed-loop trajectory. Ctrl+C stops the viewer.", flush=True)
    trace = []
    last_index = -1
    try:
        while True:
            start = time.perf_counter()
            if playing.value and server.get_clients() and cursor["index"] < len(states) - 1:
                cursor["index"] += 1
            elif cursor["index"] >= len(states) - 1:
                playing.value = False
            index = int(np.clip(cursor["index"], 0, len(states) - 1))
            state = states[index]
            pos = positions[index]
            render_origin[0] = view_origin(pos, render_origin[0], follow.value)
            with server.atomic():
                world.position = tuple(-render_origin[0])
                root.position = tuple(pos - render_origin[0])
                root.wxyz = tuple(state["quaternion_wxyz"])
                mass.position = (state["rail_position_m"], 0, 0)
                arrows.points = thrust_arrow_geometry(cfg.thrusters, state["thrust_n"])
                if index < last_index:
                    trace.clear()
                if index != last_index:
                    trace.append(pos.copy())
                    last_index = index
                if len(trace) > 1:
                    trail.points = np.stack([np.asarray(trace[:-1]), np.asarray(trace[1:])], axis=1)
                if cursor["home"]:
                    for client in server.get_clients().values():
                        reframe_camera(client.camera, pos - render_origin[0])
                    cursor["home"] = False
                cursor["syncing"] = True
                slider.value = index
                cursor["syncing"] = False
            if index % 5 == 0:
                target = target_positions[index]
                error = pos - target
                angles = np.rad2deg(state["roll_pitch_yaw_rad"])
                forces = " · ".join(
                    f"M{i + 1} {value:+.1f} N" for i, value in enumerate(state["thrust_n"])
                )
                for i, value in enumerate(state["thrust_n"]):
                    labels[i].text = f"M{i + 1} {value:+.1f} N"
                diagnostic_index = index - 1
                diagnostic = (
                    trial.controller_log[diagnostic_index]
                    if 0 <= diagnostic_index < len(trial.controller_log)
                    else {}
                )
                info.content = (
                    f"**{times[index]:.2f}/{times[-1]:.1f} s** · "
                    f"{'playing' if playing.value else 'paused'}\n\n"
                    f"Depth: {-pos[2]:.2f} m · pitch: {angles[1]:.1f}° · yaw: {angles[2]:.1f}°\n\n"
                    f"Depth error: {error[2] * 100:+.1f} cm · "
                    f"position error: {np.linalg.norm(error) * 100:.1f} cm\n\n"
                    f"Weight position: {state['rail_position_m'] * 100:+.1f} cm · "
                    f"motor forces: {forces}\n\n"
                    f"Pitch target: {np.rad2deg(diagnostic.get('pitch_command_rad', 0)):.1f}° · "
                    f"rail limit: {diagnostic.get('rail_saturated', False)}"
                )
            frame_period = 1 / cfg.control_hz if realtime else 0.01
            time.sleep(max(0.001, frame_period - (time.perf_counter() - start)))
    except KeyboardInterrupt:
        server.stop()
