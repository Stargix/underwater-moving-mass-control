# Local setup

Canonical checkout: `/home/barrendeiro/projects/rov-mjlab` in Ubuntu-24.04 (WSL2). Windows Explorer path: `\\wsl.localhost\Ubuntu-24.04\home\barrendeiro\projects\rov-mjlab`.

Start a WSL shell from PowerShell with:

```powershell
wsl.exe -d Ubuntu-24.04
```

Then run:

```bash
cd /home/barrendeiro/projects/rov-mjlab
.tools/bin/uv sync --extra dev --extra rl
.tools/bin/uv run rov-sim doctor --gpu
.tools/bin/uv run pytest tests -q
.tools/bin/uv run rov-sim validate --backend cpu
.tools/bin/uv run rov-sim validate --backend gpu
```

The project-local `.tools/bin/uv` does not modify shell profiles. All Python dependencies are isolated in `.venv`; WSL's `/usr/bin/python3` is unchanged. CUDA libraries come from Python packages; do not install a Linux display or NVIDIA driver stack for this project.

Run a local live demo:

```bash
.tools/bin/uv run rov-sim demo --scenario forward-turn --viewer --duration 8
```

Open `http://127.0.0.1:8080` in the Windows browser. Ctrl+C in the WSL terminal ends the viewer. Headless logging:

```bash
.tools/bin/uv run rov-sim demo --config configs/generic_rov.yaml --scenario pitch-dive --duration 8
```

Runs write a resolved config, CSV, JSON summary and plot under `outputs/` before opening the viewer. Playback begins when a browser connects; use Play/Restart to control it. Ctrl+C stops the server. The default vehicle is the published BlueROV2 reference. `generic_rov.yaml` is the older two-motor design variant; use `thibault_rov_provisional.yaml` for the current Safe Plan assumptions. The latter is CPU-only and uncalibrated; see `THIBAULT_ROV_PROFILE.md`.
