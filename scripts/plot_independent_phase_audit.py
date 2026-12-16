"""Plot the saved paired phase comparisons for inspection."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("outputs/rail-independent-tuning-v1/audit-phase-v1")
with (ROOT / "paired_phases.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), sharey="row", layout="constrained")
groups = ("shared_h10", "selected_h10", "shared_h12")
windows = ("descent", "maneuver", "post24")
colors = ("#0072B2", "#D55E00", "#009E73")
for i, plant in enumerate(("thibault_rov_provisional", "charlie_sensitivity_servo_only")):
    for j, group in enumerate(groups):
        ax = axes[i, j]
        for k, window in enumerate(windows):
            vals = [
                10 * float(r["delta_peak_cm"])
                for r in rows
                if r["plant"] == plant and r["comparison"] == group and r["window"] == window
            ]
            ax.scatter(
                k + np.linspace(-0.12, 0.12, len(vals)), vals, s=23, color=colors[k], alpha=0.75
            )
            ax.plot([k - 0.18, k + 0.18], [np.mean(vals)] * 2, color="black", lw=1.5)
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.grid(axis="y", alpha=0.2)
        ax.set_xticks(range(3), ["Descenso\n24–40", "Maniobra\n24–56", "Desde 24\n24–64"])
        if i == 0:
            ax.set_title(
                ("Pesos compartidos, 2 s", "Pesos seleccionados, 2 s", "Pesos compartidos, 2,4 s")[
                    j
                ]
            )
        if j == 0:
            ax.set_ylabel(("Planta nominal", "Servo degradado")[i] + "\nCalibrated − zero (mm)")
fig.suptitle(
    "Diferencia de pico vertical por ventana y semilla\nPositivo favorece zero; raya negra = media",
    fontsize=13,
)
fig.savefig(ROOT / "paired_phase_windows.png", dpi=180)
fig.savefig(ROOT / "paired_phase_windows.pdf")
print(ROOT / "paired_phase_windows.png")
