"""Plot the Muller-Brown potential landscape."""

from __future__ import annotations

import os
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np

from muller_brown import BASINS, clipped_energy, make_grid


def main() -> None:
    xx, yy, points = make_grid()
    zz = np.asarray(clipped_energy(points)).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
    levels = np.linspace(-150, 60, 36)
    contour = ax.contourf(xx, yy, zz, levels=levels, cmap="viridis")
    ax.contour(xx, yy, zz, levels=levels[::3], colors="black", linewidths=0.35)
    fig.colorbar(contour, ax=ax, label="clipped U(x)")

    for basin in BASINS:
        ax.scatter(*basin.center, s=55, marker="x", color="white", linewidths=2)
        ax.text(
            basin.center[0] + 0.04,
            basin.center[1] + 0.04,
            basin.name,
            color="white",
            fontsize=9,
            weight="bold",
        )

    ax.set_title("Muller-Brown Potential")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())

    out = OUTPUT_DIR / "01_muller_brown_potential.png"
    fig.savefig(out, dpi=180)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
