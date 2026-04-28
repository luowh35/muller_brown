"""Random-walk Metropolis baseline on the Muller-Brown target."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / ".mplconfig"))

import matplotlib.pyplot as plt

from muller_brown import BASINS, classify_points, clipped_energy, in_domain, log_prob
from muller_brown import make_grid


def run_random_walk(
    initial: np.ndarray,
    n_steps: int,
    proposal_scale: float,
    beta: float,
    seed: int,
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    samples = np.zeros((n_steps, 2), dtype=float)
    current = np.asarray(initial, dtype=float)
    current_lp = float(log_prob(current, {"beta": beta}))
    accepted = 0

    for step in range(n_steps):
        proposal = current + proposal_scale * rng.normal(size=2)
        if in_domain(proposal):
            proposal_lp = float(log_prob(proposal, {"beta": beta}))
            if np.log(rng.uniform()) < proposal_lp - current_lp:
                current = proposal
                current_lp = proposal_lp
                accepted += 1
        samples[step] = current

    return samples, accepted / n_steps


def main() -> None:
    beta = 0.05
    n_steps = 30_000
    proposal_scale = 0.055

    # Start all chains from the reactant basin to show local-sampling behavior.
    initial = np.asarray(BASINS[0].center)
    samples, acc_rate = run_random_walk(
        initial=initial,
        n_steps=n_steps,
        proposal_scale=proposal_scale,
        beta=beta,
        seed=7,
    )

    metrics = classify_points(samples)
    out_npz = OUTPUT_DIR / "02_local_mcmc_samples.npz"
    np.savez(
        out_npz,
        samples=samples,
        chains=samples[None, :, :],
        beta=beta,
        proposal_scale=proposal_scale,
        acceptance_rate=acc_rate,
    )

    xx, yy, points = make_grid()
    zz = np.asarray(clipped_energy(points)).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
    levels = np.linspace(-150, 60, 36)
    ax.contourf(xx, yy, zz, levels=levels, cmap="viridis")
    ax.contour(xx, yy, zz, levels=levels[::3], colors="black", linewidths=0.35)
    ax.plot(samples[:, 0], samples[:, 1], color="white", alpha=0.20, linewidth=0.35)
    ax.scatter(samples[::50, 0], samples[::50, 1], s=4, color="red", alpha=0.35)
    ax.scatter(*initial, marker="x", s=70, color="white", linewidths=2)
    ax.set_title(f"Local Metropolis Baseline, acceptance={acc_rate:.3f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    out_png = OUTPUT_DIR / "02_local_mcmc_baseline.png"
    fig.savefig(out_png, dpi=180)

    print(f"Wrote {out_png}")
    print(f"Wrote {out_npz}")
    print("Coverage metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
