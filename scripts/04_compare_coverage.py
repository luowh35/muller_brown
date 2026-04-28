"""Compare coverage and mixing diagnostics from available sample files."""

from __future__ import annotations

import os
import csv
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / ".mplconfig"))

import matplotlib.pyplot as plt

from muller_brown import BASINS, basin_labels, classify_points, count_basin_transitions
from muller_brown import lag_autocorrelation, reaction_coordinate


RC_BINS = np.linspace(-1.2, 1.2, 33)


def sample_chains(data: np.lib.npyio.NpzFile) -> np.ndarray:
    samples = np.asarray(data["samples"])
    if "chains" in data.files:
        chains = np.asarray(data["chains"])
        if chains.ndim == 3:
            return chains
    return samples[None, :, :]


def chain_mean(values: list[float]) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def summarize(path: Path) -> dict[str, float | str | np.ndarray]:
    data = np.load(path)
    samples = np.asarray(data["samples"])
    chains = sample_chains(data)
    rc = reaction_coordinate(samples)
    hist, _ = np.histogram(rc, bins=RC_BINS)
    labels = basin_labels(samples)
    visited = sorted(set(labels[labels >= 0].tolist()))

    transition_counts = [count_basin_transitions(chain) for chain in chains]
    rc_lag1 = [lag_autocorrelation(reaction_coordinate(chain), 1) for chain in chains]
    rc_lag10 = [lag_autocorrelation(reaction_coordinate(chain), 10) for chain in chains]
    rc_lag100 = [lag_autocorrelation(reaction_coordinate(chain), 100) for chain in chains]

    summary: dict[str, float | str | np.ndarray] = {
        "name": path.name,
        "n_samples": float(samples.shape[0]),
        "n_chains": float(chains.shape[0]),
        "rc_mean": float(np.mean(rc)),
        "rc_std": float(np.std(rc)),
        "rc_min": float(np.min(rc)),
        "rc_max": float(np.max(rc)),
        "rc_occupied_bins": float(np.count_nonzero(hist)),
        "basins_visited": float(len(visited)),
        "basin_transitions": float(np.sum(transition_counts)),
        "basin_transitions_per_1000": float(
            np.sum(transition_counts) / samples.shape[0] * 1000.0
        ),
        "rc_autocorr_lag1": chain_mean(rc_lag1),
        "rc_autocorr_lag10": chain_mean(rc_lag10),
        "rc_autocorr_lag100": chain_mean(rc_lag100),
        "rc_values": rc,
    }

    for key in sorted(data.files):
        if key in {"samples", "chains"}:
            continue
        value = data[key]
        value_array = np.asarray(value)
        if value_array.shape == ():
            if np.issubdtype(value_array.dtype, np.number):
                summary[key] = float(value)
            else:
                summary[key] = str(value_array.item())

    summary.update(classify_points(samples))
    return summary


def print_summary(summary: dict[str, float | str | np.ndarray]) -> None:
    print(f"\n{summary['name']}")
    ordered_keys = [
        "n_samples",
        "n_chains",
        "beta",
        "initial_state",
        "proposal_scale",
        "acceptance_rate",
        "local_acceptance",
        "global_acceptance",
        "frac_reactant",
        "frac_intermediate",
        "frac_product",
        "frac_transition_proxy",
        "frac_outside_named_basins",
        "basins_visited",
        "basin_transitions",
        "basin_transitions_per_1000",
        "rc_mean",
        "rc_std",
        "rc_min",
        "rc_max",
        "rc_occupied_bins",
        "rc_autocorr_lag1",
        "rc_autocorr_lag10",
        "rc_autocorr_lag100",
    ]
    for key in ordered_keys:
        value = summary.get(key)
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        elif isinstance(value, str):
            print(f"  {key}: {value}")


def plot_summaries(summaries: list[dict[str, float | str | np.ndarray]]) -> None:
    if not summaries:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)

    for summary in summaries:
        rc = np.asarray(summary["rc_values"])
        label = str(summary["name"]).replace("_samples.npz", "")
        axes[0].hist(rc, bins=RC_BINS, density=True, alpha=0.45, label=label)

    axes[0].set_xlabel("reaction coordinate: d(reactant) - d(product)")
    axes[0].set_ylabel("density")
    axes[0].legend(frameon=False)

    basin_names = [basin.name for basin in BASINS]
    x = np.arange(len(basin_names))
    width = 0.8 / max(len(summaries), 1)
    for idx, summary in enumerate(summaries):
        fractions = [float(summary[f"frac_{name}"]) for name in basin_names]
        offset = (idx - (len(summaries) - 1) / 2.0) * width
        label = str(summary["name"]).replace("_samples.npz", "")
        axes[1].bar(x + offset, fractions, width=width, label=label)

    axes[1].set_xticks(x, basin_names)
    axes[1].set_ylabel("sample fraction")
    axes[1].set_ylim(0.0, 0.5)
    axes[1].legend(frameon=False)

    out_png = OUTPUT_DIR / "04_coverage_diagnostics.png"
    fig.savefig(out_png, dpi=180)
    print(f"\nWrote {out_png}")


def write_summary_csv(summaries: list[dict[str, float | str | np.ndarray]]) -> None:
    keys = [
        "name",
        "n_samples",
        "n_chains",
        "beta",
        "initial_state",
        "acceptance_rate",
        "local_acceptance",
        "global_acceptance",
        "frac_reactant",
        "frac_intermediate",
        "frac_product",
        "frac_transition_proxy",
        "frac_outside_named_basins",
        "basin_transitions",
        "basin_transitions_per_1000",
        "rc_std",
        "rc_occupied_bins",
        "rc_autocorr_lag100",
    ]
    out_csv = OUTPUT_DIR / "04_coverage_summary.csv"
    with out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(
                {
                    key: summary.get(key, "")
                    for key in keys
                    if not isinstance(summary.get(key), np.ndarray)
                }
            )
    print(f"Wrote {out_csv}")


def main() -> None:
    sample_files = [
        OUTPUT_DIR / "02_local_mcmc_samples.npz",
        OUTPUT_DIR / "03_flowmc_known_basins_samples.npz",
        OUTPUT_DIR / "03_flowmc_reactant_start_samples.npz",
        OUTPUT_DIR / "03_flowmc_uniform_start_samples.npz",
    ]
    summaries = []
    for path in sample_files:
        if path.exists():
            summary = summarize(path)
            summaries.append(summary)
            print_summary(summary)
        else:
            print(f"Missing {path.name}; run its sampler first.")
    if not summaries:
        raise SystemExit("No sample files found.")
    plot_summaries(summaries)
    write_summary_csv(summaries)


if __name__ == "__main__":
    main()
