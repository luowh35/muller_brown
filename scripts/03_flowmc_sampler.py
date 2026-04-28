"""flowMC sampler for the Muller-Brown target.

One flowMC pipeline is used with three initialization modes:

- known_basins: chains start near all known basins.
- reactant: all chains start near the reactant basin.
- uniform: chains start uniformly in the plotting domain.

This keeps the sampler logic in one place while allowing controlled tests of
how much prior information is provided through initialization.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / ".mplconfig"))

# Optional: use a local flowMC checkout instead of an installed package.
flowmc_src = os.environ.get("FLOWMC_SRC")
if flowmc_src:
    sys.path.insert(0, flowmc_src)

try:
    import jax
    import jax.numpy as jnp
    from flowMC.Sampler import Sampler
    from flowMC.resource_strategy_bundle.RQSpline_MALA import RQSpline_MALA_Bundle
except ModuleNotFoundError as exc:
    print("Missing dependency for flowMC/JAX run:")
    print(f"  {exc}")
    print()
    print("The NumPy baseline still works. To run this script, install the")
    print("flowMC dependencies in an environment with JAX, or set FLOWMC_SRC")
    print("to a local flowMC checkout, then rerun:")
    print("  python3 scripts/03_flowmc_sampler.py")
    raise SystemExit(0)

import matplotlib.pyplot as plt
import numpy as np

from muller_brown import BASINS, DOMAIN_X, DOMAIN_Y, classify_points, clipped_energy
from muller_brown import log_prob, make_grid


INIT_MODES = ("known_basins", "reactant", "uniform")
DEFAULT_SEEDS = {
    "known_basins": 42,
    "reactant": 123,
    "uniform": 456,
}
OUTPUT_PREFIX = {
    "known_basins": "03_flowmc_known_basins",
    "reactant": "03_flowmc_reactant_start",
    "uniform": "03_flowmc_uniform_start",
}
TITLE = {
    "known_basins": "flowMC from known basins",
    "reactant": "flowMC from reactant only",
    "uniform": "flowMC from uniform random starts",
}


def target_log_prob(x, data: dict):
    return log_prob(x, data)


def finite_mean(values: np.ndarray) -> float:
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def initial_positions(init_mode: str, rng_key, n_chains: int, n_dims: int):
    rng_key, init_key = jax.random.split(rng_key)

    if init_mode == "known_basins":
        basin_points = jnp.asarray([basin.center for basin in BASINS], dtype=jnp.float32)
        tiled = jnp.tile(basin_points, (n_chains // len(BASINS) + 1, 1))[:n_chains]
        initial_position = tiled + 0.04 * jax.random.normal(init_key, tiled.shape)
    elif init_mode == "reactant":
        reactant_center = jnp.asarray(BASINS[0].center, dtype=jnp.float32)
        initial_position = reactant_center + 0.04 * jax.random.normal(
            init_key, (n_chains, n_dims)
        )
    elif init_mode == "uniform":
        low = jnp.asarray([DOMAIN_X[0], DOMAIN_Y[0]], dtype=jnp.float32)
        high = jnp.asarray([DOMAIN_X[1], DOMAIN_Y[1]], dtype=jnp.float32)
        unit = jax.random.uniform(init_key, (n_chains, n_dims), dtype=jnp.float32)
        initial_position = low + unit * (high - low)
    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")

    return rng_key, initial_position


def make_bundle(rng_key, n_chains: int, n_dims: int):
    return RQSpline_MALA_Bundle(
        rng_key,
        n_chains,
        n_dims,
        target_log_prob,
        n_local_steps=60,
        n_global_steps=60,
        n_training_loops=6,
        n_production_loops=6,
        n_epochs=25,
        mala_step_size=0.020,
        rq_spline_hidden_units=[64, 64],
        rq_spline_n_bins=8,
        rq_spline_n_layers=4,
        learning_rate=1e-3,
        batch_size=4096,
        n_max_examples=10_000,
        verbose=True,
    )


def plot_samples(
    samples: np.ndarray,
    initial_position: np.ndarray,
    init_mode: str,
    local_acceptance: float,
    global_acceptance: float,
) -> Path:
    xx, yy, points = make_grid()
    zz = np.asarray(clipped_energy(points)).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
    levels = np.linspace(-150, 60, 36)
    ax.contourf(xx, yy, zz, levels=levels, cmap="viridis")
    ax.contour(xx, yy, zz, levels=levels[::3], colors="black", linewidths=0.35)
    ax.scatter(samples[:, 0], samples[:, 1], s=4, color="red", alpha=0.25)
    ax.scatter(
        initial_position[:, 0],
        initial_position[:, 1],
        marker="x",
        s=34,
        color="white",
        linewidths=1.2,
    )
    ax.set_title(
        f"{TITLE[init_mode]} local={local_acceptance:.3f}, "
        f"global={global_acceptance:.3f}"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    out_png = OUTPUT_DIR / f"{OUTPUT_PREFIX[init_mode]}.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def model_log_prob_grid(model, points: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    log_values = []
    points = np.asarray(points, dtype=np.float32)
    for start in range(0, points.shape[0], batch_size):
        batch = jnp.asarray(points[start : start + batch_size])
        log_batch = jax.vmap(model.log_prob)(batch)
        log_values.append(np.asarray(log_batch))
    return np.concatenate(log_values, axis=0)


def plot_learned_free_energy(model, init_mode: str, beta: float) -> Path:
    xx, yy, points = make_grid()
    true_energy = np.asarray(clipped_energy(points)).reshape(xx.shape)
    model_log_prob = model_log_prob_grid(model, points).reshape(xx.shape)

    # The flow learns a density q(x), not the physical energy U(x). If q is close
    # to exp(-beta U), then -log q / beta approximates U up to an additive shift.
    learned_free_energy = -model_log_prob / beta
    learned_free_energy -= np.nanmin(learned_free_energy)
    learned_free_energy = np.clip(learned_free_energy, 0.0, 220.0)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)
    true_levels = np.linspace(-150, 60, 36)
    learned_levels = np.linspace(0, 220, 36)

    true_map = axes[0].contourf(xx, yy, true_energy, levels=true_levels, cmap="viridis")
    axes[0].contour(xx, yy, true_energy, levels=true_levels[::3], colors="black", linewidths=0.35)
    axes[0].set_title("true clipped U(x, y)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")

    learned_map = axes[1].contourf(
        xx, yy, learned_free_energy, levels=learned_levels, cmap="magma_r"
    )
    axes[1].contour(
        xx,
        yy,
        learned_free_energy,
        levels=learned_levels[::3],
        colors="black",
        linewidths=0.35,
    )
    axes[1].set_title("NF pseudo free energy: -log q / beta")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")

    fig.colorbar(true_map, ax=axes[0], shrink=0.86)
    fig.colorbar(learned_map, ax=axes[1], shrink=0.86)

    out_png = OUTPUT_DIR / f"{OUTPUT_PREFIX[init_mode]}_learned_free_energy.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def run_flowmc(init_mode: str, seed: int) -> None:
    beta = 0.05
    n_dims = 2
    n_chains = 24

    rng_key = jax.random.PRNGKey(seed)
    rng_key, initial_position = initial_positions(init_mode, rng_key, n_chains, n_dims)

    rng_key, bundle_key = jax.random.split(rng_key)
    bundle = make_bundle(bundle_key, n_chains, n_dims)
    sampler = Sampler(
        n_dims,
        n_chains,
        rng_key,
        resource_strategy_bundles=bundle,
    )
    sampler.sample(initial_position, {"beta": beta})

    production = np.asarray(sampler.resources["positions_production"].data)
    samples = production.reshape(-1, n_dims)
    local_acc = np.asarray(sampler.resources["local_accs_production"].data)
    global_acc = np.asarray(sampler.resources["global_accs_production"].data)
    local_acceptance = finite_mean(local_acc)
    global_acceptance = finite_mean(global_acc)
    model = sampler.resources["model"]

    out_npz = OUTPUT_DIR / f"{OUTPUT_PREFIX[init_mode]}_samples.npz"
    np.savez(
        out_npz,
        samples=samples,
        chains=production,
        initial_position=np.asarray(initial_position),
        beta=beta,
        seed=seed,
        local_acceptance=local_acceptance,
        global_acceptance=global_acceptance,
        initial_state=init_mode,
    )
    out_png = plot_samples(
        samples,
        np.asarray(initial_position),
        init_mode,
        local_acceptance,
        global_acceptance,
    )
    out_learned_png = plot_learned_free_energy(model, init_mode, beta)

    print(f"\nInitialization mode: {init_mode}")
    print(f"Wrote {out_png}")
    print(f"Wrote {out_learned_png}")
    print(f"Wrote {out_npz}")
    print("Coverage metrics:")
    for key, value in classify_points(samples).items():
        print(f"  {key}: {value:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--init",
        choices=INIT_MODES,
        default="known_basins",
        help="Initialization mode for the 24 chains.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed. Defaults are mode-specific for reproducibility.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all initialization modes sequentially.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    init_modes = INIT_MODES if args.all else (args.init,)
    for index, init_mode in enumerate(init_modes):
        if args.seed is None:
            seed = DEFAULT_SEEDS[init_mode]
        else:
            seed = args.seed + index
        run_flowmc(init_mode, seed)


if __name__ == "__main__":
    main()
