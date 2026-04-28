# Muller-Brown Flow Toy Model

This directory contains a small toy model for learning generative-assisted
sampling on a 2D reactive potential. The target distribution is the
Boltzmann-like density

```text
p(x) proportional to exp(-beta * U(x))
```

where `U(x)` is the Muller-Brown potential.

## Dependencies

Basic plotting and NumPy MCMC:

```text
python
numpy
matplotlib
```

flowMC sampler:

```text
jax
equinox
optax
flowMC
```

Install the Python dependencies with:

```bash
python3 -m pip install -r requirements.txt
```

By default, `scripts/03_flowmc_sampler.py` imports the installed `flowMC`
package. To use a local flowMC checkout instead, set `FLOWMC_SRC` to its `src`
directory:

```bash
export FLOWMC_SRC=/path/to/flowMC/src
```

Then run the flowMC script inside the JAX/flowMC environment, for example:

```bash
conda run -n flowmc-toy python scripts/03_flowmc_sampler.py --all
```

## Files

`scripts/muller_brown.py`

Defines the Muller-Brown potential and shared analysis utilities:

- `muller_brown_energy(x)`: potential energy `U(x, y)`.
- `log_prob(x, data)`: Boltzmann log density `-beta * U(x)`.
- `make_grid()`: grid for plotting the 2D surface.
- `classify_points(samples)`: basin and transition-region fractions.
- `reaction_coordinate(samples)`: simple reactant-product coordinate.
- `count_basin_transitions(samples)`: basin-to-basin transition count.
- `lag_autocorrelation(values, lag)`: scalar autocorrelation diagnostic.

`scripts/01_plot_potential.py`

Plots the Muller-Brown potential surface and known basin centers.

`scripts/02_local_mcmc_baseline.py`

Runs a NumPy random-walk Metropolis baseline from the reactant basin.

`scripts/03_flowmc_sampler.py`

Runs one flowMC RQSpline normalizing-flow + MALA sampler with selectable
initialization modes:

```text
known_basins  chains start near all known basins
reactant      chains start near the reactant basin only
uniform       chains start uniformly in the plotting domain
```

It saves samples, chain trajectories, sample plots, and the flow's learned
pseudo-free-energy map `-log q(x) / beta`.

`scripts/04_compare_coverage.py`

Compares saved sampler outputs using basin coverage, reaction-coordinate
coverage, transition counts, and autocorrelation. It also writes a summary CSV
and a comparison figure.

`outputs/`

Generated `.png`, `.npz`, and `.csv` files.

## Figures

![Muller-Brown potential](outputs/01_muller_brown_potential.png)

![flowMC uniform start samples](outputs/03_flowmc_uniform_start.png)

## Run

From this directory:

```bash
python3 scripts/01_plot_potential.py
python3 scripts/02_local_mcmc_baseline.py
conda run -n flowmc-toy python scripts/03_flowmc_sampler.py --all
python3 scripts/04_compare_coverage.py
```

To run only one flowMC initialization mode:

```bash
conda run -n flowmc-toy python scripts/03_flowmc_sampler.py --init known_basins
conda run -n flowmc-toy python scripts/03_flowmc_sampler.py --init reactant
conda run -n flowmc-toy python scripts/03_flowmc_sampler.py --init uniform
```
