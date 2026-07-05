# Topology, Noise, and Memory Capacity in Stimulus-Assisted Hopfield Networks

This repository contains the simulation and plotting code used for the manuscript
on topology-dependent retrieval in sparse Hopfield networks.

The code studies two retrieval protocols:

- **M-mode**: stimulus-assisted retrieval with a persistent cue.
- **A-mode**: autonomous retrieval without a persistent cue.

## Code Provenance

Parts of the core Hopfield simulation code are adapted from Simone Betteti,
**IDP Hopfield model - Input-Driven dynamics for robust memory retrieval**,
Zenodo, doi:[10.5281/zenodo.14873595](https://doi.org/10.5281/zenodo.14873595),
licensed under CC-BY-4.0. See `NOTICE` for attribution details.

## License

Unless otherwise stated, this repository is released under the Creative Commons
Attribution 4.0 International License (CC BY 4.0). See `LICENSE` for the license
summary and links to the full legal text.

## Repository Layout

```text
.
|-- src/                 # Core model and integrator modules
|-- scripts/             # Simulation, analysis, and plotting scripts
|-- results/             # CSV source data used by plotting scripts
|-- figures/             # Pre-generated manuscript-style figures
|-- paper/figures/       # Output target used by several plotting scripts
`-- docs/                # Figure/code mapping and reproducibility notes
```

The `results/` directory in this release contains selected CSV source data, not
the full set of intermediate images and cache files from manuscript development.

## Installation

Create a Python environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Python 3.10 or later is recommended.

## Running Scripts

Run scripts from the repository root and add `src/` to `PYTHONPATH`.

Linux/macOS:

```bash
PYTHONPATH=src python scripts/plot_capacity_vs_gap.py
```

Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
python scripts\plot_capacity_vs_gap.py
```

Many scripts write generated files to `results/` and, for manuscript figures,
also copy PDFs to `paper/figures/`.

## Quick Reproduction Examples

Generate selected figures from the included CSV source data:

```bash
PYTHONPATH=src python scripts/plot_spectral_gap.py
PYTHONPATH=src python scripts/plot_capacity_vs_gap.py
PYTHONPATH=src python scripts/plot_topology_comparison.py
PYTHONPATH=src python scripts/plot_density_noise_map.py
PYTHONPATH=src python scripts/plot_capacity_criterion.py
```

Run a full simulation sweep:

```bash
PYTHONPATH=src python scripts/run_mmode_capacity.py
```

Full simulation sweeps can be computationally expensive because they repeat
stochastic trials across load, topology, and noise settings.

## Main Entry Points

Core modules:

- `src/hopfield_network.py`: memory-pattern generation and Hopfield network container.
- `src/euler_maruyama.py`: Euler-Maruyama integrator and sparse topology construction.
- `src/overlap_plotting.py`: overlap plotting utilities.

Simulation scripts:

- `scripts/run_mmode_capacity.py`: M-mode no-flip capacity sweeps.
- `scripts/run_amode_capacity.py`: A-mode no-flip and localized-corruption capacity sweeps.
- `scripts/run_amode_noise_response.py`: A-mode noise-response scan under localized corruption.
- `scripts/run_topology_comparison.py`: controlled topology comparison.
- `scripts/run_localized_corruption.py`: localized-corruption robustness checks.

Analysis and figure scripts:

- `scripts/run_spectral_analysis.py`: spectral gap and eigenvalue-bulk metrics.
- `scripts/run_capacity_density_sweep.py`: multi-density capacity data.
- `scripts/run_spectral_density_sweep.py`: multi-density spectral data.
- `scripts/run_density_noise_map.py`: density-noise retrieval-map refinement.
- `scripts/plot_*.py`: plotting scripts for manuscript and supplemental figures.

## Capacity Criterion

For capacity experiments, each load \(P\) is evaluated over multiple stochastic
trials. A trial is counted as successful when its final-window target overlap
exceeds 0.9. The retrieval success rate \(S(P)\) is the fraction of successful
trials, and \(P_c\) is estimated from the crossing of \(S(P)=0.5\), usually by
linear interpolation between adjacent sampled loads. The critical load is
\(\alpha_c=P_c/N\).

This is an operational finite-size criterion for comparing topologies, not a
thermodynamic-limit capacity estimate.

## Notes for Reuse

- Use fixed random seeds when comparing against manuscript numbers.
- Do not interpret continuous overlap values as retrieval success rates.
- Some scripts were developed during manuscript iteration and may contain legacy
  variable names. The README and manuscript terminology should be treated as the
  public-facing terminology.
