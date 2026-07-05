# Figure and Script Mapping

This file maps the released plotting scripts to the pre-generated figure PDFs
and the CSV source data included in `results/`.

| Figure file | Plotting script | Main source data |
| --- | --- | --- |
| `fig_energy_cases.pdf` | `scripts/plot_energy_cases.py` | computed in script |
| `fig_well_depth.pdf` | `scripts/plot_well_depth.py` | `results/energy_landscape/well_depth_data.csv` |
| `fig_sr_mmode.pdf` | `scripts/plot_mmode_noise_response.py` | `results/sr_mmode/sr_mmode_summary.csv` |
| `fig_specgap.pdf` | `scripts/plot_spectral_gap.py` | `results/spectral/spectral_gap_vs_prewire.csv` |
| `fig_alphac_delta.pdf` | `scripts/plot_capacity_vs_gap.py` | `results/capacity_collapse/alpha_c_collapse.csv`, `results/spectral/spectral_gap_multi_density.csv` |
| `fig_dos.pdf` | `scripts/plot_eigenvalue_dos.py` | computed in script |
| `fig_topology_compare.pdf` | `scripts/plot_topology_comparison.py` | `results/topology_compare/topology_compare_results.csv` |
| `fig_phase.pdf` | `scripts/plot_density_noise_map.py` | `results/density_noise/density_noise_map.csv` |
| `fig_phase_uncertainty.pdf` | `scripts/plot_density_noise_uncertainty.py` | `results/density_noise/density_noise_threshold_uncertainty.csv` |
| `fig_dynamic_finite_size.pdf` | `scripts/run_finite_size_capacity.py` | `results/finite_size_capacity/` |
| `fig_ctarget_sensitivity.pdf` | `scripts/run_target_strength_sensitivity.py` | `results/ctarget_sensitivity/` |
| `fig_pc_success_rate_curve.pdf` | `scripts/plot_capacity_criterion.py` | `results/capacity_nf/capacity_nf_results.csv` |

Most plotting scripts write intermediate outputs under `results/` and copy the
paper-ready PDF to `paper/figures/`. The `figures/` directory contains stable
pre-generated PDFs for quick visual comparison.

The released code and manuscript-facing documentation use M-mode for the
stimulus-assisted dynamics and A-mode for autonomous dynamics.
