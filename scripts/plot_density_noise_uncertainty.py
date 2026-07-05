"""
Bootstrap uncertainty bands for the density-noise retrieval threshold.

The refined density-noise retrieval map stores mean overlaps. The original
density-noise sweep used 25 samples per grid point; this script estimates
threshold uncertainty by
sampling bounded overlap values from a beta approximation with that
effective sample size and interpolating the m=0.5 crossing.

Outputs
-------
results/density_noise/density_noise_threshold_uncertainty.csv
results/density_noise/fig_density_noise_uncertainty.pdf
paper/figures/fig_phase_uncertainty.pdf
"""

import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CACHE_CSV = os.path.join("results", "density_noise", "density_noise_map.csv")
OUT_DIR = os.path.join("results", "density_noise")
PAPER_FIG_DIR = os.path.join("paper", "figures")
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

P_REWIRES = [0.0, 0.1, 1.0]
THRESHOLD = 0.5
N_EFF = 25
BOOTSTRAP_REPS = 10000

def critical_density(densities, overlaps):
    densities = np.asarray(densities, dtype=float)
    overlaps = np.asarray(overlaps, dtype=float)
    order = np.argsort(densities)
    densities = densities[order]
    overlaps = overlaps[order]
    for idx in range(len(overlaps) - 1):
        left = overlaps[idx] - THRESHOLD
        right = overlaps[idx + 1] - THRESHOLD
        if left == 0:
            return float(densities[idx])
        if left * right <= 0:
            dm = overlaps[idx + 1] - overlaps[idx]
            if abs(dm) < 1e-12:
                return float(densities[idx])
            frac = (THRESHOLD - overlaps[idx]) / dm
            return float(densities[idx] + frac * (densities[idx + 1] - densities[idx]))
    return np.nan

def build_uncertainty():
    df = pd.read_csv(CACHE_CSV)
    rng = np.random.default_rng(20260506)
    rows = []
    for p_rw in P_REWIRES:
        for sigma in sorted(df["sigma"].unique()):
            sub = df[(df["p_rewire"] == p_rw) & (df["sigma"] == sigma)].sort_values("density")
            densities = sub["density"].to_numpy(dtype=float)
            means = np.clip(sub["m1"].to_numpy(dtype=float), 1e-4, 1 - 1e-4)
            dc_hat = critical_density(densities, means)
            if np.isnan(dc_hat):
                rows.append({
                    "p_rewire": p_rw,
                    "sigma": sigma,
                    "dc": np.nan,
                    "dc_lo": np.nan,
                    "dc_hi": np.nan,
                    "n_eff": N_EFF,
                })
                continue
            a = means * N_EFF + 1.0
            b = (1.0 - means) * N_EFF + 1.0
            boot = np.empty(BOOTSTRAP_REPS, dtype=float)
            for rep in range(BOOTSTRAP_REPS):
                sampled = rng.beta(a, b)
                boot[rep] = critical_density(densities, sampled)
            boot = boot[~np.isnan(boot)]
            lo, hi = np.percentile(boot, [2.5, 97.5]) if len(boot) else (np.nan, np.nan)
            rows.append({
                "p_rewire": p_rw,
                "sigma": sigma,
                "dc": dc_hat,
                "dc_lo": lo,
                "dc_hi": hi,
                "n_eff": N_EFF,
            })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "density_noise_threshold_uncertainty.csv"), index=False)
    return out

def plot_uncertainty(df):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    colors = {0.0: "#0072B2", 0.1: "#E69F00", 1.0: "#009E73"}
    markers = {0.0: "o", 0.1: "s", 1.0: "D"}
    labels = {
        0.0: r"regular ($p=0$)",
        0.1: r"small-world ($p=0.1$)",
        1.0: r"random ($p=1$)",
    }
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for p_rw in P_REWIRES:
        sub = df[df["p_rewire"] == p_rw].dropna().sort_values("sigma")
        yerr = np.vstack([sub["dc"] - sub["dc_lo"], sub["dc_hi"] - sub["dc"]])
        ax.errorbar(
            sub["sigma"], sub["dc"], yerr=yerr,
            color=colors[p_rw], marker=markers[p_rw], lw=1.4,
            ms=4.5, capsize=2.3, label=labels[p_rw],
        )
    ax.set_xlabel(r"Noise $\sigma$")
    ax.set_ylabel(r"Critical density $d_c(\sigma)$")
    ax.set_ylim(0, 0.62)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(loc="upper left", frameon=False)
    ax.text(
        0.98, 0.06, rf"beta bootstrap, $n_\mathrm{{eff}}={N_EFF}$",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.82", lw=0.6),
    )
    fig.tight_layout(pad=0.4)
    out_pdf = os.path.join(OUT_DIR, "fig_density_noise_uncertainty.pdf")
    out_png = os.path.join(OUT_DIR, "fig_density_noise_uncertainty.png")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    shutil.copy(out_pdf, os.path.join(PAPER_FIG_DIR, "fig_phase_uncertainty.pdf"))
    plt.close(fig)
    print(f"Saved {out_pdf}")

if __name__ == "__main__":
    result = build_uncertainty()
    print(result.to_string(index=False))
    plot_uncertainty(result)
