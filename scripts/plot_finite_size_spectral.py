"""
Build uncertainty and finite-size diagnostics for the paper.

Outputs
-------
results/uncertainty/alpha_c_uncertainty.csv
results/finite_size/spectral_finite_size.csv
results/finite_size/fig_finite_size.pdf
paper/figures/fig_finite_size.pdf
"""

import os
import shutil

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

UNC_DIR = os.path.join("results", "uncertainty")
FS_DIR = os.path.join("results", "finite_size")
os.makedirs(UNC_DIR, exist_ok=True)
os.makedirs(FS_DIR, exist_ok=True)

ALPHA_OUT = os.path.join(UNC_DIR, "alpha_c_uncertainty.csv")
FS_OUT = os.path.join(FS_DIR, "spectral_finite_size.csv")

DENSITIES = [0.05, 0.10, 0.20]
P_REWIRES = [0.0, 0.1, 0.3, 1.0]
N_TRIALS_BY_DENSITY = {0.05: 15, 0.10: 25, 0.20: 15}
BOOTSTRAP_REPS = 20000

def alpha_c_from_rates(alphas, rates):
    order = np.argsort(alphas)
    alphas = np.asarray(alphas, dtype=float)[order]
    rates = np.asarray(rates, dtype=float)[order]
    for i in range(len(rates) - 1):
        if rates[i] >= 0.5 >= rates[i + 1]:
            dr = rates[i + 1] - rates[i]
            if abs(dr) < 1e-12:
                return float(alphas[i])
            return float(alphas[i] + (alphas[i + 1] - alphas[i]) * (0.5 - rates[i]) / dr)
    return float(alphas[-1]) if rates[-1] > 0.5 else 0.0

def load_capacity_curve(density, p_rw):
    if abs(density - 0.10) < 1e-9:
        df = pd.read_csv(os.path.join("results", "capacity_nf", "capacity_nf_results.csv"))
        df = df[(df["sigma"] == 0.0) & (df["p_rewire"] == p_rw)].copy()
    else:
        df = pd.read_csv(os.path.join("results", "capacity_collapse", "capacity_collapse_raw.csv"))
        df = df[(df["density"] == density) & (df["p_rewire"] == p_rw)].copy()
    return df.sort_values("alpha").reset_index(drop=True)

def build_alpha_uncertainty():
    rng = np.random.default_rng(20260506)
    rows = []
    for density in DENSITIES:
        n_trials = N_TRIALS_BY_DENSITY[density]
        for p_rw in P_REWIRES:
            curve = load_capacity_curve(density, p_rw)
            if curve.empty:
                continue

            alphas = curve["alpha"].to_numpy(dtype=float)
            rates = curve["success_rate"].to_numpy(dtype=float)
            alpha_hat = alpha_c_from_rates(alphas, rates)

            boot = np.empty(BOOTSTRAP_REPS, dtype=float)
            for b in range(BOOTSTRAP_REPS):
                sampled_rates = rng.binomial(n_trials, np.clip(rates, 0, 1)) / n_trials
                boot[b] = alpha_c_from_rates(alphas, sampled_rates)

            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({
                "density": density,
                "p_rewire": p_rw,
                "alpha_c": alpha_hat,
                "alpha_c_lo": lo,
                "alpha_c_hi": hi,
                "alpha_c_err_lo": alpha_hat - lo,
                "alpha_c_err_hi": hi - alpha_hat,
                "n_trials": n_trials,
            })

    out = pd.DataFrame(rows).sort_values(["density", "p_rewire"]).reset_index(drop=True)
    out.to_csv(ALPHA_OUT, index=False)
    print(f"Saved {ALPHA_OUT}")
    return out

def ws_edges(n, density, p_rw, rng):
    k = int(n * density)
    if k % 2:
        k += 1
    k = max(2, min(k, n - 1))
    seed = int(rng.integers(0, 2**31 - 1))
    graph = nx.watts_strogatz_graph(n, k, p=p_rw, seed=seed)
    return np.array(graph.edges(), dtype=np.int64)

def sparse_hebb_gap(n, p_patterns, density, p_rw, rng):
    xi = rng.choice([-1.0, 1.0], size=(n, p_patterns))
    edges = ws_edges(n, density, p_rw, rng)
    i = edges[:, 0]
    j = edges[:, 1]
    vals = np.einsum("ij,ij->i", xi[i], xi[j]) / (n * density)
    rows = np.concatenate([i, j])
    cols = np.concatenate([j, i])
    data = np.concatenate([vals, vals])
    w = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    eigvals = np.sort(eigsh(w, k=p_patterns + 1, which="LA", return_eigenvectors=False))
    return float(eigvals[1] - eigvals[0])

def build_finite_size_spectral():
    n_values = [512, 1024, 2048]
    density = 0.10
    p_patterns = 10
    n_instances = 8
    rng = np.random.default_rng(20260506)

    rows = []
    for n in n_values:
        for p_rw in P_REWIRES:
            gaps = []
            for inst in range(n_instances):
                gap = sparse_hebb_gap(n, p_patterns, density, p_rw, rng)
                gaps.append(gap)
                print(f"N={n:4d} p={p_rw:3.1f} inst={inst + 1}/{n_instances} gap={gap:.4f}")
            rows.append({
                "N": n,
                "density": density,
                "P": p_patterns,
                "p_rewire": p_rw,
                "gap_mean": float(np.mean(gaps)),
                "gap_std": float(np.std(gaps, ddof=1)),
                "n_instances": n_instances,
            })

    out = pd.DataFrame(rows).sort_values(["N", "p_rewire"]).reset_index(drop=True)
    out.to_csv(FS_OUT, index=False)
    print(f"Saved {FS_OUT}")
    return out

def plot_finite_size(df):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    colors = {0.0: "#0072B2", 0.1: "#E69F00", 0.3: "#CC79A7", 1.0: "#009E73"}
    markers = {0.0: "o", 0.1: "s", 0.3: "^", 1.0: "D"}
    labels = {
        0.0: r"$p_\mathrm{rw}=0$",
        0.1: r"$p_\mathrm{rw}=0.1$",
        0.3: r"$p_\mathrm{rw}=0.3$",
        1.0: r"$p_\mathrm{rw}=1$",
    }

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for p_rw in P_REWIRES:
        sub = df[df["p_rewire"] == p_rw].sort_values("N")
        ax.errorbar(
            sub["N"], sub["gap_mean"], yerr=sub["gap_std"],
            color=colors[p_rw], marker=markers[p_rw], lw=1.5,
            ms=4.8, capsize=2.5, label=labels[p_rw],
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks([512, 1024, 2048])
    ax.set_xticklabels(["512", "1024", "2048"])
    ax.set_xlabel(r"System size $N$")
    ax.set_ylabel(r"Spectral gap $\Delta$")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.22, linewidth=0.5)
    ax.legend(loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.5)
    ax.text(
        0.98, 0.06, r"$d=0.1,\;P=10$",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", lw=0.6),
    )
    fig.tight_layout(pad=0.5)

    out_pdf = os.path.join(FS_DIR, "fig_finite_size.pdf")
    out_png = os.path.join(FS_DIR, "fig_finite_size.png")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    shutil.copy(out_pdf, os.path.join("paper", "figures", "fig_finite_size.pdf"))
    plt.close(fig)
    print(f"Saved {out_pdf} and copied to paper/figures")

if __name__ == "__main__":
    build_alpha_uncertainty()
    fs_df = build_finite_size_spectral()
    plot_finite_size(fs_df)
