"""Overlap plotting utilities for Hopfield trajectories."""

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def _overlap_series(HN, y, pattern_idx):
    signal = np.tanh(5 * y)
    return np.abs(np.einsum("n,nt...->t...", HN.mems[:, pattern_idx], signal) / HN.N)

def _mean_and_bounds(values):
    mean = values.mean(axis=-1)
    std = values.std(axis=-1)
    return mean, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1)

def PlotOverlap(HN, EMA, y, T, col, n, sigma, In):
    if y.ndim == 2:
        y = y[:, :, None]

    x = np.linspace(0, T, y.shape[1])
    overlaps = np.stack([_overlap_series(HN, y, p) for p in range(HN.P)])
    mean, lo, hi = _mean_and_bounds(overlaps)

    prefix = "Mult" if EMA.C == "M" else "Add"
    noise = "_noise" if sigma != 0 else ""
    csv_name = f"Trajectories{prefix}{noise}_{n}_{In}.csv"
    pdf_name = f"TrajectoryOverlap_{prefix}{noise}_{n}_{In}.pdf"

    pd.DataFrame(mean).to_csv(csv_name, index=False)
    pd.DataFrame(lo).to_csv("err1.csv", index=False)
    pd.DataFrame(hi).to_csv("err2.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 4))
    for p in range(HN.P - 1, -1, -1):
        if p < len(col):
            color, alpha, lw, ls = col[p], 0.45, 2.0, "-"
        else:
            color, alpha, lw, ls = "orange", 0.25, 1.0, ":"
        ax.plot(x[1:], mean[p, 1:], color=color, linewidth=lw, linestyle=ls)
        ax.fill_between(x[1:], lo[p, 1:], hi[p, 1:], color=color, alpha=alpha)

    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$|\langle \xi, y(t)\rangle|$")
    fig.tight_layout()
    fig.savefig(pdf_name, bbox_inches="tight")
    plt.close(fig)

def PlotOverlapCon(HN, y, T, d_sigma, n, save_title):
    x = np.linspace(0, T, y.shape[1])
    cmap = [cm.get_cmap("YlOrRd"), cm.get_cmap("YlGn"), cm.get_cmap("BuPu")]
    colors = [cmap_i(np.linspace(0, 1, d_sigma)) for cmap_i in cmap]

    fig, ax = plt.subplots(figsize=(12, 4))
    for pattern_idx in range(3):
        values = np.zeros((d_sigma, y.shape[1], y.shape[2]))
        for d in range(d_sigma):
            values[d] = _overlap_series(HN, y[:, :, :, d], pattern_idx)

        mean, lo, hi = _mean_and_bounds(values)
        pd.DataFrame(mean).to_csv(f"M_cont_{pattern_idx + 1}.csv", index=False)
        pd.DataFrame(lo).to_csv(f"err1_cont_{pattern_idx + 1}.csv", index=False)
        pd.DataFrame(hi).to_csv(f"err2_cont_{pattern_idx + 1}.csv", index=False)

        for d in range(d_sigma):
            ax.plot(x, mean[d], color=colors[pattern_idx][d], linewidth=1.5)
            ax.fill_between(x, lo[d], hi[d], color=colors[pattern_idx][d], alpha=0.08)

    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$|\langle \xi, y(t)\rangle|$")
    fig.tight_layout()
    fig.savefig(save_title, bbox_inches="tight")
    plt.close(fig)
