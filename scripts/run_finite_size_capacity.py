"""
Finite-size M-mode capacity check.

This script measures stimulus-assisted M-mode capacity at fixed load
alpha=P/N across multiple system sizes.  It uses the same linear
input-projection weight convention as Eq. (Wm) in the manuscript, but
stores the masked Hebb matrix as a sparse matrix so that N=2048 runs are
practical.

The experiment is trial-level cached and resumable.  Re-running the script
only computes missing (N, p_rewire, alpha, trial) combinations.

Outputs
-------
results/finite_size_capacity/finite_size_capacity_trials.csv
results/finite_size_capacity/finite_size_capacity_success.csv
results/finite_size_capacity/finite_size_capacity_alpha_c.csv
results/finite_size_capacity/finite_size_capacity_scaling.csv
results/finite_size_capacity/fig_dynamic_finite_size.pdf
results/finite_size_capacity/fig_dynamic_finite_size.png
paper/figures/fig_dynamic_finite_size.pdf
"""

from __future__ import annotations

import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

OUT_DIR = os.path.join("results", "finite_size_capacity")
PAPER_FIG_DIR = os.path.join("paper", "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

TRIAL_CSV = os.path.join(OUT_DIR, "finite_size_capacity_trials.csv")
SUCCESS_CSV = os.path.join(OUT_DIR, "finite_size_capacity_success.csv")
ALPHAC_CSV = os.path.join(OUT_DIR, "finite_size_capacity_alpha_c.csv")
SCALING_CSV = os.path.join(OUT_DIR, "finite_size_capacity_scaling.csv")

N_VALUES = [512, 768, 1024, 1536, 2048]
P_REWIRES = [0.0, 0.1, 1.0]
ALPHAS = [round(x, 2) for x in np.arange(0.08, 0.241, 0.02)]
DENSITY = 0.10
N_TRIALS = 25
SUCCESS_THR = 0.90
BOOTSTRAP_REPS = 10000

C_TARGET = 8.0
C_OTHER = 3.0
DELTA = 5.0
T_END = 15.0
DT = 0.02
AVG_FRACTION = 0.10
CHUNK = 64

MAX_WORKERS = max(1, min(4, os.cpu_count() or 1))

def stable_seed(*parts: object) -> int:
    text = "|".join(str(p) for p in parts)
    val = 2166136261
    for ch in text.encode("utf-8"):
        val ^= ch
        val = (val * 16777619) % (2**32)
    return int(val)

def ws_edges(n: int, density: float, p_rw: float, seed: int) -> np.ndarray:
    k = int(round((n - 1) * density))
    if k % 2:
        k += 1
    k = max(2, min(k, n - 1))
    graph = nx.watts_strogatz_graph(n, k, p=p_rw, seed=seed)
    return np.asarray(graph.edges(), dtype=np.int64)

def input_projection(xi: np.ndarray, target_idx: int) -> np.ndarray:
    u = C_OTHER * xi.sum(axis=1).astype(np.float64)
    u += (C_TARGET - C_OTHER) * xi[:, target_idx].astype(np.float64)
    return (xi.T @ u) / xi.shape[0]

def sparse_m_mode_matrix(
    xi: np.ndarray,
    alpha_proj: np.ndarray,
    edges: np.ndarray,
) -> coo_matrix:
    n, p = xi.shape
    i = edges[:, 0]
    j = edges[:, 1]
    vals = np.zeros(len(edges), dtype=np.float64)
    for lo in range(0, p, CHUNK):
        hi = min(p, lo + CHUNK)
        left = xi[i, lo:hi].astype(np.float64)
        right = xi[j, lo:hi].astype(np.float64)
        vals += (left * alpha_proj[lo:hi] * right).sum(axis=1)
    vals /= n
    rows = np.concatenate([i, j])
    cols = np.concatenate([j, i])
    data = np.concatenate([vals, vals])
    return coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()

def run_trial(task: tuple[int, float, float, int]) -> dict[str, float | int]:
    n, p_rw, alpha_load, trial = task
    p_patterns = max(2, int(round(alpha_load * n)))
    seed = stable_seed("capacity-fs-full-v1", n, f"{p_rw:.1f}", f"{alpha_load:.2f}", trial)
    rng = np.random.default_rng(seed)
    xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n, p_patterns))
    target_idx = int(rng.integers(0, p_patterns))
    alpha_proj = input_projection(xi, target_idx)
    edges = ws_edges(n, DENSITY, p_rw, stable_seed("ws", seed))
    w = sparse_m_mode_matrix(xi, alpha_proj, edges)

    target = xi[:, target_idx].astype(np.float64)
    y = target.copy()
    steps = int(round(T_END / DT))
    start_avg = int((1.0 - AVG_FRACTION) * steps)
    acc = 0.0
    count = 0
    for step in range(steps):
        z = np.tanh(DELTA * y)
        y += DT * (-y + w @ z)
        if step >= start_avg:
            acc += float(target @ np.tanh(DELTA * y) / n)
            count += 1

    overlap = abs(acc / max(count, 1))
    return {
        "N": n,
        "density": DENSITY,
        "p_rewire": p_rw,
        "alpha": alpha_load,
        "P": p_patterns,
        "trial": trial,
        "target_idx": target_idx,
        "overlap": overlap,
        "success": int(overlap > SUCCESS_THR),
    }

def append_trial(row: dict[str, float | int]) -> None:
    header = not os.path.exists(TRIAL_CSV) or os.path.getsize(TRIAL_CSV) == 0
    pd.DataFrame([row]).to_csv(TRIAL_CSV, mode="a", header=header, index=False)

def load_done_keys() -> set[tuple[int, float, float, int]]:
    if not os.path.exists(TRIAL_CSV):
        return set()
    df = pd.read_csv(TRIAL_CSV)
    if df.empty:
        return set()
    return {
        (int(r.N), round(float(r.p_rewire), 1), round(float(r.alpha), 2), int(r.trial))
        for r in df.itertuples(index=False)
    }

def alpha_c_from_rates(alphas: np.ndarray, rates: np.ndarray) -> float:
    order = np.argsort(alphas)
    alphas = np.asarray(alphas, dtype=float)[order]
    rates = np.asarray(rates, dtype=float)[order]
    rates = np.minimum.accumulate(rates)
    for idx in range(len(rates) - 1):
        if rates[idx] >= 0.5 >= rates[idx + 1]:
            dr = rates[idx + 1] - rates[idx]
            if abs(dr) < 1e-12:
                return float(alphas[idx])
            frac = (0.5 - rates[idx]) / dr
            return float(alphas[idx] + frac * (alphas[idx + 1] - alphas[idx]))
    return float(alphas[-1]) if rates[-1] > 0.5 else 0.0

def summarize_trials() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trials = pd.read_csv(TRIAL_CSV)
    success = (
        trials.groupby(["N", "density", "p_rewire", "alpha", "P"], as_index=False)
        .agg(
            success_rate=("success", "mean"),
            mean_overlap=("overlap", "mean"),
            std_overlap=("overlap", "std"),
            n_trials=("success", "size"),
        )
        .sort_values(["N", "p_rewire", "alpha"])
        .reset_index(drop=True)
    )
    success["std_overlap"] = success["std_overlap"].fillna(0.0)
    success.to_csv(SUCCESS_CSV, index=False)

    rng = np.random.default_rng(20260506)
    rows = []
    for n in N_VALUES:
        for p_rw in P_REWIRES:
            sub = success[(success["N"] == n) & (success["p_rewire"] == p_rw)].sort_values("alpha")
            alphas = sub["alpha"].to_numpy(dtype=float)
            rates = sub["success_rate"].to_numpy(dtype=float)
            n_trials = sub["n_trials"].to_numpy(dtype=int)
            alpha_hat = alpha_c_from_rates(alphas, rates)
            boot = np.empty(BOOTSTRAP_REPS, dtype=float)
            for rep in range(BOOTSTRAP_REPS):
                sampled = rng.binomial(n_trials, np.clip(rates, 0, 1)) / n_trials
                boot[rep] = alpha_c_from_rates(alphas, sampled)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append(
                {
                    "N": n,
                    "density": DENSITY,
                    "p_rewire": p_rw,
                    "alpha_c": alpha_hat,
                    "alpha_c_lo": lo,
                    "alpha_c_hi": hi,
                    "alpha_c_se": float(np.std(boot, ddof=1)),
                    "n_trials": int(np.min(n_trials)),
                }
            )
    alphac = pd.DataFrame(rows)
    alphac.to_csv(ALPHAC_CSV, index=False)

    scaling = fit_scaling(success)
    scaling.to_csv(SCALING_CSV, index=False)
    return success, alphac, scaling

def fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    pred = intercept + slope * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return float(intercept), float(slope), r2

def fit_scaling(success: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(20260507)
    rows = []
    for p_rw in P_REWIRES:
        group_alpha = []
        group_boot = []
        for n in N_VALUES:
            sub = success[(success["N"] == n) & (success["p_rewire"] == p_rw)].sort_values("alpha")
            alphas = sub["alpha"].to_numpy(dtype=float)
            rates = sub["success_rate"].to_numpy(dtype=float)
            n_trials = sub["n_trials"].to_numpy(dtype=int)
            group_alpha.append(alpha_c_from_rates(alphas, rates))
            boot = np.empty(BOOTSTRAP_REPS, dtype=float)
            for rep in range(BOOTSTRAP_REPS):
                sampled = rng.binomial(n_trials, np.clip(rates, 0, 1)) / n_trials
                boot[rep] = alpha_c_from_rates(alphas, sampled)
            group_boot.append(boot)

        y = np.asarray(group_alpha, dtype=float)
        x_sqrt = 1.0 / np.sqrt(np.asarray(N_VALUES, dtype=float))
        x_inv = 1.0 / np.asarray(N_VALUES, dtype=float)
        for model_name, x in [("1/sqrt(N)", x_sqrt), ("1/N", x_inv)]:
            alpha_inf, slope, r2 = fit_line(x, y)
            boot_inf = np.empty(BOOTSTRAP_REPS, dtype=float)
            for rep in range(BOOTSTRAP_REPS):
                yb = np.asarray([b[rep] for b in group_boot], dtype=float)
                boot_inf[rep], _, _ = fit_line(x, yb)
            lo, hi = np.percentile(boot_inf, [2.5, 97.5])
            rows.append(
                {
                    "p_rewire": p_rw,
                    "model": model_name,
                    "alpha_inf": alpha_inf,
                    "alpha_inf_lo": lo,
                    "alpha_inf_hi": hi,
                    "slope": slope,
                    "r2": r2,
                }
            )
    return pd.DataFrame(rows)

def plot_results(success: pd.DataFrame, alphac: pd.DataFrame, scaling: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "cm",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.5,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    colors = {0.0: "#0072B2", 0.1: "#E69F00", 1.0: "#009E73"}
    markers = {0.0: "o", 0.1: "s", 1.0: "D"}
    labels = {
        0.0: r"regular ($p=0$)",
        0.1: r"small-world ($p=0.1$)",
        1.0: r"random ($p=1$)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35))
    ax = axes[0]
    for p_rw in P_REWIRES:
        sub = alphac[alphac["p_rewire"] == p_rw].sort_values("N")
        yerr = np.vstack([sub["alpha_c"] - sub["alpha_c_lo"], sub["alpha_c_hi"] - sub["alpha_c"]])
        ax.errorbar(
            sub["N"],
            sub["alpha_c"],
            yerr=yerr,
            color=colors[p_rw],
            marker=markers[p_rw],
            lw=1.2,
            ms=4.2,
            capsize=2.0,
            label=labels[p_rw],
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(N_VALUES)
    ax.set_xticklabels([str(n) for n in N_VALUES], rotation=35)
    ax.axhline(0.14, color="0.45", lw=0.8, ls=":", zorder=0)
    ax.set_xlabel(r"System size $N$")
    ax.set_ylabel(r"Dynamic $\alpha_c$")
    ax.set_ylim(0.08, 0.24)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(loc="upper left", frameon=False)

    ax = axes[1]
    x = 1.0 / np.sqrt(np.asarray(N_VALUES, dtype=float))
    x_fit = np.linspace(0.0, x.max() * 1.05, 100)
    for p_rw in P_REWIRES:
        sub = alphac[alphac["p_rewire"] == p_rw].sort_values("N")
        yerr = np.vstack([sub["alpha_c"] - sub["alpha_c_lo"], sub["alpha_c_hi"] - sub["alpha_c"]])
        fit = scaling[(scaling["p_rewire"] == p_rw) & (scaling["model"] == "1/sqrt(N)")].iloc[0]
        ax.errorbar(
            x,
            sub["alpha_c"],
            yerr=yerr,
            color=colors[p_rw],
            marker=markers[p_rw],
            lw=0,
            ms=4.0,
            capsize=2.0,
        )
        ax.plot(x_fit, fit["alpha_inf"] + fit["slope"] * x_fit, color=colors[p_rw], lw=1.0, ls="--")
        ax.plot(0, fit["alpha_inf"], marker=markers[p_rw], color=colors[p_rw], ms=4.0, mec="white", mew=0.4)
    ax.axhline(0.14, color="0.45", lw=0.8, ls=":", zorder=0)
    ax.set_xlabel(r"$N^{-1/2}$")
    ax.set_ylabel(r"Extrapolated $\alpha_c$")
    ax.set_xlim(-0.001, x.max() * 1.08)
    ax.set_ylim(0.08, 0.24)
    ax.grid(alpha=0.25, linewidth=0.5)

    ax = axes[2]
    n_show = max(N_VALUES)
    for p_rw in P_REWIRES:
        sub = success[(success["N"] == n_show) & (success["p_rewire"] == p_rw)].sort_values("alpha")
        ax.plot(
            sub["alpha"],
            sub["success_rate"],
            color=colors[p_rw],
            marker=markers[p_rw],
            lw=1.2,
            ms=3.8,
            label=labels[p_rw],
        )
    ax.axhline(0.5, color="0.45", lw=0.8, ls="--")
    ax.axvline(0.14, color="0.45", lw=0.8, ls=":")
    ax.set_xlabel(r"Load $\alpha=P/N$ at $N=2048$")
    ax.set_ylabel("Success rate")
    ax.set_xlim(0.075, 0.245)
    ax.set_ylim(-0.04, 1.04)
    ax.grid(alpha=0.25, linewidth=0.5)

    fig.text(0.02, 0.98, "a", fontsize=9, fontweight="bold", va="top")
    fig.text(0.345, 0.98, "b", fontsize=9, fontweight="bold", va="top")
    fig.text(0.67, 0.98, "c", fontsize=9, fontweight="bold", va="top")
    fig.tight_layout(pad=0.45, w_pad=1.0)

    out_pdf = os.path.join(OUT_DIR, "fig_dynamic_finite_size.pdf")
    out_png = os.path.join(OUT_DIR, "fig_dynamic_finite_size.png")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    shutil.copy(out_pdf, os.path.join(PAPER_FIG_DIR, "fig_dynamic_finite_size.pdf"))
    plt.close(fig)
    print(f"Saved {out_pdf}")

def main() -> None:
    all_tasks = [
        (n, p_rw, alpha_load, trial)
        for n in N_VALUES
        for p_rw in P_REWIRES
        for alpha_load in ALPHAS
        for trial in range(N_TRIALS)
    ]
    done = load_done_keys()
    missing = [
        task
        for task in all_tasks
        if (task[0], round(task[1], 1), round(task[2], 2), task[3]) not in done
    ]
    print(f"Total tasks: {len(all_tasks)}; cached: {len(done)}; missing: {len(missing)}")
    print(f"Workers: {MAX_WORKERS}; T_END={T_END}; DT={DT}; trials per point={N_TRIALS}")

    t0 = time.time()
    completed = 0
    if missing:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(run_trial, task): task for task in missing}
            for future in as_completed(futures):
                row = future.result()
                append_trial(row)
                completed += 1
                if completed == 1 or completed % 25 == 0 or completed == len(missing):
                    elapsed = time.time() - t0
                    rate = completed / max(elapsed, 1e-9)
                    remaining = (len(missing) - completed) / max(rate, 1e-9)
                    print(
                        f"{completed:4d}/{len(missing)} done "
                        f"({100*completed/len(missing):5.1f}%), "
                        f"last: N={row['N']} p={row['p_rewire']} "
                        f"alpha={row['alpha']:.2f} trial={row['trial']} "
                        f"overlap={row['overlap']:.3f}; "
                        f"ETA={remaining/60:.1f} min",
                        flush=True,
                    )

    success, alphac, scaling = summarize_trials()
    plot_results(success, alphac, scaling)
    print("\nAlpha_c estimates:")
    print(alphac.to_string(index=False))
    print("\nFinite-size extrapolation:")
    print(scaling.to_string(index=False))

if __name__ == "__main__":
    main()
