"""
C_target sensitivity check.

The main manuscript uses C_target=8 in the input-projection M-mode
protocol.  This script tests whether the topology-dependent capacity
ordering is robust to moderate changes in the target input strength.

The implementation matches Eq. (Wm) in the manuscript and uses a sparse
masked Hebb matrix for speed.  Results are cached at the trial level, so
the script can be restarted after interruption.

Outputs
-------
results/ctarget_sensitivity/ctarget_sensitivity_trials.csv
results/ctarget_sensitivity/ctarget_sensitivity_success.csv
results/ctarget_sensitivity/ctarget_sensitivity_alpha_c.csv
results/ctarget_sensitivity/fig_ctarget_sensitivity.pdf
paper/figures/fig_ctarget_sensitivity.pdf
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

OUT_DIR = os.path.join("results", "ctarget_sensitivity")
PAPER_FIG_DIR = os.path.join("paper", "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

TRIAL_CSV = os.path.join(OUT_DIR, "ctarget_sensitivity_trials.csv")
SUCCESS_CSV = os.path.join(OUT_DIR, "ctarget_sensitivity_success.csv")
ALPHAC_CSV = os.path.join(OUT_DIR, "ctarget_sensitivity_alpha_c.csv")

N = 1024
DENSITY = 0.10
SIGMA = 0.0
C_TARGET_VALUES = [6.0, 7.0, 8.0, 10.0]
C_OTHER = 3.0
P_REWIRES = [0.0, 0.1, 0.3, 1.0]
ALPHAS = [round(x, 2) for x in np.arange(0.06, 0.341, 0.02)]
N_TRIALS = 20
SUCCESS_THR = 0.90
BOOTSTRAP_REPS = 8000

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

def input_projection(xi: np.ndarray, target_idx: int, c_target: float) -> np.ndarray:
    u = C_OTHER * xi.sum(axis=1).astype(np.float64)
    u += (c_target - C_OTHER) * xi[:, target_idx].astype(np.float64)
    return (xi.T @ u) / xi.shape[0]

def sparse_m_mode_matrix(xi: np.ndarray, alpha_proj: np.ndarray, edges: np.ndarray):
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

def run_trial(task: tuple[float, float, float, int]) -> dict[str, float | int]:
    c_target, p_rw, alpha_load, trial = task
    p_patterns = max(2, int(round(alpha_load * N)))
    seed = stable_seed(
        "ctarget-sensitivity-v1",
        f"{c_target:.1f}",
        f"{p_rw:.1f}",
        f"{alpha_load:.2f}",
        trial,
    )
    rng = np.random.default_rng(seed)
    xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(N, p_patterns))
    target_idx = int(rng.integers(0, p_patterns))
    alpha_proj = input_projection(xi, target_idx, c_target)
    edges = ws_edges(N, DENSITY, p_rw, stable_seed("ws", seed))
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
            acc += float(target @ np.tanh(DELTA * y) / N)
            count += 1
    overlap = abs(acc / max(count, 1))
    return {
        "N": N,
        "density": DENSITY,
        "sigma": SIGMA,
        "C_target": c_target,
        "C_other": C_OTHER,
        "p_rewire": p_rw,
        "alpha": alpha_load,
        "P": p_patterns,
        "trial": trial,
        "overlap": overlap,
        "success": int(overlap > SUCCESS_THR),
    }

def append_trial(row: dict[str, float | int]) -> None:
    header = not os.path.exists(TRIAL_CSV) or os.path.getsize(TRIAL_CSV) == 0
    pd.DataFrame([row]).to_csv(TRIAL_CSV, mode="a", header=header, index=False)

def load_done_keys() -> set[tuple[float, float, float, int]]:
    if not os.path.exists(TRIAL_CSV):
        return set()
    df = pd.read_csv(TRIAL_CSV)
    if df.empty:
        return set()
    return {
        (
            round(float(r.C_target), 1),
            round(float(r.p_rewire), 1),
            round(float(r.alpha), 2),
            int(r.trial),
        )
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

def summarize() -> tuple[pd.DataFrame, pd.DataFrame]:
    trials = pd.read_csv(TRIAL_CSV)
    success = (
        trials.groupby(["C_target", "N", "density", "sigma", "p_rewire", "alpha", "P"], as_index=False)
        .agg(
            success_rate=("success", "mean"),
            mean_overlap=("overlap", "mean"),
            std_overlap=("overlap", "std"),
            n_trials=("success", "size"),
        )
        .sort_values(["C_target", "p_rewire", "alpha"])
        .reset_index(drop=True)
    )
    success["std_overlap"] = success["std_overlap"].fillna(0.0)
    success.to_csv(SUCCESS_CSV, index=False)

    rng = np.random.default_rng(20260508)
    rows = []
    for c_target in C_TARGET_VALUES:
        for p_rw in P_REWIRES:
            sub = success[
                (success["C_target"] == c_target) & (success["p_rewire"] == p_rw)
            ].sort_values("alpha")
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
                    "C_target": c_target,
                    "N": N,
                    "density": DENSITY,
                    "sigma": SIGMA,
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
    return success, alphac

def plot_results(success: pd.DataFrame, alphac: pd.DataFrame) -> None:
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
    colors = {0.0: "#0072B2", 0.1: "#E69F00", 0.3: "#CC79A7", 1.0: "#009E73"}
    markers = {0.0: "o", 0.1: "s", 0.3: "^", 1.0: "D"}
    labels = {
        0.0: r"regular ($p=0$)",
        0.1: r"small-world ($p=0.1$)",
        0.3: r"intermediate ($p=0.3$)",
        1.0: r"random ($p=1$)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.55))
    ax = axes[0]
    for p_rw in P_REWIRES:
        sub = alphac[alphac["p_rewire"] == p_rw].sort_values("C_target")
        yerr = np.vstack([sub["alpha_c"] - sub["alpha_c_lo"], sub["alpha_c_hi"] - sub["alpha_c"]])
        ax.errorbar(
            sub["C_target"],
            sub["alpha_c"],
            yerr=yerr,
            color=colors[p_rw],
            marker=markers[p_rw],
            lw=1.2,
            ms=4.3,
            capsize=2.0,
            label=labels[p_rw],
        )
    ax.set_xlabel(r"Target input strength $C_{\mathrm{target}}$")
    ax.set_ylabel(r"Critical load $\alpha_c$")
    ax.set_xticks(C_TARGET_VALUES)
    ax.set_ylim(0.04, 0.29)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(loc="lower right", frameon=False)

    ax = axes[1]
    c_show = 8.0
    for p_rw in P_REWIRES:
        sub = success[(success["C_target"] == c_show) & (success["p_rewire"] == p_rw)].sort_values("alpha")
        ax.plot(
            sub["alpha"],
            sub["success_rate"],
            color=colors[p_rw],
            marker=markers[p_rw],
            lw=1.2,
            ms=3.7,
            label=labels[p_rw],
        )
    ax.axhline(0.5, color="0.45", lw=0.8, ls="--")
    ax.axvline(0.14, color="0.45", lw=0.8, ls=":")
    ax.set_xlabel(r"Load $\alpha=P/N$ at $C_{\mathrm{target}}=8$")
    ax.set_ylabel("Success rate")
    ax.set_xlim(0.055, 0.265)
    ax.set_ylim(-0.04, 1.04)
    ax.grid(alpha=0.25, linewidth=0.5)

    fig.text(0.02, 0.98, "a", fontsize=9, fontweight="bold", va="top")
    fig.text(0.51, 0.98, "b", fontsize=9, fontweight="bold", va="top")
    fig.tight_layout(pad=0.45, w_pad=1.2)

    out_pdf = os.path.join(OUT_DIR, "fig_ctarget_sensitivity.pdf")
    out_png = os.path.join(OUT_DIR, "fig_ctarget_sensitivity.png")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    shutil.copy(out_pdf, os.path.join(PAPER_FIG_DIR, "fig_ctarget_sensitivity.pdf"))
    plt.close(fig)
    print(f"Saved {out_pdf}")

def main() -> None:
    all_tasks = [
        (c_target, p_rw, alpha_load, trial)
        for c_target in C_TARGET_VALUES
        for p_rw in P_REWIRES
        for alpha_load in ALPHAS
        for trial in range(N_TRIALS)
    ]
    done = load_done_keys()
    missing = [
        task
        for task in all_tasks
        if (round(task[0], 1), round(task[1], 1), round(task[2], 2), task[3]) not in done
    ]
    print(f"Total tasks: {len(all_tasks)}; cached: {len(done)}; missing: {len(missing)}")
    print(f"Workers: {MAX_WORKERS}; N={N}; d={DENSITY}; trials per point={N_TRIALS}")

    t0 = time.time()
    if missing:
        completed = 0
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
                        f"last: C={row['C_target']:.1f} p={row['p_rewire']:.1f} "
                        f"alpha={row['alpha']:.2f} trial={row['trial']} "
                        f"overlap={row['overlap']:.3f}; ETA={remaining/60:.1f} min",
                        flush=True,
                    )

    success, alphac = summarize()
    plot_results(success, alphac)
    print("\nC_target sensitivity alpha_c estimates:")
    print(alphac.to_string(index=False))

if __name__ == "__main__":
    main()
