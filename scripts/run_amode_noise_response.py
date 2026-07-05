

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import networkx as nx
import os
from typing import List

from hopfield_network import HNN
from euler_maruyama import EM

params = {
    'ytick.labelsize': 13,
    'xtick.labelsize': 13,
    'axes.labelsize': 15,
    'font.size': 12,
    'axes.titlesize': 13,
}
plt.rcParams.update(params)

np.random.seed(42)

OUT_DIR = os.path.join('results', 'sr')
os.makedirs(OUT_DIR, exist_ok=True)

C_TYPE = 'R'
EPS = 0.5

SIGMA: List[float] = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
D_SIGMA = len(SIGMA)

T_INI, T_END, DT = 0, 30, 0.01
x_axis = np.arange(T_INI, T_END, DT)
T = len(x_axis)
N_SEGS = 3
S = 25

FIXED_DENSITY = 0.04
REWIRE_LIST = [0, 0.01, 0.05, 0.1, 0.2, 0.3, 1.0]

PLOT_REWIRES = [0.0, 0.05, 0.1, 0.3, 1.0]

REWIRE_COLORS = {
    0.0:  '#1f77b4',
    0.05: '#2ca02c',
    0.1:  '#ff7f0e',
    0.3:  '#9467bd',
    1.0:  '#d62728',
}

def make_initial_condition_20(target_memory: np.ndarray, N: int) -> np.ndarray:
    """Helper function."""
    flip_mask = np.ones(N)
    flip_mask[:int(N * 0.2)] = -1
    return target_memory * flip_mask

HN = HNN(C_TYPE, EPS)
HN.net()
HN.y0_gen()

k_ref = int(HN.N * FIXED_DENSITY)
if k_ref % 2 != 0:
    k_ref += 1
G0 = nx.watts_strogatz_graph(HN.N, k_ref, p=0)
L0 = nx.average_shortest_path_length(G0)
C0 = nx.average_clustering(G0)

topo_metrics = {}
for p_rw in REWIRE_LIST:
    G = nx.watts_strogatz_graph(HN.N, k_ref, p=p_rw)
    topo_metrics[p_rw] = {
        'L/L0': nx.average_shortest_path_length(G) / L0,
        'C/C0': nx.average_clustering(G) / C0,
    }
    print(f"  p={p_rw:.3f}: L/L0={topo_metrics[p_rw]['L/L0']:.3f}, "
          f"C/C0={topo_metrics[p_rw]['C/C0']:.3f}")

all_records = []

for p_rw in REWIRE_LIST:
    print(f"\n{'='*50}")
    print(f"p_rewire = {p_rw}")
    print(f"{'='*50}")

    Y = np.zeros((HN.N, T * N_SEGS, S, D_SIGMA))

    init_conds = np.zeros((S, N_SEGS, HN.N))
    for s in range(S):
        for j in range(N_SEGS):
            init_conds[s, j] = make_initial_condition_20(HN.mems[:, j], HN.N)

    for s in range(S):
        for d in range(D_SIGMA):
            for j in range(N_SEGS):
                EMa = EM(HN, T_INI, T_END, DT, 'A', 'c')
                HN.y0 = init_conds[s, j]
                u_zero = np.zeros(HN.N)
                y = EMa.Eu_Ma_Test(
                    HN, SIGMA[d], u_zero,
                    p_connect=FIXED_DENSITY,
                    p_rewire=p_rw,
                    topology='small_world',
                )
                Y[:, j * T:(j + 1) * T, s, d] = y

    seg_start = int(T * N_SEGS * 0.9)
    for d_idx in range(D_SIGMA):
        sig_final = np.tanh(5 * Y[:, seg_start:, :, d_idx])
        final_overlap = float(np.mean(
            (1 / HN.N) * np.abs(
                np.einsum('n,nts->ts', HN.mems[:, 2], sig_final)
            )
        ))
        all_records.append({
            'p_rewire': p_rw,
            'sigma': SIGMA[d_idx],
            'L/L0': topo_metrics[p_rw]['L/L0'],
            'C/C0': topo_metrics[p_rw]['C/C0'],
            'final_overlap': final_overlap,
        })
        print(f"  sigma={SIGMA[d_idx]:.2f}: final_overlap={final_overlap:.4f}")

results_df = pd.DataFrame(all_records)
results_df.to_csv(os.path.join(OUT_DIR, 'sr_results.csv'), index=False)

fig, ax = plt.subplots(figsize=(9, 6))

for p_rw in PLOT_REWIRES:
    sub = results_df[results_df['p_rewire'] == p_rw].sort_values('sigma')
    lbl = (f"p={p_rw:.2f}  "
           f"(L/L0={topo_metrics[p_rw]['L/L0']:.2f}, "
           f"C/C0={topo_metrics[p_rw]['C/C0']:.2f})")
    ax.plot(
        sub['sigma'], sub['final_overlap'],
        color=REWIRE_COLORS[p_rw], linewidth=2.5,
        marker='o', markersize=7, label=lbl,
    )

ax.axvline(x=0, color='gray', linestyle=':', linewidth=1)
ax.set_xlabel(r'Noise amplitude $\sigma$')
ax.set_ylabel(r'Final target overlap $\bar{m}_3$')
ax.set_title('A-mode noise response under 20% localized corruption')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'sr_overlap_vs_sigma.pdf'), bbox_inches='tight')
plt.close()

sigma_colors_map = {
    0:    '#1f77b4',
    0.05: '#aec7e8',
    0.1:  '#2ca02c',
    0.2:  '#98df8a',
    0.3:  '#ff7f0e',
    0.5:  '#ffbb78',
    1.0:  '#d62728',
}

fig, ax = plt.subplots(figsize=(9, 6))

for sig_val in SIGMA:
    sub = results_df[results_df['sigma'] == sig_val].sort_values('p_rewire')
    ax.semilogx(
        sub['p_rewire'], sub['final_overlap'],
        color=sigma_colors_map[sig_val], linewidth=2.2,
        marker='s', markersize=6,
        label=rf'$\sigma={sig_val}$',
    )

ax.set_xlabel(r'$p_{rewire}$')
ax.set_ylabel(r'Final target overlap $\bar{m}_3$')
ax.set_title('A-mode overlap versus topology under 20% localized corruption')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'sr_overlap_vs_topology.pdf'), bbox_inches='tight')
plt.close()

print("\n" + "="*55)
print("="*55)

for p_rw in REWIRE_LIST:
    sub = results_df[results_df['p_rewire'] == p_rw].sort_values('sigma')
    baseline = float(sub[sub['sigma'] == 0]['final_overlap'].values[0])
    best_row = sub.loc[sub['final_overlap'].idxmax()]
    best_sigma = best_row['sigma']
    best_val = best_row['final_overlap']
    sr_found = (best_sigma > 0) and (best_val > baseline + 0.02)
    status = 'noise-assisted gain' if sr_found else 'no clear gain'
    print(f"  p={p_rw:.3f}: baseline(sigma=0)={baseline:.4f}, "
          f"best sigma={best_sigma:.2f} -> {best_val:.4f}  [{status}]")
