

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import networkx as nx
from typing import List

from hopfield_network import HNN
from euler_maruyama import EM

params = {
    'ytick.labelsize': 14,
    'xtick.labelsize': 14,
    'axes.labelsize': 16,
    'font.size': 13,
    'axes.titlesize': 15,
}
plt.rcParams.update(params)

np.random.seed(42)

OUT_DIR = 'results'
os.makedirs(OUT_DIR, exist_ok=True)

C_TYPE = 'R'
EPS = 0.5
SIGMA: List[int] = [0, 2, 4]
D_SIGMA = len(SIGMA)

T_INI, T_END, DT = 0, 30, 0.01
x_axis = np.arange(T_INI, T_END, DT)
T = len(x_axis)
N_SEGS = 3
S = 25

FIXED_DENSITY = 0.04
REWIRE_LIST = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 1.0]

CORRUPT_MODES = ['corrupt_20', 'corrupt_40', 'uniform_rand']
CORRUPT_LABELS = {
    'corrupt_20':   '20% local flip',
    'corrupt_40':   '40% local flip (baseline)',
    'uniform_rand': '40% uniform random',
}
SIGMA_COLORS = ['steelblue', 'darkorange', 'crimson']

def make_initial_condition(target_memory: np.ndarray, N: int, mode: str) -> np.ndarray:
    """Helper function.

    Args:
        mode: 'corrupt_20' | 'corrupt_40' | 'uniform_rand'

    Returns:
    """
    flip_mask = np.ones(N)
    if mode == 'corrupt_20':
        flip_mask[:int(N * 0.2)] = -1
    elif mode == 'corrupt_40':
        flip_mask[:int(N * 0.4)] = -1
    elif mode == 'uniform_rand':
        idx = np.random.choice(N, size=int(N * 0.4), replace=False)
        flip_mask[idx] = -1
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
    L_val = nx.average_shortest_path_length(G)
    C_val = nx.average_clustering(G)
    topo_metrics[p_rw] = {'L/L0': L_val / L0, 'C/C0': C_val / C0}
    print(f"  p={p_rw:.3f}: L/L0={L_val/L0:.3f}, C/C0={C_val/C0:.3f}")

all_records = []

for mode in CORRUPT_MODES:
    print(f"\n{'='*60}")
    print(f"{'='*60}")

    for p_rw in REWIRE_LIST:
        print(f"  p_rewire={p_rw}")

        Y = np.zeros((HN.N, T * N_SEGS, S, D_SIGMA))

        init_conds = np.zeros((S, N_SEGS, HN.N))
        for s in range(S):
            for j in range(N_SEGS):
                init_conds[s, j] = make_initial_condition(HN.mems[:, j], HN.N, mode)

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
                'corrupt_mode': mode,
                'sigma': SIGMA[d_idx],
                'p_rewire': p_rw,
                'L/L0': topo_metrics[p_rw]['L/L0'],
                'C/C0': topo_metrics[p_rw]['C/C0'],
                'final_overlap': final_overlap,
            })
            print(f"    sigma={SIGMA[d_idx]}: final_overlap={final_overlap:.4f}")

results_df = pd.DataFrame(all_records)
results_df.to_csv(os.path.join(OUT_DIR, 'asym_corrupt_results_k41.csv'), index=False)

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
fig.suptitle(
    'Localized corruption versus small-world topology',
    fontsize=14, fontweight='bold',
)

p_vals = REWIRE_LIST

for col_idx, mode in enumerate(CORRUPT_MODES):
    ax = axes[col_idx]
    mode_df = results_df[results_df['corrupt_mode'] == mode]

    l_vals = [topo_metrics[p]['L/L0'] for p in p_vals]
    c_vals = [topo_metrics[p]['C/C0'] for p in p_vals]
    ax.semilogx(p_vals, l_vals, 'b--', linewidth=1.8, alpha=0.5, label=r'$L/L_0$')
    ax.semilogx(p_vals, c_vals, 'r--', linewidth=1.8, alpha=0.5, label=r'$C/C_0$')

    for d_idx, sig_val in enumerate(SIGMA):
        sig_df = mode_df[mode_df['sigma'] == sig_val].sort_values('p_rewire')
        r_vals = sig_df['final_overlap'].tolist()
        ax.semilogx(
            p_vals, r_vals,
            color=SIGMA_COLORS[d_idx], linewidth=2.5,
            marker='s', markersize=7,
            label=rf'$\bar{{m}}_3$  ($\sigma={sig_val}$)',
        )

    ax.set_title(CORRUPT_LABELS[mode], fontsize=12)
    ax.set_xlabel(r'$p_{rewire}$')
    if col_idx == 0:
        ax.set_ylabel('Normalized metric / final target overlap')
    ax.legend(fontsize=9, loc='upper left')
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'asym_corrupt_comparison_k41.pdf'), bbox_inches='tight')
plt.close()

print("\n" + "="*60)
print("="*60)
for mode in CORRUPT_MODES:
    mode_df = results_df[results_df['corrupt_mode'] == mode]
    print(f"\n[{CORRUPT_LABELS[mode]}]")
    for sig_val in SIGMA:
        sig_df = mode_df[mode_df['sigma'] == sig_val].sort_values('p_rewire')
        r_vals = sig_df['final_overlap'].values
        p_arr = sig_df['p_rewire'].values
        peak_idx = int(np.argmax(r_vals))
        is_nonmono = (peak_idx > 0) and (peak_idx < len(r_vals) - 1)
        peak_val = r_vals[peak_idx]
        end_val = r_vals[-1]
        delta = peak_val - end_val
        status = 'nonmonotonic' if is_nonmono else 'monotonic/edge peak'
        print(f"  sigma={sig_val}: peak={peak_val:.4f} @ p={p_arr[peak_idx]:.3f}, "
              f"end={end_val:.4f}, delta={delta:+.4f} -> {status}")
