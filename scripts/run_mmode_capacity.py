

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd
import os

from hopfield_network import HNN
from euler_maruyama import EM

np.random.seed(42)

SIGMA_LIST    = [0, 0.1, 0.3, 0.5, 0.7]
P_LIST        = [5, 10, 20, 30, 40, 50, 65, 80, 100, 120, 140, 160, 180, 200]
P_REWIRE_LIST = [0.0, 0.1, 0.3, 1.0]
DENSITY       = 0.1
N_TRIALS      = 25
SUCCESS_THR   = 0.90
C_TARGET      = 8.0
C_OTHER       = 3.0

T_INI = 0
T_END = 15
DT    = 0.01

OUT_DIR = os.path.join('results', 'capacity_nf')
os.makedirs(OUT_DIR, exist_ok=True)

def run_single_trial(P: int, p_rw: float, sigma: float,
                     target_idx: int, seed: int) -> float:
    """Helper function."""
    np.random.seed(seed)

    HN = HNN('R', eps=0.5)
    HN.P = P
    HN.net()

    target_mem = HN.mems[:, target_idx]
    HN.y0 = target_mem.astype(float).copy()

    u = C_OTHER * HN.mems.sum(axis=1) + (C_TARGET - C_OTHER) * target_mem.astype(float)
    em = EM(HN, T_INI, T_END, DT, 'M', 'c')
    y = em.Eu_Ma_Test(HN, sigma, u,
                      p_connect=DENSITY, p_rewire=p_rw,
                      topology='small_world')

    T_steps   = y.shape[1]
    seg_start = int(T_steps * 0.9)
    z_final   = np.tanh(5 * y[:, seg_start:])
    return float(np.abs(np.mean(
        np.einsum('n,nt->t', target_mem, z_final) / HN.N
    )))

records = []

for sigma in SIGMA_LIST:
    print(f"\n{'='*55}")
    print(f"  sigma = {sigma}")
    print(f"{'='*55}")

    for p_rw in P_REWIRE_LIST:
        print(f"\n  p_rewire = {p_rw}")

        for P in P_LIST:
            success_count = 0
            overlaps = []

            for trial in range(N_TRIALS):
                seed = int(abs(hash((sigma, p_rw, P, trial))) % (2**31))
                rng_trial = np.random.RandomState(seed)
                target_idx = int(rng_trial.randint(0, P))

                try:
                    overlap = run_single_trial(P, p_rw, sigma, target_idx, seed)
                except Exception as e:
                    print(f"    [WARN] sigma={sigma} p={p_rw} P={P} t={trial}: {e}")
                    overlap = 0.0

                overlaps.append(overlap)
                if overlap > SUCCESS_THR:
                    success_count += 1

            success_rate = success_count / N_TRIALS
            records.append({
                'sigma'       : sigma,
                'p_rewire'    : p_rw,
                'P'           : P,
                'alpha'       : round(P / 1024, 4),
                'success_rate': round(success_rate, 4),
                'mean_overlap': round(float(np.mean(overlaps)), 4),
                'std_overlap' : round(float(np.std(overlaps)), 4),
            })
            print(f"    P={P:3d}  alpha={P/1024:.3f}  success={success_rate:.2f}"
                  f"  overlap={np.mean(overlaps):.3f}+/-{np.std(overlaps):.3f}")

all_df = pd.DataFrame(records).sort_values(['sigma', 'p_rewire', 'P']).reset_index(drop=True)
all_df.to_csv(os.path.join(OUT_DIR, 'capacity_nf_results.csv'), index=False)

def compute_alpha_c(sub_df: pd.DataFrame) -> float:
    alphas = sub_df['alpha'].values
    rates  = sub_df['success_rate'].values
    for i in range(len(rates) - 1):
        if rates[i] >= 0.5 >= rates[i + 1]:
            dr = rates[i + 1] - rates[i]
            if dr == 0:
                return float(alphas[i])
            return float(alphas[i] + (alphas[i+1] - alphas[i]) * (0.5 - rates[i]) / dr)
    return float(alphas[-1]) if rates[-1] > 0.5 else 0.0

alpha_c_rows = []
sigma_vals = sorted(all_df['sigma'].unique())
for sig in sigma_vals:
    for p_rw in P_REWIRE_LIST:
        sub = all_df[(all_df['sigma'] == sig) & (all_df['p_rewire'] == p_rw)].sort_values('alpha')
        if len(sub) == 0:
            continue
        ac = compute_alpha_c(sub)
        alpha_c_rows.append({'sigma': sig, 'p_rewire': p_rw, 'alpha_c': round(ac, 4)})
        print(f"  sigma={sig}  p_rewire={p_rw}: alpha_c approx {ac:.4f}")

alpha_c_df = pd.DataFrame(alpha_c_rows)
alpha_c_df.to_csv(os.path.join(OUT_DIR, 'alpha_c_nf_summary.csv'), index=False)

sigma_colors  = cm.plasma(np.linspace(0.05, 0.90, len(sigma_vals)))
rewire_colors = cm.viridis(np.linspace(0.1, 0.9, len(P_REWIRE_LIST)))
markers = ['o', 's', '^', 'D', 'v']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
for ax_idx, p_rw in enumerate(P_REWIRE_LIST):
    ax = axes[ax_idx]
    for sig_idx, sig in enumerate(sigma_vals):
        sub = all_df[(all_df['sigma'] == sig) & (all_df['p_rewire'] == p_rw)].sort_values('alpha')
        ax.plot(sub['alpha'], sub['success_rate'],
                color=sigma_colors[sig_idx], marker=markers[sig_idx],
                linewidth=2, markersize=6, label=rf'$\sigma={sig}$')
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=1)
    ax.axvline(0.14, color='red', linestyle=':', linewidth=1, label='classical 0.14N')
    ax.set_title(rf'$p_{{rewire}}={p_rw}$', fontsize=12)
    ax.set_xlabel(r'Load $\alpha = P/N$', fontsize=11)
    ax.set_ylabel('Success Rate', fontsize=11)
    ax.legend(fontsize=9)
    ax.set_ylim([-0.05, 1.1])
    ax.grid(alpha=0.3)
plt.suptitle('Capacity Curves - S mode, No Initial Flip, density=0.1', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'capacity_nf_per_topology.pdf'), bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(8, 5))
sub0 = all_df[all_df['sigma'] == 0]
for idx, p_rw in enumerate(P_REWIRE_LIST):
    sub = sub0[sub0['p_rewire'] == p_rw].sort_values('alpha')
    ax.plot(sub['alpha'], sub['success_rate'],
            color=rewire_colors[idx], marker=markers[idx],
            linewidth=2.5, markersize=8, label=rf'$p_{{rewire}}={p_rw}$')
ax.axhline(0.5, color='gray', linestyle='--', linewidth=1)
ax.axvline(0.14, color='red', linestyle=':', linewidth=1.5, label='classical 0.14N')
ax.set_xlabel(r'Load $\alpha = P/N$', fontsize=13)
ax.set_ylabel('Success Rate', fontsize=13)
ax.set_title(r'Capacity vs Topology ($\sigma=0$, no flip)', fontsize=13)
ax.legend(fontsize=10)
ax.set_ylim([-0.05, 1.1])
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'capacity_nf_sigma0.pdf'), bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(8, 5))
for idx, p_rw in enumerate(P_REWIRE_LIST):
    sub = alpha_c_df[alpha_c_df['p_rewire'] == p_rw].sort_values('sigma')
    ax.plot(sub['sigma'], sub['alpha_c'],
            color=rewire_colors[idx], marker=markers[idx],
            linewidth=2.5, markersize=9, label=rf'$p_{{rewire}}={p_rw}$')
ax.axhline(0.14, color='red', linestyle=':', linewidth=1.5, label='classical 0.14N')
ax.set_xlabel(r'Noise $\sigma$', fontsize=13)
ax.set_ylabel(r'Critical Capacity $\alpha_c$', fontsize=13)
ax.set_title('Critical Capacity vs Noise - No Initial Flip', fontsize=13)
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'alpha_c_nf_vs_sigma.pdf'), bbox_inches='tight')
plt.close()

pivot = alpha_c_df.pivot(index='sigma', columns='p_rewire', values='alpha_c')
fig, ax = plt.subplots(figsize=(7, 4))
im = ax.imshow(pivot.values, aspect='auto', cmap='YlOrRd_r',
               vmin=0, vmax=pivot.values.max())
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels([str(c) for c in pivot.columns])
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels([str(s) for s in pivot.index])
ax.set_xlabel(r'$p_{rewire}$', fontsize=12)
ax.set_ylabel(r'$\sigma$', fontsize=12)
ax.set_title(r'$\alpha_c$ Heatmap - No Initial Flip', fontsize=12)
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        ax.text(j, i, f'{pivot.values[i, j]:.3f}',
                ha='center', va='center', fontsize=10)
plt.colorbar(im, ax=ax, label=r'$\alpha_c$')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'alpha_c_nf_heatmap.pdf'), bbox_inches='tight')
plt.close()
