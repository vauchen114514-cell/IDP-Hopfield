

"""Run A-mode capacity sweeps for no-flip and 20% localized-corruption protocols."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd
import os

from hopfield_network import HNN
from euler_maruyama import EM

np.random.seed(42)

SIGMA_LIST    = [0.0, 0.1, 0.2, 0.3]
P_LIST        = [5, 10, 20, 30, 40, 50, 65, 80, 100, 120, 140, 160, 180, 200]
P_REWIRE_LIST = [0.0, 0.1, 0.3, 1.0]
DENSITY       = 0.1
N_TRIALS      = 20
SUCCESS_THR   = 0.90

T_INI = 0
T_END = 15
DT    = 0.01

OUT_DIR       = os.path.join('results', 'capacity_A')
M_ALPHA_C_PATH = os.path.join('results', 'capacity_nf', 'alpha_c_nf_summary.csv')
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

    u  = np.zeros(HN.N)
    em = EM(HN, T_INI, T_END, DT, 'A', 'c')
    y  = em.Eu_Ma_Test(HN, sigma, u,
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
                seed = int(abs(hash(('A_nf', sigma, p_rw, P, trial))) % (2**31))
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
                'std_overlap' : round(float(np.std(overlaps)),  4),
            })
            print(f"    P={P:3d}  alpha={P/1024:.3f}  success={success_rate:.2f}"
                  f"  overlap={np.mean(overlaps):.3f}+/-{np.std(overlaps):.3f}")

all_df = pd.DataFrame(records).sort_values(['sigma', 'p_rewire', 'P']).reset_index(drop=True)
all_df.to_csv(os.path.join(OUT_DIR, 'capacity_A_results.csv'), index=False)

def compute_alpha_c(sub_df):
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
        ac  = compute_alpha_c(sub)
        alpha_c_rows.append({'sigma': sig, 'p_rewire': p_rw, 'alpha_c': round(ac, 4)})
        print(f"  sigma={sig}  p_rewire={p_rw}: alpha_c approx {ac:.4f}")

alpha_c_df = pd.DataFrame(alpha_c_rows)
alpha_c_df.to_csv(os.path.join(OUT_DIR, 'alpha_c_A_summary.csv'), index=False)

rewire_colors = cm.viridis(np.linspace(0.1, 0.9, len(P_REWIRE_LIST)))
sigma_colors  = cm.plasma(np.linspace(0.05, 0.85, len(sigma_vals)))
markers       = ['o', 's', '^', 'D']

if os.path.exists(M_ALPHA_C_PATH):
    m_df   = pd.read_csv(M_ALPHA_C_PATH)
    m_full = pd.read_csv(os.path.join('results', 'capacity_nf', 'capacity_nf_results.csv'))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
sub0 = all_df[all_df['sigma'] == 0]
for idx, p_rw in enumerate(P_REWIRE_LIST):
    sub = sub0[sub0['p_rewire'] == p_rw].sort_values('alpha')
    ac_val = alpha_c_df[(alpha_c_df['sigma'] == 0) & (alpha_c_df['p_rewire'] == p_rw)]['alpha_c'].values
    lbl = rf'$p={p_rw}$  (alpha_c={ac_val[0]:.3f})' if len(ac_val) else rf'$p={p_rw}$'
    ax.plot(sub['alpha'], sub['success_rate'],
            color=rewire_colors[idx], marker=markers[idx],
            linewidth=2.5, markersize=7, label=lbl)
ax.axhline(0.5, color='gray', linestyle='--', lw=1)
ax.axvline(0.14, color='red', linestyle=':', lw=1.5, label='classical 0.14N')
ax.set_xlabel(r'$\alpha = P/N$', fontsize=12)
ax.set_ylabel('Success Rate', fontsize=12)
ax.set_title(f'A-Mode Capacity  (sigma=0, no flip, density={DENSITY})', fontsize=11)
ax.legend(fontsize=9); ax.set_ylim([-0.05, 1.1]); ax.grid(alpha=0.3)

ax = axes[1]
if os.path.exists(M_ALPHA_C_PATH):
    m_s0 = m_df[m_df['sigma'] == 0.0].set_index('p_rewire')['alpha_c']
    a_s0 = alpha_c_df[alpha_c_df['sigma'] == 0.0].set_index('p_rewire')['alpha_c']
    common_p = sorted(set(m_s0.index) & set(a_s0.index))
    x_pos = np.arange(len(common_p)); width = 0.35
    b1 = ax.bar(x_pos - width/2, [float(m_s0[p]) for p in common_p], width,
                label='S mode (no-flip)', color='#3498db', alpha=0.85, edgecolor='k')
    b2 = ax.bar(x_pos + width/2, [float(a_s0.get(p, 0)) for p in common_p], width,
                label='A mode (no-flip)', color='#e74c3c', alpha=0.85, edgecolor='k')
    for bar, val in zip(b1, [float(m_s0[p]) for p in common_p]):
        ax.text(bar.get_x()+bar.get_width()/2, val+0.003, f'{val:.3f}',
                ha='center', va='bottom', fontsize=9, color='#2471a3')
    for bar, val in zip(b2, [float(a_s0.get(p, 0)) for p in common_p]):
        ax.text(bar.get_x()+bar.get_width()/2, val+0.003, f'{val:.3f}',
                ha='center', va='bottom', fontsize=9, color='#c0392b')
    ax.axhline(0.14, color='gray', linestyle=':', lw=1.5, label='classical 0.14N')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'p={p}' for p in common_p], fontsize=11)
    ax.set_ylabel(r'Critical Capacity $\alpha_c$', fontsize=12)
    ax.set_title(r'A-Mode vs M-Mode  $\alpha_c$  ($\sigma=0$, same no-flip init)', fontsize=11)
    ax.legend(fontsize=10); ax.grid(alpha=0.3, axis='y')
    ax.set_ylim([0, max(float(m_s0.max()), 0.01) * 1.3])

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'capacity_A_main.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(OUT_DIR, 'capacity_A_main.png'), bbox_inches='tight', dpi=150)
plt.close()

pivot = alpha_c_df.pivot(index='sigma', columns='p_rewire', values='alpha_c')
fig, ax = plt.subplots(figsize=(7, 4))
vmax = max(pivot.values.max(), 0.01)
im = ax.imshow(pivot.values, aspect='auto', cmap='YlOrRd_r', vmin=0, vmax=vmax)
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels([str(c) for c in pivot.columns])
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels([str(s) for s in pivot.index])
ax.set_xlabel(r'$p_{rewire}$', fontsize=12); ax.set_ylabel(r'$\sigma$', fontsize=12)
ax.set_title(rf'A-Mode $\alpha_c$ - no flip, density={DENSITY}', fontsize=12)
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        ax.text(j, i, f'{pivot.values[i,j]:.3f}', ha='center', va='center', fontsize=10)
plt.colorbar(im, ax=ax, label=r'$\alpha_c$')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'alpha_c_A_heatmap.pdf'), bbox_inches='tight')
plt.close()

print("  capacity_A_results.csv / alpha_c_A_summary.csv")
print("  alpha_c_A_heatmap.pdf")

np.random.seed(42)

SIGMA_LIST    = [0.0, 0.1, 0.2, 0.3]
P_LIST        = [5, 10, 20, 30, 40, 50, 65, 80, 100, 120, 140, 160, 180, 200]
P_REWIRE_LIST = [0.0, 0.1, 0.3, 1.0]
DENSITY       = 0.15
N_TRIALS      = 20
SUCCESS_THR   = 0.90
CORRUPT_FRAC  = 0.20

T_INI = 0
T_END = 25
DT    = 0.01

OUT_DIR = os.path.join('results', 'capacity_A_c20')
os.makedirs(OUT_DIR, exist_ok=True)

M_ALPHA_C_PATH = os.path.join('results', 'capacity_nf', 'alpha_c_nf_summary.csv')

def make_corrupt20_init(mem: np.ndarray, frac: float = CORRUPT_FRAC) -> np.ndarray:
    """Helper function."""
    y0 = mem.astype(float).copy()
    n_corrupt = int(len(y0) * frac)
    y0[:n_corrupt] *= -1
    return y0

def run_single_trial(P: int, p_rw: float, sigma: float,
                     target_idx: int, seed: int) -> float:
    """Helper function."""
    np.random.seed(seed)

    HN = HNN('R', eps=0.5)
    HN.P = P
    HN.net()

    target_mem = HN.mems[:, target_idx]
    HN.y0 = make_corrupt20_init(target_mem)

    u = np.zeros(HN.N)
    em = EM(HN, T_INI, T_END, DT, 'A', 'c')
    y  = em.Eu_Ma_Test(HN, sigma, u,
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
                seed = int(abs(hash(('A', sigma, p_rw, P, trial))) % (2**31))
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
                'std_overlap' : round(float(np.std(overlaps)),  4),
            })
            print(f"    P={P:3d}  alpha={P/1024:.3f}  success={success_rate:.2f}"
                  f"  overlap={np.mean(overlaps):.3f}+/-{np.std(overlaps):.3f}")

all_df = pd.DataFrame(records).sort_values(['sigma', 'p_rewire', 'P']).reset_index(drop=True)
all_df.to_csv(os.path.join(OUT_DIR, 'capacity_A_c20_results.csv'), index=False)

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
alpha_c_df.to_csv(os.path.join(OUT_DIR, 'alpha_c_A_c20_summary.csv'), index=False)

sigma_colors  = cm.plasma(np.linspace(0.05, 0.85, len(sigma_vals)))
rewire_colors = cm.viridis(np.linspace(0.1, 0.9, len(P_REWIRE_LIST)))
markers       = ['o', 's', '^', 'D']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
for ax_idx, p_rw in enumerate(P_REWIRE_LIST):
    ax = axes[ax_idx]
    for sig_idx, sig in enumerate(sigma_vals):
        sub = all_df[(all_df['sigma'] == sig) & (all_df['p_rewire'] == p_rw)].sort_values('alpha')
        ax.plot(sub['alpha'], sub['success_rate'],
                color=sigma_colors[sig_idx], marker=markers[sig_idx % 4],
                linewidth=2, markersize=6, label=rf'$\sigma={sig}$')
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=1)
    ax.axvline(0.14, color='red', linestyle=':', linewidth=1, label='classical 0.14N')
    ax.set_title(rf'$p_{{rewire}}={p_rw}$  (A mode, density={DENSITY})', fontsize=11)
    ax.set_xlabel(r'Load $\alpha = P/N$', fontsize=11)
    ax.set_ylabel('Success Rate', fontsize=11)
    ax.legend(fontsize=9)
    ax.set_ylim([-0.05, 1.1])
    ax.grid(alpha=0.3)
plt.suptitle(f'A-Mode Capacity Curves - corrupt_20 init, density={DENSITY}', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'capacity_A_c20_per_topology.pdf'), bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(8, 5))
sub0 = all_df[all_df['sigma'] == 0]
for idx, p_rw in enumerate(P_REWIRE_LIST):
    sub = sub0[sub0['p_rewire'] == p_rw].sort_values('alpha')
    ac_val = alpha_c_df[(alpha_c_df['sigma'] == 0) & (alpha_c_df['p_rewire'] == p_rw)]['alpha_c']
    ac_str = f" (alpha_c={float(ac_val.values[0]):.3f})" if len(ac_val) else ""
    ax.plot(sub['alpha'], sub['success_rate'],
            color=rewire_colors[idx], marker=markers[idx],
            linewidth=2.5, markersize=8,
            label=rf'$p_{{rewire}}={p_rw}${ac_str}')
ax.axhline(0.5, color='gray', linestyle='--', linewidth=1)
ax.axvline(0.14, color='red', linestyle=':', linewidth=1.5, label='classical 0.14N')
ax.set_xlabel(r'Load $\alpha = P/N$', fontsize=13)
ax.set_ylabel('Success Rate', fontsize=13)
ax.set_title(rf'A-Mode Capacity vs Topology ($\sigma=0$, corrupt_20, density={DENSITY})', fontsize=12)
ax.legend(fontsize=10)
ax.set_ylim([-0.05, 1.1])
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'capacity_A_c20_sigma0.pdf'), bbox_inches='tight')
plt.close()

pivot = alpha_c_df.pivot(index='sigma', columns='p_rewire', values='alpha_c')
fig, ax = plt.subplots(figsize=(7, 4))
im = ax.imshow(pivot.values, aspect='auto', cmap='YlOrRd_r',
               vmin=0, vmax=max(pivot.values.max(), 0.01))
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels([str(c) for c in pivot.columns])
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels([str(s) for s in pivot.index])
ax.set_xlabel(r'$p_{rewire}$', fontsize=12)
ax.set_ylabel(r'$\sigma$', fontsize=12)
ax.set_title(rf'A-Mode $\alpha_c$ Heatmap - corrupt_20, density={DENSITY}', fontsize=12)
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        ax.text(j, i, f'{pivot.values[i, j]:.3f}',
                ha='center', va='center', fontsize=10,
                color='white' if pivot.values[i, j] < pivot.values.max() * 0.5 else 'black')
plt.colorbar(im, ax=ax, label=r'$\alpha_c$')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'alpha_c_A_c20_heatmap.pdf'), bbox_inches='tight')
plt.close()

if os.path.exists(M_ALPHA_C_PATH):
    m_df = pd.read_csv(M_ALPHA_C_PATH)
    m_df_s0 = m_df[m_df['sigma'] == 0.0].set_index('p_rewire')['alpha_c']
    a_df_s0 = alpha_c_df[alpha_c_df['sigma'] == 0.0].set_index('p_rewire')['alpha_c']

    common_p = sorted(set(m_df_s0.index) & set(a_df_s0.index))
    m_vals   = [float(m_df_s0[p]) for p in common_p]
    a_vals   = [float(a_df_s0[p]) if p in a_df_s0.index else 0.0 for p in common_p]

    x_pos = np.arange(len(common_p))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x_pos - width/2, m_vals, width, label='S mode (no-flip, density=0.1)',
                color='#3498db', alpha=0.85, edgecolor='k')
    b2 = ax.bar(x_pos + width/2, a_vals, width, label=f'A mode corrupt_20 (density={DENSITY})',
                color='#e74c3c', alpha=0.85, edgecolor='k')
    for bar, val in zip(b1, m_vals):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.003,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, color='#3498db')
    for bar, val in zip(b2, a_vals):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.003,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, color='#e74c3c')
    ax.axhline(0.14, color='gray', linestyle=':', lw=1.5, label='classical 0.14N')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'p={p}' for p in common_p], fontsize=11)
    ax.set_ylabel(r'Critical Capacity $\alpha_c$', fontsize=13)
    ax.set_title(r'A-Mode vs M-Mode Critical Capacity ($\sigma=0$)', fontsize=13)
    ax.legend(fontsize=10)
    ax.set_ylim([0, max(max(m_vals), max(a_vals)) * 1.25])
    ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'capacity_A_c20_vs_M_comparison.pdf'), bbox_inches='tight')
    plt.close()
else:
    pass

print("  capacity_A_c20_results.csv")
print("  alpha_c_A_c20_summary.csv")
