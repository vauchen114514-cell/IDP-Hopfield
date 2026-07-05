

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from scipy.interpolate import interp1d

from hopfield_network import HNN
from euler_maruyama import EM

np.random.seed(42)

D_BASE   = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8]
S_BASE   = [0, 1, 1.5, 2, 2.5, 3, 4]

D_NEW    = [0.22, 0.25, 0.28, 0.32]
S_NEW    = [2.2, 2.7]

D_ALL    = sorted(set(D_BASE + D_NEW))
S_ALL    = sorted(set(S_BASE + S_NEW))

P_REWIRE_LIST = [0.0, 0.1, 1.0]

N_SAMPLES = 25
C_TARGET  = 8.0
C_OTHER   = 3.0
T_END     = 30
DT        = 0.01

OUT_DIR   = os.path.join('results', 'density_noise')
SWEEP_DIR = os.path.join('results', 'density_sweep')
CACHE_CSV = os.path.join(OUT_DIR, 'density_noise_map.csv')
os.makedirs(OUT_DIR, exist_ok=True)

LABELS = {0.0: 'Regular (p=0)', 0.1: 'Small-World (p=0.1)', 1.0: 'Random (p=1.0)'}
COLORS = {0.0: '#e74c3c', 0.1: '#e67e22', 1.0: '#2ecc71'}
THRESHOLD = 0.5

def run_point(density: float, sigma: float, p_rw: float) -> float:
    HN = HNN('R', eps=0.5)
    HN.net()
    n_seg = 3

    u_proto = np.random.uniform(C_OTHER*0.8, C_OTHER*1.2,
                                 size=(HN.P, n_seg, N_SAMPLES))
    for s in range(N_SAMPLES):
        for j in range(n_seg):
            u_proto[j, j, s] = np.random.uniform(C_TARGET*0.9, C_TARGET*1.1)
            if j > 0:
                u_proto[j-1, j, s] = np.random.uniform(0.05, 0.2)

    u_tran = np.zeros((HN.N, n_seg, N_SAMPLES))
    for s in range(N_SAMPLES):
        for h in range(n_seg):
            for l in range(HN.P):
                u_tran[:, h, s] += u_proto[l, h, s] * HN.mems[:, l]

    m1_list = []
    for s in range(N_SAMPLES):
        HN.y0 = np.random.randn(HN.N)
        y = None
        for j in range(n_seg):
            if j > 0:
                HN.y0 = y[:, -1]
            em = EM(HN, 0, T_END, DT, 'M', 'c')
            y  = em.Eu_Ma_Test(HN, sigma, u_tran[:, j, s],
                               p_connect=density, p_rewire=p_rw,
                               topology='small_world')
        T_seg = y.shape[1]
        z = np.tanh(5 * y[:, int(T_seg * 0.9):])
        m1_list.append(float(np.abs(np.mean(
            np.einsum('n,nt->t', HN.mems[:, n_seg - 1], z) / HN.N))))
    return float(np.mean(m1_list))

def load_existing_point(p_rw, sigma, density):
    """Load a matching cached density-sweep point if legacy sweep files exist."""
    if not os.path.isdir(SWEEP_DIR):
        return None

    for root, _, files in os.walk(SWEEP_DIR):
        for fname in files:
            if not fname.endswith('.csv'):
                continue
            path = os.path.join(root, fname)
            try:
                df = pd.read_csv(path)
            except Exception:
                continue
            required = {'density', 'm1'}
            if not required.issubset(df.columns):
                continue
            if 'p_rewire' in df.columns:
                df = df[np.abs(df['p_rewire'] - p_rw) < 1e-6]
            if 'sigma' in df.columns:
                df = df[np.abs(df['sigma'] - sigma) < 1e-6]
            row = df[np.abs(df['density'] - density) < 1e-6]
            if len(row) > 0:
                return float(row['m1'].iloc[0])
    return None

records = []

if os.path.exists(CACHE_CSV):
    records = pd.read_csv(CACHE_CSV).to_dict('records')
    cached  = {(r['p_rewire'], r['sigma'], r['density']) for r in records}
else:
    cached = set()

for p_rw in P_REWIRE_LIST:
    for sigma in S_ALL:
        for density in D_ALL:
            key = (p_rw, sigma, density)
            if key in cached:
                continue

            m1 = load_existing_point(p_rw, sigma, density)
            if m1 is not None:
                records.append({'p_rewire': p_rw, 'sigma': sigma,
                                 'density': density, 'm1': m1})
                cached.add(key)
                continue

            m1 = run_point(density, sigma, p_rw)
            records.append({'p_rewire': p_rw, 'sigma': sigma,
                             'density': density, 'm1': round(m1, 4)})
            cached.add(key)
            print(f"m1={m1:.3f}")

df_all = pd.DataFrame(records).sort_values(
    ['p_rewire', 'sigma', 'density']).reset_index(drop=True)
df_all.to_csv(CACHE_CSV, index=False)

sigma_arr   = np.array(sorted(df_all['sigma'].unique()))
density_arr = np.array(sorted(df_all['density'].unique()))

fig, axes = plt.subplots(1, 3, figsize=(17, 6), sharey=True)
fig.patch.set_facecolor('white')

for ax_idx, p_rw in enumerate(P_REWIRE_LIST):
    ax = axes[ax_idx]
    sub = df_all[df_all['p_rewire'] == p_rw]

    M1 = np.full((len(sigma_arr), len(density_arr)), np.nan)
    for i, sig in enumerate(sigma_arr):
        for j, den in enumerate(density_arr):
            val = sub[(np.abs(sub['sigma'] - sig) < 1e-6) &
                      (np.abs(sub['density'] - den) < 1e-6)]['m1']
            if len(val) > 0:
                M1[i, j] = float(val.iloc[0])

    im = ax.pcolormesh(density_arr, sigma_arr, M1,
                       cmap='RdYlGn', vmin=0, vmax=1, shading='auto')

    try:
        CS = ax.contour(density_arr, sigma_arr, M1,
                        levels=[THRESHOLD], colors=['black'],
                        linewidths=[2.5], linestyles=['-'])
        ax.clabel(CS, fmt=f'{THRESHOLD}', fontsize=9, inline=True)
    except Exception:
        pass

    ax.set_xlabel('Connection Density $d$', fontsize=12)
    if ax_idx == 0:
        ax.set_ylabel(r'Noise $\sigma$', fontsize=12)
    ax.set_title(LABELS[p_rw], fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.3, 0.5])
    ax.set_xticklabels(['0.02', '0.05', '0.1', '0.2', '0.3', '0.5'], fontsize=8)
    ax.set_yticks(sigma_arr)
    ax.set_yticklabels([str(s) for s in sigma_arr], fontsize=8)

    for i, sig in enumerate(sigma_arr):
        for j, den in enumerate(density_arr):
            v = M1[i, j]
            if not np.isnan(v) and 0.3 <= v <= 0.7:
                ax.text(den, sig, f'{v:.2f}', ha='center', va='center',
                        fontsize=7, color='black', fontweight='bold')

plt.colorbar(im, ax=axes[-1], label=r'$\bar{m}_1$', fraction=0.04, pad=0.04)
fig.suptitle(
    r'Finite-size $(d,\,\sigma)$ retrieval map - M-mode'
    '\nBlack contour: estimated $\\bar{m}_1=0.5$ threshold',
    fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'density_noise_map_refined.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(OUT_DIR, 'density_noise_map_refined.png'), bbox_inches='tight', dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
for p_rw in P_REWIRE_LIST:
    sub = df_all[df_all['p_rewire'] == p_rw]
    d_c_list = []
    for sig in sigma_arr:
        row = sub[np.abs(sub['sigma'] - sig) < 1e-6].sort_values('density')
        dens = row['density'].values
        m1s  = row['m1'].values
        d_c  = np.nan
        for j in range(len(m1s) - 1):
            if (m1s[j] - THRESHOLD) * (m1s[j+1] - THRESHOLD) <= 0:
                dm = m1s[j+1] - m1s[j]
                if abs(dm) > 1e-6:
                    t   = (THRESHOLD - m1s[j]) / dm
                    d_c = dens[j] + t * (dens[j+1] - dens[j])
                break
        d_c_list.append(d_c)
    d_c_arr = np.array(d_c_list)
    valid   = ~np.isnan(d_c_arr)
    ax.plot(sigma_arr[valid], d_c_arr[valid], 'o-',
            color=COLORS[p_rw], lw=2.5, markersize=8, label=LABELS[p_rw])

    for k, sig in enumerate(sigma_arr[valid]):
        if sig in S_NEW and not np.isnan(d_c_arr[k if valid[k] else 0]):
            pass

ax.set_xlabel(r'Noise $\sigma$', fontsize=13)
ax.set_ylabel(r'Critical Density $d_c(\sigma)$', fontsize=13)
ax.set_title('Estimated threshold $d_c(\\sigma)$ - full range', fontsize=11)
ax.legend(fontsize=11); ax.grid(alpha=0.35); ax.set_ylim([0, 0.85])

ax = axes[1]
sigma_zoom = sigma_arr[(sigma_arr >= 1.5) & (sigma_arr <= 3.5)]
for p_rw in P_REWIRE_LIST:
    sub = df_all[df_all['p_rewire'] == p_rw]
    d_c_list = []
    for sig in sigma_zoom:
        row = sub[np.abs(sub['sigma'] - sig) < 1e-6].sort_values('density')
        dens = row['density'].values
        m1s  = row['m1'].values
        d_c  = np.nan
        for j in range(len(m1s) - 1):
            if (m1s[j] - THRESHOLD) * (m1s[j+1] - THRESHOLD) <= 0:
                dm = m1s[j+1] - m1s[j]
                if abs(dm) > 1e-6:
                    t   = (THRESHOLD - m1s[j]) / dm
                    d_c = dens[j] + t * (dens[j+1] - dens[j])
                break
        d_c_list.append(d_c)
    d_c_arr = np.array(d_c_list)
    valid   = ~np.isnan(d_c_arr)
    ax.plot(sigma_zoom[valid], d_c_arr[valid], 'o-',
            color=COLORS[p_rw], lw=2.5, markersize=9, label=LABELS[p_rw])

    for k, sig in enumerate(sigma_zoom):
        if sig in S_NEW and valid[k]:
            ax.annotate(f'{d_c_arr[k]:.3f}',
                        xy=(sig, d_c_arr[k]),
                        xytext=(5, 8), textcoords='offset points',
                        fontsize=8, color=COLORS[p_rw])

ax.set_xlabel(r'Noise $\sigma$', fontsize=13)
ax.set_ylabel(r'Critical Density $d_c(\sigma)$', fontsize=13)
ax.set_title('Estimated threshold - zoom: small-world window\n'
             r'($\sigma=1.5$~$3.5$, refined density resolution)',
             fontsize=11)
ax.legend(fontsize=11); ax.grid(alpha=0.35)
ax.set_ylim([0.10, 0.55])

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'density_noise_threshold_refined.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(OUT_DIR, 'density_noise_threshold_refined.png'), bbox_inches='tight', dpi=150)
plt.close()
