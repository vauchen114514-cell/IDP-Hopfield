"""
plot_density_noise_map.py
Regenerate fig_phase.pdf from cached CSV.
Reads results/density_noise/density_noise_map.csv
Outputs paper/figures/fig_phase.pdf

Paper figure: 3-panel finite-size density-noise retrieval map,
PRE double-column width (7.0 in).
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import shutil

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'cm',
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'legend.frameon': False,
    'lines.linewidth': 1.5,
    'axes.linewidth': 0.8,
    'axes.spines.top': True,
    'axes.spines.right': True,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

CACHE_CSV = os.path.join('results', 'density_noise', 'density_noise_map.csv')
OUT_DIR   = os.path.join('results', 'density_noise')
THRESHOLD = 0.5

COLORS = {0.0: '#0072B2', 0.1: '#E69F00', 1.0: '#009E73'}
LABELS = {0.0: r'Regular ($p=0$)',
          0.1: r'Small-world ($p=0.1$)',
          1.0: r'Random ($p=1.0$)'}

P_REWIRE_LIST = [0.0, 0.1, 1.0]

df_all      = pd.read_csv(CACHE_CSV)
sigma_arr   = np.array(sorted(df_all['sigma'].unique()))
density_arr = np.array(sorted(df_all['density'].unique()))
print(f"Loaded {len(df_all)} rows | sigma: {sigma_arr} | density: {density_arr}")

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8), sharey=True)

for ax_idx, p_rw in enumerate(P_REWIRE_LIST):
    ax  = axes[ax_idx]
    sub = df_all[df_all['p_rewire'] == p_rw]

    M1 = np.full((len(sigma_arr), len(density_arr)), np.nan)
    for i, sig in enumerate(sigma_arr):
        for j, den in enumerate(density_arr):
            val = sub[(np.abs(sub['sigma']   - sig) < 1e-6) &
                      (np.abs(sub['density'] - den) < 1e-6)]['m1']
            if len(val) > 0:
                M1[i, j] = float(val.iloc[0])

    im = ax.pcolormesh(density_arr, sigma_arr, M1,
                       cmap='RdYlGn', vmin=0, vmax=1, shading='auto')

    try:
        CS = ax.contour(density_arr, sigma_arr, M1,
                        levels=[THRESHOLD], colors=[COLORS[p_rw]],
                        linewidths=[1.8], linestyles=['-'])
        ax.clabel(CS, fmt=f'{THRESHOLD}', fontsize=7.5, inline=True)
    except Exception:
        pass

    ax.text(0.76, 0.88, 'retrieval', transform=ax.transAxes,
            fontsize=7, color='white', ha='center', va='top',
            style='italic')
    ax.text(0.18, 0.10, 'failure', transform=ax.transAxes,
            fontsize=7, color='#FFCCCC', ha='center', va='bottom',
            style='italic')

    ax.set_xlabel(r'Connection density $d$')
    if ax_idx == 0:
        ax.set_ylabel(r'Noise $\sigma$')
    ax.set_title(LABELS[p_rw], fontsize=8)
    ax.set_xscale('log')
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5])
    ax.set_xticklabels(['0.02', '0.05', '0.1', '0.2', '0.5'], fontsize=7)

axes[1].plot(0.285, 2.2, 'w*', ms=9, markeredgecolor='gray',
             markeredgewidth=0.6, zorder=5)
axes[1].text(0.19, 2.35, 'candidate\ncrossing', fontsize=6, color='white',
             ha='center', va='bottom', style='italic')

cbar = plt.colorbar(im, ax=axes[-1], label=r'$\bar{m}_1$',
                    fraction=0.06, pad=0.04)
cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
cbar.ax.tick_params(labelsize=7)
plt.tight_layout(pad=0.5)

out_pdf = os.path.join(OUT_DIR, 'fig_density_noise_map.pdf')
out_png = os.path.join(OUT_DIR, 'fig_density_noise_map.png')
plt.savefig(out_pdf, bbox_inches='tight')
plt.savefig(out_png, bbox_inches='tight', dpi=300)
shutil.copy(out_pdf, os.path.join('paper', 'figures', 'fig_phase.pdf'))
plt.close()
print(f"Saved: {out_pdf}, copied to paper/figures/")

fig2, axes2 = plt.subplots(1, 2, figsize=(7.0, 3.0))

for ax2 in axes2:
    sigma_range = sigma_arr if ax2 is axes2[0] else sigma_arr[(sigma_arr >= 1.5) & (sigma_arr <= 3.5)]
    for p_rw in P_REWIRE_LIST:
        sub = df_all[df_all['p_rewire'] == p_rw]
        d_c_list = []
        for sig in sigma_range:
            row  = sub[np.abs(sub['sigma'] - sig) < 1e-6].sort_values('density')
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
        ax2.plot(sigma_range[valid], d_c_arr[valid], 'o-',
                 color=COLORS[p_rw], lw=1.5, ms=4, label=LABELS[p_rw])

    ax2.set_xlabel(r'Noise $\sigma$')
    ax2.set_ylabel(r'Critical density $d_c(\sigma)$')
    ax2.legend(fontsize=7)
    ax2.grid(alpha=0.2, linewidth=0.5)
    ax2.tick_params(which='both', direction='in')
    if ax2 is axes2[0]:
        ax2.set_ylim([0, 0.85])
    else:
        ax2.set_ylim([0.10, 0.55])

plt.tight_layout(pad=0.5)
plt.savefig(os.path.join(OUT_DIR, 'density_noise_threshold_paper.pdf'), bbox_inches='tight')
plt.close()
print(f"Saved: {os.path.join(OUT_DIR, 'density_noise_threshold_paper.pdf')}")
