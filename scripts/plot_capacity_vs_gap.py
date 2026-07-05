"""
plot_capacity_vs_gap.py
M-mode critical load versus spectral gap for twelve WS configurations.
Outputs: results/alphac_delta/fig_alphac_delta.pdf/.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from scipy import stats
import os
import shutil

CAP_CSV = 'results/capacity_collapse/alpha_c_collapse.csv'
GAP_CSV = 'results/spectral/spectral_gap_multi_density.csv'
UNC_CSV = 'results/uncertainty/alpha_c_uncertainty.csv'
OUT_DIR = 'results/alphac_delta'
os.makedirs(OUT_DIR, exist_ok=True)

cap      = pd.read_csv(CAP_CSV)
gap_all  = pd.read_csv(GAP_CSV)
gap_orig = pd.read_csv('results/spectral/spectral_gap_vs_prewire.csv')

gap_d01  = gap_orig[gap_orig.p_rewire.isin([0.0, 0.1, 0.3, 1.0])][
               ['p_rewire', 'gap_mean', 'gap_std']].copy()
gap_d01['density'] = 0.1
gap_rest = gap_all[gap_all.density != 0.1][['density', 'p_rewire', 'gap_mean', 'gap_std']]
gap_merged = pd.concat([gap_d01, gap_rest], ignore_index=True)

df = cap.merge(gap_merged, on=['density', 'p_rewire'])
if os.path.exists(UNC_CSV):
    unc = pd.read_csv(UNC_CSV)
    df = df.merge(
        unc[['density', 'p_rewire', 'alpha_c_err_lo', 'alpha_c_err_hi']],
        on=['density', 'p_rewire'],
        how='left',
    )
else:
    df['alpha_c_err_lo'] = np.nan
    df['alpha_c_err_hi'] = np.nan

D_COLORS  = {0.05: '#E69F00', 0.10: '#0072B2', 0.20: '#009E73'}
P_MARKERS = {0.0: 'o', 0.1: 's', 0.3: '^', 1.0: 'D'}
P_LABELS  = {0.0:  r'$p_\mathrm{rw}\!=\!0$ (regular)',
             0.1:  r'$p_\mathrm{rw}\!=\!0.1$',
             0.3:  r'$p_\mathrm{rw}\!=\!0.3$',
             1.0:  r'$p_\mathrm{rw}\!=\!1$ (random)'}
D_LABELS  = {0.05: r'$d\!=\!0.05$',
             0.10: r'$d\!=\!0.10$',
             0.20: r'$d\!=\!0.20$'}

DENSITIES = [0.05, 0.10, 0.20]
P_REWIRES = [0.0, 0.1, 0.3, 1.0]

fig, ax = plt.subplots(figsize=(3.4, 3.0))

delta_fit = np.logspace(np.log10(0.008), np.log10(0.60), 200)
lndelta_fit = np.log(delta_fit)

for d in DENSITIES:
    sub   = df[df.density == d].copy().sort_values('gap_mean')
    lngap = np.log(sub['gap_mean'].values)
    ac    = sub['alpha_c'].values
    slope, intercept, r, p, _ = stats.linregress(lngap, ac)

    lo, hi = lngap.min() - 0.3, lngap.max() + 0.3
    mask = (lndelta_fit >= lo) & (lndelta_fit <= hi)
    ax.plot(delta_fit[mask],
            intercept + slope * lndelta_fit[mask],
            color=D_COLORS[d], lw=1.1, ls='--', alpha=0.6, zorder=1)

for d in DENSITIES:
    sub = df[df.density == d]
    for _, row in sub.iterrows():
        prw = row['p_rewire']
        xerr = row['gap_std'] / np.sqrt(8.0)
        ylo = row.get('alpha_c_err_lo', np.nan)
        yhi = row.get('alpha_c_err_hi', np.nan)
        yerr = None if np.isnan(ylo) or np.isnan(yhi) else np.array([[ylo], [yhi]])
        ax.errorbar(
            row['gap_mean'], row['alpha_c'],
            xerr=xerr, yerr=yerr,
            fmt=P_MARKERS[prw], color=D_COLORS[d],
            markersize=5.5, elinewidth=0.8, capsize=2.0,
            markeredgecolor='white', markeredgewidth=0.6,
            zorder=4,
        )

sub1   = df[df.density == 0.1].copy()
lngap1 = np.log(sub1['gap_mean'].values)
ac1    = sub1['alpha_c'].values
s1, i1, r1, _, _ = stats.linregress(lngap1, ac1)
annot = (rf'$\alpha_c = {i1:.3f} + {s1:.4f}\,\ln\Delta$' '\n'
         rf'$R^2={r1**2:.2f}$  [$d=0.10$]')
ax.text(0.030, 0.186, annot,
        fontsize=6.0, color=D_COLORS[0.10], ha='left', va='top',
        bbox=dict(boxstyle='round,pad=0.25', fc='white',
                  ec=D_COLORS[0.10], lw=0.7, alpha=0.90))

ax.set_xscale('log')
ax.set_xlabel(r'Spectral gap $\Delta$', fontsize=8)
ax.set_ylabel(r'$\alpha_c$  (capacity threshold)', fontsize=8)
ax.set_xlim(0.008, 0.65)
ax.set_ylim(-0.005, 0.200)
ax.tick_params(labelsize=7)

from matplotlib.ticker import LogLocator, NullFormatter
ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=[1.0, 2.0, 5.0], numticks=8))
ax.xaxis.set_minor_formatter(NullFormatter())

ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
ax.set_xticks(ticks)
ax.set_xticklabels([str(t) for t in ticks], fontsize=6.5)

ax.spines[['top', 'right']].set_visible(True)

d_handles = [
    mlines.Line2D([], [], color=D_COLORS[d], marker='o', ms=5,
                  lw=1.2, linestyle='--', label=D_LABELS[d])
    for d in DENSITIES
]
leg1 = ax.legend(handles=d_handles, title='Connectivity', fontsize=6.2,
                 title_fontsize=6.5, loc='upper left',
                 handlelength=1.8, borderpad=0.5, labelspacing=0.25,
                 framealpha=0.9)
ax.add_artist(leg1)

m_handles = [
    mlines.Line2D([], [], color='#555555', marker=P_MARKERS[p], ms=5,
                  lw=0, label=P_LABELS[p])
    for p in P_REWIRES
]
ax.legend(handles=m_handles, title='Topology', fontsize=6.2,
          title_fontsize=6.5, loc='lower right',
          handlelength=0.5, borderpad=0.5, labelspacing=0.25,
          framealpha=0.9)

fig.tight_layout(pad=0.5)

for ext in ('pdf', 'png'):
    fpath = os.path.join(OUT_DIR, f'fig_alphac_delta.{ext}')
    fig.savefig(fpath, dpi=150 if ext == 'png' else None, bbox_inches='tight')
    print(f'Saved -> {fpath}')
shutil.copy(os.path.join(OUT_DIR, 'fig_alphac_delta.pdf'),
            os.path.join('paper', 'figures', 'fig_alphac_delta.pdf'))
plt.close(fig)
print('Done.')
