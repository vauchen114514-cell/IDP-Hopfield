"""
plot_topology_comparison.py
Regenerate fig_topology_compare.pdf from cached CSV.
Reads results/topology_compare/topology_compare_results.csv
Outputs paper/figures/fig_topology_compare.pdf

Improvements: visual hierarchy (thick=well-randomised, thin=low-gap SW zone),
annotations at sigma=0 for hierarchy, BA advantage callout at sigma=1.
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
    'legend.fontsize': 7.5,
    'legend.frameon': False,
    'lines.linewidth': 1.5,
    'axes.linewidth': 0.8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'axes.spines.top': True,
    'axes.spines.right': True,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

CSV_PATH = os.path.join('results', 'topology_compare', 'topology_compare_results.csv')
OUT_DIR  = os.path.join('results', 'topology_compare')

df = pd.read_csv(CSV_PATH)
print(f"Loaded {len(df)} rows from {CSV_PATH}")

STYLES = {

    'WS p=0.0 (Regular)':     ('#0072B2', 'o', '--',  1.1, 4.0, 2),
    'WS p=0.1 (Small-World)': ('#E69F00', 's', '-.',  1.1, 4.0, 2),
    'WS p=1.0 (Random)':      ('#009E73', '^', '-',   2.0, 6.0, 3),
    'BA (Scale-Free)':         ('#CC79A7', 'D', '-',   2.0, 6.0, 3),
    'k-Regular (Uniform)':     ('#56B4E9', 'v', '-',   2.0, 5.5, 3),
}
DISPLAY = {
    'WS p=0.0 (Regular)':     r'WS $p=0$',
    'WS p=0.1 (Small-World)': r'WS $p=0.1$ (SW)',
    'WS p=1.0 (Random)':      r'WS $p=1$',
    'BA (Scale-Free)':         'BA (scale-free)',
    'k-Regular (Uniform)':     'k-regular',
}

fig, ax = plt.subplots(figsize=(3.5, 2.9))

m3_at_0 = {}

topo_labels = df['topology'].unique()
for label in topo_labels:
    sub = df[df['topology'] == label].sort_values('sigma')
    sty = STYLES.get(label, ('#888888', 'o', '-', 1.5, 5, 2))
    color, marker, ls, lw, ms, zo = sty
    disp = DISPLAY.get(label, label)
    sigma = sub['sigma'].values
    m3    = sub['m3'].values
    mask  = sigma <= 2.5
    ax.plot(sigma[mask], m3[mask],
            color=color, marker=marker, linestyle=ls,
            lw=lw, ms=ms, label=disp, zorder=zo)

    row0 = sub[np.isclose(sub['sigma'], 0)]
    if not row0.empty:
        m3_at_0[label] = row0['m3'].values[0]

y_bot = m3_at_0.get('WS p=0.0 (Regular)',   0.444)
y_top = m3_at_0.get('k-Regular (Uniform)',   0.999)
ratio = y_top / y_bot if y_bot > 0 else 2.25
ax.annotate('', xy=(0, y_top), xytext=(0, y_bot),
            arrowprops=dict(arrowstyle='<->', color='gray', lw=1.0,
                            shrinkA=1, shrinkB=1), zorder=5)
ax.text(0.08, (y_bot + y_top) / 2, f'{ratio:.1f}x\nhigher', ha='left',
        va='center', fontsize=6.5, color='gray', linespacing=1.2)

y_sw = m3_at_0.get('WS p=0.1 (Small-World)', 0.838)
y_rw = y_top

y_ba1 = df[(df['topology'] == 'BA (Scale-Free)') &
           (np.isclose(df['sigma'], 1.0))]['m3']
if not y_ba1.empty:
    ax.plot(1.0, y_ba1.values[0], '*', color='#CC79A7',
            ms=11, zorder=6, markeredgewidth=0.5, markeredgecolor='white')
    ax.text(1.08, y_ba1.values[0] + 0.04, 'BA\nadvantage', ha='left',
            va='bottom', fontsize=6, color='#CC79A7', linespacing=1.15)

y_p0 = m3_at_0.get('WS p=0.0 (Regular)', 0.444)
ax.text(0.07, y_p0 - 0.04, f'{y_p0:.2f}', fontsize=6.5,
        color='#0072B2', ha='left', va='top')
ax.text(0.07, y_sw + 0.03, f'{y_sw:.2f}', fontsize=6.5,
        color='#E69F00', ha='left', va='bottom')

ax.set_xlabel(r'Noise $\sigma$')
ax.set_ylabel(r'Mean overlap $\bar{m}_3$')
ax.set_xlim([-0.15, 2.65])
ax.set_ylim([0, 1.08])
ax.legend(fontsize=7, ncol=1, loc='upper right')
ax.grid(alpha=0.2, linewidth=0.5)
ax.tick_params(which='both', direction='in')
plt.tight_layout(pad=0.5)

out_pdf = os.path.join(OUT_DIR, 'fig_topology_compare.pdf')
out_png = os.path.join(OUT_DIR, 'fig_topology_compare.png')
plt.savefig(out_pdf, bbox_inches='tight')
plt.savefig(out_png, bbox_inches='tight', dpi=300)
shutil.copy(out_pdf, os.path.join('paper', 'figures', 'fig_topology_compare.pdf'))
plt.close()
print(f"Saved: {out_pdf}, copied to paper/figures/")
