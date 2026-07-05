"""
plot_spectral_gap.py
Regenerate fig_specgap.pdf from cached CSV.
Reads results/spectral/spectral_gap_vs_prewire.csv
Outputs paper/figures/fig_specgap.pdf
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

CSV_PATH    = os.path.join('results', 'spectral', 'spectral_gap_vs_prewire.csv')
SUMMARY_CSV = os.path.join('results', 'spectral', 'spectral_summary.csv')
OUT_DIR     = os.path.join('results', 'spectral')

df = pd.read_csv(CSV_PATH)
print("Loaded gap scan:\n", df[['p_rewire', 'gap_mean', 'gap_std']].to_string(index=False))

fc_gap = None
if os.path.exists(SUMMARY_CSV):
    ds = pd.read_csv(SUMMARY_CSV)
    fc_row = ds[ds['topology'].str.contains('FC|full|Full', case=False, na=False)]
    if len(fc_row) > 0:
        fc_gap = float(fc_row.iloc[0]['gap_mean'])
        print(f"FC baseline gap = {fc_gap:.4f}")

WS_COLOR = '#0072B2'
FC_COLOR = '#2c3e50'
TRAP_COLOR = '#E69F00'

fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.9))

p_vals    = df['p_rewire'].values
means_gap = df['gap_mean'].values
stds_gap  = df['gap_std'].values

ax.axvspan(0.005, 0.30, alpha=0.12, color=TRAP_COLOR, zorder=0,
           label='_nolegend_')

ax.text(0.22, 0.96, 'low-gap\nSW zone', ha='center', va='top',
        fontsize=7, color='#9A6700', style='italic',
        transform=ax.transAxes)

mask_pos = p_vals > 0
ax.plot(p_vals[mask_pos], means_gap[mask_pos], 'o-',
        color=WS_COLOR, lw=1.8, ms=5, zorder=3)
ax.fill_between(p_vals[mask_pos],
                (means_gap - stds_gap)[mask_pos],
                (means_gap + stds_gap)[mask_pos],
                alpha=0.20, color=WS_COLOR, zorder=2)

Y_MAX = 0.42
ax.set_ylim([0, Y_MAX])

if fc_gap is not None:
    ax.annotate(f'FC baseline\n({fc_gap:.3f}, off-scale) up',
                xy=(0.98, 0.97), xycoords='axes fraction',
                fontsize=6, color=FC_COLOR, ha='right', va='top',
                style='italic')

key_pts = [
    (0.1,  0.023, 0.035, 'left',  r'$p\!=\!0.1$' + '\n' + r'$\Delta\!=\!0.012$'),
    (0.3,  0.45,  0.025, 'left',  r'$p\!=\!0.3$, $\Delta\!=\!0.041$'),
    (1.0,  0.30,  0.060, 'left',  r'$p\!=\!1$, $\Delta\!=\!0.352$'),
]
for p_key, tx, ty, ha, lbl in key_pts:
    row = df[np.isclose(df['p_rewire'], p_key)]
    if row.empty:
        continue
    px = row['p_rewire'].values[0]
    py = row['gap_mean'].values[0]
    ax.plot(px, py, 'o', color=WS_COLOR, ms=8, zorder=4,
            markeredgecolor='white', markeredgewidth=0.8)
    ax.annotate(lbl, xy=(px, py), xytext=(tx, py + ty),
                fontsize=6.5, color=WS_COLOR, ha=ha, va='bottom',
                arrowprops=dict(arrowstyle='->', color=WS_COLOR,
                                lw=0.7, shrinkA=3, shrinkB=3),
                linespacing=1.25)

ax.set_xscale('log')
ax.set_xlabel(r'Rewiring probability $p_{\rm rewire}$')
ax.set_ylabel(r'Spectral gap $\Delta = \lambda_P - \lambda_{P+1}$')
ax.grid(alpha=0.2, linewidth=0.5)
ax.tick_params(which='both', direction='in')
plt.tight_layout(pad=0.5)

out_pdf = os.path.join(OUT_DIR, 'fig_specgap.pdf')
out_png = os.path.join(OUT_DIR, 'fig_specgap.png')
plt.savefig(out_pdf, bbox_inches='tight')
plt.savefig(out_png, bbox_inches='tight', dpi=300)
shutil.copy(out_pdf, os.path.join('paper', 'figures', 'fig_specgap.pdf'))
plt.close()
print(f"Saved: {out_pdf}, copied to paper/figures/")
