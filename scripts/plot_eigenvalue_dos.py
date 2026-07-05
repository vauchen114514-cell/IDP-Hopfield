"""
plot_dos.py
Eigenvalue density-of-states (DOS) for the A-mode Hebb weight matrix
W = (1/N) M odot XiXi^T/d, three Watts-Strogatz topologies.

Output: results/spectral/fig_dos.pdf  (paper figure, Sec.4 insert)
"""

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import os
import pandas as pd

from hopfield_network import HNN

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
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'axes.spines.top': True,
    'axes.spines.right': True,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

np.random.seed(42)

DENSITY   = 0.1
N_SAMPLES = 8
P_REWIRE_LIST   = [0.0,  0.1,  1.0]
P_REWIRE_LABELS = [r'Regular ($p=0$)',
                   r'Small-world ($p=0.1$)',
                   r'Random ($p=1.0$)']
P_REWIRE_COLORS = ['#0072B2', '#E69F00', '#009E73']
P_REWIRE_STYLES = ['-', '--', ':']

OUT_DIR = os.path.join('results', 'spectral')
os.makedirs(OUT_DIR, exist_ok=True)

SUMMARY_CSV = os.path.join(OUT_DIR, 'spectral_summary.csv')
SUMMARY_GAP_LABELS = {
    0.0: 'WS p=0 (Regular)',
    0.1: 'WS p=0.1 (Small-World)',
    1.0: 'WS p=1.0 (Random)',
}

summary_gaps = {}
if os.path.exists(SUMMARY_CSV):
    summary_df = pd.read_csv(SUMMARY_CSV)
    for p_rw, topo_name in SUMMARY_GAP_LABELS.items():
        row = summary_df[summary_df['topology'] == topo_name]
        if not row.empty:
            summary_gaps[p_rw] = float(row.iloc[0]['gap_mean'])

HN = HNN('R', 0.5)
HN.net()
N, P = HN.N, HN.P
Xi = HN.mems

print(f"Network: N={N}, P={P}, d={DENSITY}, N_SAMPLES={N_SAMPLES}")

def build_mask(N, density, p_rewire, seed=42):
    k = int(N * density)
    k = k + (k % 2)
    k = max(2, min(k, N - 1))
    G = nx.watts_strogatz_graph(N, k, p=p_rewire, seed=seed)
    return nx.to_numpy_array(G)

spectra   = {}
gap_means = {}

for p_rw, label in zip(P_REWIRE_LIST, P_REWIRE_LABELS):
    all_eigs = []
    all_gaps = []
    for inst in range(N_SAMPLES):
        HN_tmp = HNN('R', 0.5)
        HN_tmp.net()
        Xi_tmp = HN_tmp.mems
        M = build_mask(N, DENSITY, p_rw, seed=inst * 17 + 3)
        W = (1.0 / N) * M * (Xi_tmp @ Xi_tmp.T) / DENSITY
        np.fill_diagonal(W, 0)
        eigs = np.linalg.eigvalsh(W)
        all_eigs.append(eigs)
        all_gaps.append(float(eigs[-P] - eigs[-(P+1)]))
    spectra[p_rw]   = all_eigs
    gap_means[p_rw] = float(np.mean(all_gaps))
    print(f"  p={p_rw}: mean Delta={gap_means[p_rw]:.4f} +/- {np.std(all_gaps):.4f}"
          f"  (top-3 eigs last instance: {all_eigs[-1][-1]:.4f}, "
          f"{all_eigs[-1][-2]:.4f}, {all_eigs[-1][-3]:.4f})")

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8), sharey=False)

all_noise_flat = np.concatenate([
    np.concatenate([eigs[:-P] for eigs in spectra[p_rw]])
    for p_rw in P_REWIRE_LIST
])
BIN_EDGES = np.linspace(all_noise_flat.min(), all_noise_flat.max(), 61)

for ax, p_rw, label, color, ls in zip(
        axes, P_REWIRE_LIST, P_REWIRE_LABELS, P_REWIRE_COLORS, P_REWIRE_STYLES):

    eigs_list = spectra[p_rw]

    counts_all = np.array([
        np.histogram(eigs[:-P], bins=BIN_EDGES, density=True)[0]
        for eigs in eigs_list
    ])
    counts      = counts_all.mean(axis=0)
    bin_centers = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])

    ax.fill_between(bin_centers, counts, alpha=0.35, color=color, step='mid')
    ax.step(bin_centers, counts, where='mid', color=color, lw=1.2, ls=ls,
            label='Noise bulk')

    signal_means = np.array([eigs[-P:] for eigs in eigs_list]).mean(axis=0)
    ymax = counts.max() * 1.15
    for ev in signal_means:
        ax.axvline(ev, color='crimson', lw=0.9, alpha=0.7)

    gap       = summary_gaps.get(p_rw, gap_means[p_rw])
    lambda_P  = signal_means[0]
    lambda_P1 = lambda_P - gap
    arrow_y   = ymax * 0.55
    ax.annotate('', xy=(lambda_P, arrow_y),
                xytext=(lambda_P1, arrow_y),
                arrowprops=dict(arrowstyle='<->', color='k', lw=1.0))
    ax.text(0.5 * (lambda_P + lambda_P1), arrow_y + ymax * 0.04,
            rf'$\langle\Delta\rangle={gap:.3f}$',
            ha='center', va='bottom', fontsize=7)

    ax.set_xlabel(r'Eigenvalue $\lambda$')
    if ax is axes[0]:
        ax.set_ylabel('DOS (a.u.)')
    ax.set_title(label, fontsize=8)

    ax.axvspan(lambda_P, signal_means[-1] * 1.05, alpha=0.08, color='crimson',
               label=r'Signal ($P$ modes)')
    ax.set_ylim(bottom=0, top=ymax)
    ax.legend(fontsize=6.5, loc='upper left')

plt.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.93, wspace=0.25)

out_pdf = os.path.join(OUT_DIR, 'fig_dos.pdf')
out_png = os.path.join(OUT_DIR, 'fig_dos.png')
fig.savefig(out_pdf, bbox_inches='tight')
fig.savefig(out_png, bbox_inches='tight', dpi=300)

import shutil
shutil.copy(out_pdf, os.path.join('paper', 'figures', 'fig_dos.pdf'))
plt.close(fig)
print(f"\nSaved: {out_pdf}")
