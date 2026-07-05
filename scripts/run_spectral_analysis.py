

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import gaussian_kde
import networkx as nx
import pandas as pd
import os

from hopfield_network import HNN

np.random.seed(42)

N_INSTANCES = 8
DENSITY     = 0.1
DELTA       = 5

OUT_DIR = os.path.join('results', 'spectral')
os.makedirs(OUT_DIR, exist_ok=True)

TOPOLOGIES = [
    ('WS p=0\n(Regular)',      'small_world',     0.0,  '#e74c3c'),
    ('WS p=0.1\n(Small-World)','small_world',     0.1,  '#e67e22'),
    ('WS p=1.0\n(Random)',     'small_world',     1.0,  '#2ecc71'),
    ('BA\n(Scale-Free)',        'barabasi_albert', None, '#3498db'),
    ('k-Regular\n(Uniform)',   'k_regular',       None, '#9b59b6'),
]

FC_COLOR = '#2c3e50'

def build_mask(N, density, topo, p_rw, seed=0):
    k = int(N * density)
    if k % 2 != 0:
        k -= 1
    k = max(2, min(k, N - 1))
    if topo == 'small_world':
        G = nx.watts_strogatz_graph(N, k, p=p_rw, seed=seed)
    elif topo == 'barabasi_albert':
        m = max(1, round(N * density / 2))
        G = nx.barabasi_albert_graph(N, m, seed=seed)
    elif topo == 'k_regular':
        G = nx.random_regular_graph(k, N, seed=seed)
    else:
        raise ValueError(f"Unknown topology: {topo}")
    return nx.to_numpy_array(G)

def hebb_weight(HN, M, density):
    """Helper function."""
    W = (1.0 / HN.N) * np.multiply(M, HN.mems @ HN.mems.T) / density
    np.fill_diagonal(W, 0)
    return W

def wigner_semicircle(x, R):
    """Helper function."""
    mask = np.abs(x) <= R
    rho = np.zeros_like(x)
    rho[mask] = (2 / (np.pi * R**2)) * np.sqrt(R**2 - x[mask]**2)
    return rho

HN = HNN('R', 0.5)
HN.net()
P = HN.P
N = HN.N
print(f"N={N}, P={P}, density={DENSITY}, kapprox{int(N*DENSITY)}")

R_wigner = 2 * np.sqrt(P / N)

eigvals_fc_all = []
for inst in range(N_INSTANCES):

    HN_tmp = HNN('R', 0.5)
    HN_tmp.net()
    Xi = HN_tmp.mems
    W_fc = (1.0 / N) * (Xi @ Xi.T)
    np.fill_diagonal(W_fc, 0)
    eigvals_fc_all.append(np.linalg.eigvalsh(W_fc))
eigvals_fc = np.concatenate(eigvals_fc_all)

results = {}
summary_rows = []

for label, topo, p_rw, color in TOPOLOGIES:
    print(f"\n{'='*50}")
    print(f"  {label.replace(chr(10), ' ')}")

    eigvals_all, top_P_all, noise_all = [], [], []

    for inst in range(N_INSTANCES):

        HN_tmp = HNN('R', 0.5)
        HN_tmp.net()
        M = build_mask(N, DENSITY, topo, p_rw, seed=inst * 100)
        W = hebb_weight(HN_tmp, M, DENSITY)

        eigs = np.linalg.eigvalsh(W)
        eigvals_all.append(eigs)
        top_P_all.extend(eigs[-P:].tolist())
        noise_all.extend(eigs[:-P].tolist())

    eigvals_concat = np.concatenate(eigvals_all)
    top_P_arr      = np.array(top_P_all)
    noise_arr      = np.array(noise_all)

    gaps = [eigvals_all[i][-P] - eigvals_all[i][-(P+1)] for i in range(N_INSTANCES)]
    mean_gap  = float(np.mean(gaps))
    std_gap   = float(np.std(gaps))

    signal_mean = float(np.mean(top_P_arr))
    noise_std   = float(np.std(noise_arr))
    snr_spec    = signal_mean / noise_std if noise_std > 0 else float('inf')

    noise_width = float(np.percentile(noise_arr, 99) - np.percentile(noise_arr, 1))

    results[label] = {
        'eigvals': eigvals_concat,
        'top_P': top_P_arr,
        'noise': noise_arr,
        'color': color,
        'gap_mean': mean_gap,
        'gap_std':  std_gap,
        'snr': snr_spec,
        'signal_mean': signal_mean,
        'noise_width': noise_width,
    }
    summary_rows.append({
        'topology': label.replace('\n', ' '),
        'gap_mean': round(mean_gap, 5),
        'gap_std':  round(std_gap,  5),
        'snr_spec': round(snr_spec, 3),
        'signal_mean': round(signal_mean, 4),
        'noise_std':   round(noise_std, 4),
        'noise_width': round(noise_width, 4),
    })

fc_all_eigs = eigvals_fc.reshape(N_INSTANCES, N)
fc_gaps   = [fc_all_eigs[i, -P] - fc_all_eigs[i, -(P+1)] for i in range(N_INSTANCES)]
fc_top_P  = fc_all_eigs[:, -P:].ravel()
fc_noise  = fc_all_eigs[:, :-P].ravel()
fc_gap    = float(np.mean(fc_gaps))
fc_snr    = float(np.mean(fc_top_P)) / float(np.std(fc_noise))
summary_rows.insert(0, {
    'topology': 'Full Connected (baseline)',
    'gap_mean': round(fc_gap, 5),
    'gap_std':  round(float(np.std(fc_gaps)), 5),
    'snr_spec': round(fc_snr, 3),
    'signal_mean': round(float(np.mean(fc_top_P)), 4),
    'noise_std':   round(float(np.std(fc_noise)), 4),
    'noise_width': round(float(np.percentile(fc_noise,99)-np.percentile(fc_noise,1)), 4),
})

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv(os.path.join(OUT_DIR, 'spectral_summary.csv'), index=False)

fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=False)
axes_flat = axes.ravel()

x_wig = np.linspace(-R_wigner * 1.8, R_wigner * 1.8, 400)
rho_wig = wigner_semicircle(x_wig, R_wigner)

for idx, (label, topo, p_rw, color) in enumerate(TOPOLOGIES):
    ax = axes_flat[idx]
    data = results[label]
    ev = data['eigvals']

    ev_clip = np.clip(ev, np.percentile(ev, 0.5), np.percentile(ev, 99.5))
    kde = gaussian_kde(ev_clip, bw_method=0.04)
    x_plot = np.linspace(ev_clip.min() - 0.05, ev_clip.max() + 0.05, 600)
    ax.fill_between(x_plot, kde(x_plot), alpha=0.35, color=color)
    ax.plot(x_plot, kde(x_plot), color=color, lw=2)

    ax.plot(x_wig, rho_wig, 'k--', lw=1.5, alpha=0.7, label=f'Wigner R={R_wigner:.3f}')

    noise_upper = float(np.percentile(data['noise'], 99))
    ax.axvline(noise_upper, color='gray', lw=1, linestyle=':', alpha=0.8)

    ax.set_title(f"{label.replace(chr(10), ' ')}\nDelta={data['gap_mean']:.4f}  SNR={data['snr']:.1f}",
                 fontsize=10)
    ax.set_xlabel(r'Eigenvalue $\lambda$', fontsize=9)
    ax.set_ylabel('Density', fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

ax = axes_flat[5]
ev_fc = eigvals_fc
ev_fc_clip = np.clip(ev_fc, np.percentile(ev_fc, 0.5), np.percentile(ev_fc, 99.5))
kde_fc = gaussian_kde(ev_fc_clip, bw_method=0.04)
x_fc = np.linspace(ev_fc_clip.min() - 0.05, ev_fc_clip.max() + 0.05, 600)
ax.fill_between(x_fc, kde_fc(x_fc), alpha=0.35, color=FC_COLOR)
ax.plot(x_fc, kde_fc(x_fc), color=FC_COLOR, lw=2)
ax.plot(x_wig, rho_wig, 'k--', lw=1.5, alpha=0.7, label=f'Wigner R={R_wigner:.3f}')
ax.set_title(f"Full Connected (baseline)\nDelta={fc_gap:.4f}  SNR={fc_snr:.1f}", fontsize=10)
ax.set_xlabel(r'Eigenvalue $\lambda$', fontsize=9)
ax.set_ylabel('Density', fontsize=9)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

fig.suptitle(
    'Eigenvalue Spectrum of Hebb Weight Matrix - Topology Comparison\n'
    f'(N={N}, P={P}, density={DENSITY}, averaged over {N_INSTANCES} instances)\n'
    'Dashed: Wigner semi-circle (full-connectivity noise floor)',
    fontsize=11
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'spectral_density.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(OUT_DIR, 'spectral_density.png'), bbox_inches='tight', dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(11, 5))

all_labels  = ['FC\n(baseline)'] + [l for l, *_ in TOPOLOGIES]
all_colors  = [FC_COLOR] + [c for _, _, _, c in TOPOLOGIES]
all_top_P   = [fc_top_P] + [results[l]['top_P'] for l, *_ in TOPOLOGIES]

parts = ax.violinplot(all_top_P, positions=range(len(all_labels)),
                      showmeans=True, showmedians=True, showextrema=True)
for i, (pc, col) in enumerate(zip(parts['bodies'], all_colors)):
    pc.set_facecolor(col)
    pc.set_alpha(0.65)
for partname in ('cbars', 'cmins', 'cmaxes', 'cmeans', 'cmedians'):
    if partname in parts:
        parts[partname].set_edgecolor('black')
        parts[partname].set_linewidth(1.2)

ax.axhline(1.0, color='red', linestyle='--', lw=1.5, alpha=0.6,
           label='Ideal signal lambda = 1')
ax.set_xticks(range(len(all_labels)))
ax.set_xticklabels(all_labels, fontsize=9)
ax.set_ylabel(r'Top-$P$ Eigenvalues $\lambda_{N-P:N}$', fontsize=11)
ax.set_title(
    f'Signal Eigenvalue Distribution (Top {P} Eigenvalues)\n'
    f'N={N}, density={DENSITY} - Ideal signal at lambda=1',
    fontsize=11
)
ax.legend(fontsize=10)
ax.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'spectral_top_eigs.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(OUT_DIR, 'spectral_top_eigs.png'), bbox_inches='tight', dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

bar_labels_gap = ['FC'] + [l.replace('\n', '\n') for l, *_ in TOPOLOGIES]
bar_colors_gap = [FC_COLOR] + [c for _, _, _, c in TOPOLOGIES]
gap_means      = [fc_gap] + [results[l]['gap_mean'] for l, *_ in TOPOLOGIES]
gap_stds       = [float(np.std(fc_gaps))] + [results[l]['gap_std'] for l, *_ in TOPOLOGIES]

bar_labels_snr = [l.replace('\n', '\n') for l, *_ in TOPOLOGIES]
bar_colors_snr = [c for _, _, _, c in TOPOLOGIES]
snr_vals       = [results[l]['snr'] for l, *_ in TOPOLOGIES]

x_pos_gap = np.arange(len(bar_labels_gap))
x_pos_snr = np.arange(len(bar_labels_snr))

ax = axes[0]
bars = ax.bar(x_pos_gap, gap_means, color=bar_colors_gap, alpha=0.8, edgecolor='k', linewidth=0.8)
ax.errorbar(x_pos_gap, gap_means, yerr=gap_stds, fmt='none', color='black', capsize=5, lw=1.5)
for bar, val in zip(bars, gap_means):
    ax.text(bar.get_x() + bar.get_width() / 2, val + max(gap_stds) * 0.3,
            f'{val:.4f}', ha='center', va='bottom', fontsize=8.5)
ax.set_xticks(x_pos_gap)
ax.set_xticklabels(bar_labels_gap, fontsize=9)
ax.set_ylabel(r'Spectral Gap  $\Delta = \lambda_P - \lambda_{P+1}$', fontsize=11)
ax.set_title('Spectral Gap by Topology\n(signal-noise separation)', fontsize=11)
ax.grid(alpha=0.3, axis='y')

ax = axes[1]
bars2 = ax.bar(x_pos_snr, snr_vals, color=bar_colors_snr, alpha=0.8, edgecolor='k', linewidth=0.8)
for bar, val in zip(bars2, snr_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, val * 1.05,
            f'{val:.2f}', ha='center', va='bottom', fontsize=8.5)
ax.set_xticks(x_pos_snr)
ax.set_xticklabels(bar_labels_snr, fontsize=9)
ax.set_ylabel(r'Spectral SNR = $\bar{\lambda}_{\rm signal}$ / $\sigma_{\rm noise}$', fontsize=11)
ax.set_title('Spectral SNR by Topology\n(sparse topologies only; FC SNR $\\approx 10^{16}$ omitted)',
             fontsize=11)
ax.grid(alpha=0.3, axis='y')

fig.suptitle(f'Spectral Metrics - N={N}, P={P}, density={DENSITY}', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'spectral_gap_snr.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(OUT_DIR, 'spectral_gap_snr.png'), bbox_inches='tight', dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(10, 5))

x_wig2 = np.linspace(-R_wigner * 2, R_wigner * 2, 500)
rho_wig2 = wigner_semicircle(x_wig2, R_wigner)
ax.plot(x_wig2, rho_wig2, 'k-', lw=3, label=f'Wigner semi-circle\n(FC limit, R={R_wigner:.3f})', zorder=10)

for label, topo, p_rw, color in TOPOLOGIES:
    noise = results[label]['noise']

    noise_clip = noise[np.abs(noise) < R_wigner * 4]
    kde = gaussian_kde(noise_clip, bw_method=0.08)
    x_n = np.linspace(noise_clip.min(), noise_clip.max(), 400)
    lbl = label.replace('\n', ' ')
    ax.plot(x_n, kde(x_n), color=color, lw=2, alpha=0.85, label=lbl)

ax.axvline(0, color='gray', lw=0.8, alpha=0.5)
ax.set_xlim(-R_wigner * 3.5, R_wigner * 3.5)
ax.set_xlabel(r'Eigenvalue $\lambda$ (noise subspace only)', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title(
    f'Noise Eigenvalue Distribution vs Wigner Semi-Circle\n'
    f'(N-P={N-P} noise eigenvalues per instance, N={N}, density={DENSITY})',
    fontsize=11
)
ax.legend(fontsize=9, ncol=2)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'spectral_noise_vs_wigner.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(OUT_DIR, 'spectral_noise_vs_wigner.png'), bbox_inches='tight', dpi=150)
plt.close()

P_REWIRE_SCAN = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
gap_scan, snr_scan = [], []

for p_rw in P_REWIRE_SCAN:
    gaps_pw, snrs_pw = [], []
    for inst in range(N_INSTANCES):
        HN_tmp = HNN('R', 0.5)
        HN_tmp.net()
        k_ws = int(N * DENSITY)
        if k_ws % 2 != 0:
            k_ws -= 1
        G = nx.watts_strogatz_graph(N, k_ws, p=p_rw, seed=inst * 100)
        M = nx.to_numpy_array(G)
        W = hebb_weight(HN_tmp, M, DENSITY)
        eigs = np.linalg.eigvalsh(W)
        gaps_pw.append(eigs[-P] - eigs[-(P+1)])
        snrs_pw.append(np.mean(eigs[-P:]) / (np.std(eigs[:-P]) + 1e-12))
    gap_scan.append({'p_rewire': p_rw,
                     'gap_mean': float(np.mean(gaps_pw)),
                     'gap_std':  float(np.std(gaps_pw)),
                     'snr_mean': float(np.mean(snrs_pw)),
                     'snr_std':  float(np.std(snrs_pw))})
    print(f"  p={p_rw:.2f}: Delta={gap_scan[-1]['gap_mean']:.4f}, SNR={gap_scan[-1]['snr_mean']:.2f}")

df_scan = pd.DataFrame(gap_scan)
df_scan.to_csv(os.path.join(OUT_DIR, 'spectral_gap_vs_prewire.csv'), index=False)

fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.9))
p_vals = df_scan['p_rewire'].values

WS_COLOR = '#0072B2'
means_gap = df_scan['gap_mean'].values
stds_gap  = df_scan['gap_std'].values
ax.plot(p_vals, means_gap, 'o-', color=WS_COLOR, lw=1.8, markersize=5,
        label='WS small-world')
ax.fill_between(p_vals, means_gap - stds_gap, means_gap + stds_gap,
                alpha=0.20, color=WS_COLOR)
ax.axhline(fc_gap, color=FC_COLOR, linestyle='--', lw=1.2, alpha=0.8,
           label=f'FC baseline ({fc_gap:.3f})')
ax.set_xscale('log')
ax.set_xlabel(r'Rewiring probability $p_{\rm rewire}$')
ax.set_ylabel(r'Spectral gap $\Delta = \lambda_P - \lambda_{P+1}$')
ax.legend(fontsize=7)
ax.grid(alpha=0.2, linewidth=0.5)
ax.tick_params(which='both', direction='in')
plt.tight_layout(pad=0.5)

import shutil as _shutil
plt.savefig(os.path.join(OUT_DIR, 'spectral_gap_vs_prewire.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(OUT_DIR, 'spectral_gap_vs_prewire.png'), bbox_inches='tight', dpi=300)
_shutil.copy(os.path.join(OUT_DIR, 'spectral_gap_vs_prewire.pdf'),
             os.path.join('paper', 'figures', 'fig_specgap.pdf'))
plt.close()

print("\n" + "=" * 60)
print("=" * 60)
print(df_summary.to_string(index=False))
