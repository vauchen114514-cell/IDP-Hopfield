

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import networkx as nx
import pandas as pd
import os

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
    'legend.handlelength': 1.5,
    'lines.linewidth': 1.5,
    'lines.markersize': 5,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.minor.width': 0.5,
    'ytick.minor.width': 0.5,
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
DELTA = 5

DENSITY_FOCUS = 0.05

DENSITY_LIST = [0.02, 0.05, 0.1, 0.2, 0.5]

P_REWIRE_LIST   = [0.0,        0.1,                   1.0]
P_REWIRE_LABELS = [r'Regular ($p=0$)',
                   r'Small-world ($p=0.1$)',
                   r'Random ($p=1.0$)']
P_REWIRE_COLORS = ['#0072B2', '#E69F00', '#009E73']
P_REWIRE_STYLES = ['-',       '--',       ':']

N_GRID  = 60
A_RANGE = np.linspace(-2.0, 2.0, N_GRID)
B_RANGE = np.linspace(-1.5, 1.5, N_GRID)
AA, BB  = np.meshgrid(A_RANGE, B_RANGE)

OUT_DIR = os.path.join('results', 'energy_landscape')
os.makedirs(OUT_DIR, exist_ok=True)

def build_mask(N, density, p_rewire):
    """Build a Watts-Strogatz adjacency mask matrix (0/1)."""
    k = int(N * density)
    if k % 2 != 0:
        k += 1
    k = max(2, min(k, N - 1))
    G = nx.watts_strogatz_graph(N, k, p=p_rewire, seed=42)
    return nx.to_numpy_array(G), k

def build_W_M(HN, M, u):
    """Build M-mode dynamic weight matrix given fixed external input u."""
    Dalph = (1 / HN.N) * np.diagflat(np.dot(HN.mems.T, u))
    W = (1 / HN.N) * np.multiply(M, HN.mems @ Dalph @ HN.mems.T)
    np.fill_diagonal(W, 0)
    return W

def cohen_grossberg_energy(y_flat, W, delta=DELTA):
    """
    Batched Cohen-Grossberg energy computation.

    Parameters
    ----------
    y_flat : (n_points, N)  -- batch of state vectors
    W      : (N, N)         -- weight matrix

    Returns
    -------
    E : (n_points,)         -- energy at each state
    """
    z    = np.tanh(delta * y_flat)
    Wz   = z @ W
    quad = -0.5 * np.sum(z * Wz, axis=1)
    scalar = np.sum(
        y_flat * z - (1 / delta) * np.log(np.cosh(delta * y_flat)),
        axis=1
    )
    return quad + scalar

def compute_energy_2d(AA, BB, xi1, xi2, W):
    """Compute energy on an (a, b) grid; returns array of shape AA.shape."""
    n_pts  = AA.size
    y_flat = (AA.ravel()[:, None] * xi1[None, :]
            + BB.ravel()[:, None] * xi2[None, :])
    E = cohen_grossberg_energy(y_flat, W)
    return E.reshape(AA.shape)

def compute_energy_1d(a_range, xi, W):
    """1D energy cross-section along a single memory direction."""
    y_flat = a_range[:, None] * xi[None, :]
    return cohen_grossberg_energy(y_flat, W)

def fixed_point_from_target(W, xi_target, tol=1e-11, max_iter=20000):
    """Find the deterministic fixed point reached from the target direction."""
    y = 0.5 * xi_target.astype(float)
    for it in range(max_iter):
        y_next = W @ np.tanh(DELTA * y)
        if np.max(np.abs(y_next - y)) < tol:
            return y_next, True, it + 1
        y = 0.5 * y + 0.5 * y_next
    return y, False, max_iter

def a_to_m(a, delta=DELTA):
    """Map amplitude a to memory overlap m = tanh(delta * a)."""
    return np.tanh(delta * a)

HN = HNN('R', 0.5)
HN.net()

xi1 = HN.mems[:, 0]
xi2 = HN.mems[:, 1]

U_TARGET     = 8.0
U_DISTRACTOR = 3.0
u = U_TARGET * xi1.copy()
for mu in range(1, HN.P):
    u += U_DISTRACTOR * HN.mems[:, mu]

print(f"Network: N={HN.N}, P={HN.P}")
print(f"External input: target={U_TARGET}, distractor={U_DISTRACTOR}\n")

print(f"=== Fig 1: 2D energy landscape (density={DENSITY_FOCUS}) ===")

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)

for idx, (p_rw, label, color) in enumerate(
    zip(P_REWIRE_LIST, P_REWIRE_LABELS, P_REWIRE_COLORS)
):
    M, k = build_mask(HN.N, DENSITY_FOCUS, p_rw)
    W    = build_W_M(HN, M, u)

    print(f"  Computing {label} (k={k})...")
    E_grid = compute_energy_2d(AA, BB, xi1, xi2, W)

    vmin = np.percentile(E_grid, 5)
    vmax = np.percentile(E_grid, 95)

    ax = axes[idx]
    cf = ax.contourf(a_to_m(AA), a_to_m(BB), E_grid,
                     levels=25, cmap='RdYlBu_r', vmin=vmin, vmax=vmax)
    ax.contour(a_to_m(AA), a_to_m(BB), E_grid,
               levels=15, colors='k', linewidths=0.3, alpha=0.3)

    ax.scatter([ 1], [0], s=60, c='gold',  marker='*', zorder=6,
               label=r'$\xi^1$ attractor')
    ax.scatter([-1], [0], s=40, c='white', marker='*', zorder=6)
    ax.scatter([ 0], [1], s=25, c='white', marker='^', zorder=6)
    ax.scatter([ 0],[-1], s=25, c='white', marker='v', zorder=6)
    ax.axhline(0, color='white', ls='--', lw=0.6, alpha=0.5)
    ax.axvline(0, color='white', ls='--', lw=0.6, alpha=0.5)

    plt.colorbar(cf, ax=ax, label=r'$E(\mathbf{y})$')
    ax.set_xlabel(r'$m_1 = \tanh(5a)$')
    if idx == 0:
        ax.set_ylabel(r'$m_2 = \tanh(5b)$')
    ax.set_title(label + '  (k\u2248' + str(k) + ')')
    ax.legend(fontsize=7, loc='upper left', handlelength=1.0)

plt.tight_layout(pad=0.5)
fig.savefig(os.path.join(OUT_DIR, 'energy_2d_landscape.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(OUT_DIR, 'energy_2d_landscape.png'), bbox_inches='tight', dpi=300)
plt.close(fig)
print("  -> energy_2d_landscape.pdf saved\n")

print(f"=== Fig 2: 1D cross-sections (density={DENSITY_FOCUS}) ===")

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))

B_FIXED_LIST   = [0.0, 0.5]
B_FIXED_LABELS = [r'$b=0$ (pure target)',
                  rf'$b=0.5$  ($m_2\approx{a_to_m(0.5):.2f}$)']

for ax, b_fixed, b_label in zip(axes, B_FIXED_LIST, B_FIXED_LABELS):
    for p_rw, label, color, ls in zip(P_REWIRE_LIST, P_REWIRE_LABELS,
                                       P_REWIRE_COLORS, P_REWIRE_STYLES):
        M, k = build_mask(HN.N, DENSITY_FOCUS, p_rw)
        W    = build_W_M(HN, M, u)

        y_flat = (A_RANGE[:, None] * xi1[None, :]
                + b_fixed          * xi2[None, :])
        E_1d = cohen_grossberg_energy(y_flat, W)
        mid  = len(A_RANGE) // 2
        E_1d = E_1d - E_1d[mid]

        ax.plot(a_to_m(A_RANGE), E_1d, color=color, lw=1.8, ls=ls,
                label=label + '  (k\u2248' + str(k) + ')')

    ax.axvline(0, color='#888888', ls='--', lw=0.8, alpha=0.7)
    ax.axhline(0, color='#888888', ls=':', lw=0.6, alpha=0.5)
    ax.fill_between([-1.05, -0.95], [-5, 5], alpha=0.07, color='gold')
    ax.fill_between([ 0.95,  1.05], [-5, 5], alpha=0.07, color='gold')
    ax.set_xlabel(r'$m_1 = \tanh(5a)$')
    ax.set_ylabel(r'$\Delta E$ (relative to $a=0$)')
    ax.set_title(b_label)
    ax.legend(fontsize=7)
    ax.set_xlim([-1.05, 1.05])
    ax.grid(alpha=0.2, linewidth=0.5)

plt.tight_layout(pad=0.5)
fig.savefig(os.path.join(OUT_DIR, 'energy_1d_sections.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(OUT_DIR, 'energy_1d_sections.png'), bbox_inches='tight', dpi=300)
plt.close(fig)
print("  -> energy_1d_sections.pdf saved\n")

print("=== Fig 3: Well depth vs density ===")

records = []
for density_val in DENSITY_LIST:
    for p_rw, label in zip(P_REWIRE_LIST, P_REWIRE_LABELS):
        try:
            M, k = build_mask(HN.N, density_val, p_rw)
        except Exception as e:
            print(f"  Skipping density={density_val}, p={p_rw}: {e}")
            continue
        W = build_W_M(HN, M, u)

        y_star, converged, n_iter = fixed_point_from_target(W, xi1)
        z_star = np.tanh(DELTA * y_star)
        m1_star = float(np.dot(z_star, xi1) / HN.N)
        m2_star = float(np.dot(z_star, xi2) / HN.N)
        target_exists = (m1_star > 0.5)

        E_origin = cohen_grossberg_energy(np.zeros((1, HN.N)), W)[0]
        if target_exists:
            E_star = cohen_grossberg_energy(y_star[None, :], W)[0]
            well_depth = E_origin - E_star
        else:
            E_star = E_origin
            well_depth = 0.0

        y_path  = A_RANGE[:, None] * xi1[None, :]
        E_path  = cohen_grossberg_energy(y_path, W) - E_origin
        barrier = max(0.0, E_path.max())

        records.append({
            'density': density_val, 'p_rewire': p_rw, 'label': label,
            'k': k, 'well_depth': well_depth, 'barrier': barrier,
            'target_exists': target_exists, 'm1_star': m1_star,
            'm2_star': m2_star, 'converged': converged, 'iterations': n_iter
        })
        print(f"  d={density_val}, p={p_rw}: well={well_depth:.4f}, "
              f"m1*={m1_star:.4f}, target={target_exists}, barrier={barrier:.4f}")

df = pd.DataFrame(records)
df.to_csv(os.path.join(OUT_DIR, 'well_depth_data.csv'), index=False)

import shutil

X_TICKS       = [0.02, 0.05, 0.1, 0.2, 0.5]
X_TICK_LABELS = ['0.02', '0.05', '0.1', '0.2', '0.5']

def style_ax(ax, ticks=None, labels=None):
    t = ticks  if ticks  is not None else X_TICKS
    l = labels if labels is not None else X_TICK_LABELS
    ax.set_xscale('log'); ax.set_xticks(t); ax.set_xticklabels(l)
    ax.tick_params(which='both', direction='in')
    ax.tick_params(which='minor', length=0)
    ax.set_xlim(0.015, 0.65); ax.grid(alpha=0.2, linewidth=0.5)

D_C = 0.024

print("  Pre-computing 2D grids for contour panel (b)...")
E_grids_2d = {}
for p_rw in P_REWIRE_LIST:
    M_2d, _ = build_mask(HN.N, DENSITY_FOCUS, p_rw)
    W_2d    = build_W_M(HN, M_2d, u)
    E_grids_2d[p_rw] = compute_energy_2d(AA, BB, xi1, xi2, W_2d)
    y_star_2d, _, _ = fixed_point_from_target(W_2d, xi1)
    z_star_2d = np.tanh(DELTA * y_star_2d)
    E_grids_2d[(p_rw, 'm1_star')] = float(np.dot(z_star_2d, xi1) / HN.N)
    E_grids_2d[(p_rw, 'm2_star')] = float(np.dot(z_star_2d, xi2) / HN.N)
M1_grid = a_to_m(AA)
M2_grid = a_to_m(BB)

def draw_panel_a(ax):
    density_vals = sorted(df['density'].unique())
    wd_mean = [df[df['density'] == d]['well_depth'].mean() for d in density_vals]
    wd_min  = [df[df['density'] == d]['well_depth'].min()  for d in density_vals]
    wd_max  = [df[df['density'] == d]['well_depth'].max()  for d in density_vals]

    ax.fill_between(density_vals, wd_min, wd_max,
                    alpha=0.35, color='#56B4E9', zorder=0,
                    label='Range (3 topologies)')
    ax.plot(density_vals, wd_mean,
            color='#0072B2', lw=1.2, marker='o', ms=3.5,
            markerfacecolor='white', markeredgewidth=0.9, zorder=3,
            label='Mean well depth')

    ax.set_ylim(-120, 2100)
    ax.axhline(0, color='#555555', ls=':', lw=1.0, alpha=0.8, zorder=1)
    ax.annotate('no target well',
                xy=(0.02, 0), xycoords='data',
                xytext=(0.028, 210), textcoords='data',
                fontsize=6.5, color='#555555',
                arrowprops=dict(arrowstyle='->', lw=0.6, color='#555555',
                                shrinkA=2, shrinkB=2))
    ax.text(0.97, 0.97, r'CV$\,<0.8\%$' + '\n' + r'for $d\geq0.05$',
            fontsize=7, color='#333333',
            ha='right', va='top', transform=ax.transAxes,
            bbox=dict(boxstyle='round,pad=0.22', fc='white',
                      ec='#bbbbbb', lw=0.6, alpha=0.9))
    ax.set_xlabel(r'Connection density $d$', labelpad=4)
    ax.set_ylabel(r'Well depth $E(\mathbf{0})-E(\mathbf{y}^*)$')
    ax.set_title('(a)', loc='left', pad=4)
    ax.legend(fontsize=6.8, loc='upper left')
    style_ax(ax)

fig_A = plt.figure(figsize=(7.2, 3.0))
gs_A  = gridspec.GridSpec(1, 2, figure=fig_A, wspace=0.46, right=0.97, bottom=0.14)
ax1_A = fig_A.add_subplot(gs_A[0, 0])
ax2_A = fig_A.add_subplot(gs_A[0, 1])

draw_panel_a(ax1_A)

E_rep  = E_grids_2d[0.1]
vmin_A = np.percentile(E_rep, 5)
vmax_A = np.percentile(E_rep, 95)
cf_A   = ax2_A.contourf(M1_grid, M2_grid, E_rep,
                         levels=22, cmap='RdYlBu_r', vmin=vmin_A, vmax=vmax_A)
ax2_A.contour(M1_grid, M2_grid, E_rep,
              levels=12, colors='k', linewidths=0.3, alpha=0.25)
ax2_A.scatter([1], [0], s=70, c='gold', marker='*', zorder=6,
              label=r'$\xi^1$ attractor')
ax2_A.axhline(0, color='white', ls='--', lw=0.6, alpha=0.5)
ax2_A.axvline(0, color='white', ls='--', lw=0.6, alpha=0.5)

cax_A = ax2_A.inset_axes([0.77, 0.05, 0.04, 0.42])
fig_A.colorbar(cf_A, cax=cax_A, label=r'$E$')
cax_A.yaxis.set_label_position('left')
cax_A.yaxis.tick_left()
cax_A.tick_params(labelsize=6)

ax2_A.set_xlabel(r'$m_1 = \tanh(5a)$', labelpad=3)
ax2_A.set_ylabel(r'$m_2 = \tanh(5b)$', labelpad=3)
ax2_A.set_title('(b)', loc='left', pad=4)
ax2_A.text(0.03, 0.97,
           r'$p=0.1$  (near-invariant,  CV$\!<\!0.8\%$)',
           transform=ax2_A.transAxes, fontsize=6, va='top', color='#333333')
ax2_A.legend(fontsize=7, loc='upper right', handlelength=0.8,
             handletextpad=0.4, borderpad=0.4)

fig_A.savefig(os.path.join(OUT_DIR, 'well_depth_optA.pdf'), bbox_inches='tight')
fig_A.savefig(os.path.join(OUT_DIR, 'well_depth_optA.png'), bbox_inches='tight', dpi=200)
plt.close(fig_A)
print("  -> well_depth_optA.pdf saved")

fig_B = plt.figure(figsize=(7.2, 3.0))
gs_B  = gridspec.GridSpec(1, 2, figure=fig_B, wspace=0.46, right=0.97, bottom=0.14)
ax1_B = fig_B.add_subplot(gs_B[0, 0])
ax2_B = fig_B.add_subplot(gs_B[0, 1])

draw_panel_a(ax1_B)

all_E = np.concatenate([E_grids_2d[p].ravel() for p in P_REWIRE_LIST])
E_mean_B = np.mean([E_grids_2d[p] for p in P_REWIRE_LIST], axis=0)
levels_fill_B = np.linspace(np.percentile(E_mean_B, 5),
                            np.percentile(E_mean_B, 95), 28)
levels_line_B = np.linspace(np.percentile(all_E, 8),
                            np.percentile(all_E, 92), 9)

cf_B = ax2_B.contourf(M1_grid, M2_grid, E_mean_B,
                      levels=levels_fill_B, cmap='viridis',
                      extend='both')

for p_rw, label, color, ls in zip(
    P_REWIRE_LIST, P_REWIRE_LABELS, P_REWIRE_COLORS, P_REWIRE_STYLES
):
    ax2_B.contour(M1_grid, M2_grid, E_grids_2d[p_rw],
                  levels=levels_line_B, colors=[color],
                  linestyles=[ls], linewidths=1.0, alpha=0.95)

    ax2_B.plot([], [], color=color, ls=ls, lw=1.5, label=label)

m1_rep = E_grids_2d[(0.1, 'm1_star')]
m2_rep = E_grids_2d[(0.1, 'm2_star')]
ax2_B.scatter([m1_rep], [m2_rep], s=78, c='gold', marker='*', zorder=8,
              edgecolors='black', linewidths=0.5)
ax2_B.axhline(0, color='#aaaaaa', ls='--', lw=0.6, alpha=0.5)
ax2_B.axvline(0, color='#aaaaaa', ls='--', lw=0.6, alpha=0.5)

ax2_B.text(0.03, 0.97,
           'mean energy shading\n' + 'topology contours',
           transform=ax2_B.transAxes, fontsize=6.3, va='top', ha='left',
           color='#333333',
           bbox=dict(boxstyle='round,pad=0.25', fc='white',
                     ec='#cccccc', lw=0.5, alpha=0.9))

ax2_B.set_xlabel(r'$m_1 = \tanh(5a)$', labelpad=3)
ax2_B.set_ylabel(r'$m_2 = \tanh(5b)$', labelpad=3)
ax2_B.set_title('(b)', loc='left', pad=4)
ax2_B.set_aspect('equal', adjustable='box')
ax2_B.legend(fontsize=6.5, loc='lower left',
             handlelength=1.2, handletextpad=0.4, borderpad=0.4)

cax_B = ax2_B.inset_axes([1.03, 0.13, 0.045, 0.72])
cbar_B = fig_B.colorbar(cf_B, cax=cax_B)
cbar_B.set_label(r'Mean $E(m_1,m_2)$', fontsize=7)
cbar_B.ax.tick_params(labelsize=6)

fig_B.savefig(os.path.join(OUT_DIR, 'well_depth_optB.pdf'), bbox_inches='tight')
fig_B.savefig(os.path.join(OUT_DIR, 'well_depth_optB.png'), bbox_inches='tight', dpi=200)
plt.close(fig_B)
print("  -> well_depth_optB.pdf saved")

shutil.copy(os.path.join(OUT_DIR, 'well_depth_optB.pdf'),
            os.path.join(OUT_DIR, 'well_depth_vs_density.pdf'))
shutil.copy(os.path.join(OUT_DIR, 'well_depth_optB.pdf'),
            os.path.join('paper', 'figures', 'fig_well_depth.pdf'))
print("  -> well_depth_vs_density.pdf saved, copied to paper/figures/fig_well_depth.pdf\n")

print(f"=== Fig 4: Vector field (density={DENSITY_FOCUS}) ===")

N_QUIVER = 20
a_q = np.linspace(-1.8, 1.8, N_QUIVER)
b_q = np.linspace(-1.2, 1.2, N_QUIVER)
AQ, BQ = np.meshgrid(a_q, b_q)

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)

for idx, (p_rw, label, color) in enumerate(
    zip(P_REWIRE_LIST, P_REWIRE_LABELS, P_REWIRE_COLORS)
):
    M, k = build_mask(HN.N, DENSITY_FOCUS, p_rw)
    W    = build_W_M(HN, M, u)

    print(f"  Computing {label} vector field...")

    n_q  = N_QUIVER * N_QUIVER
    y_q  = (AQ.ravel()[:, None] * xi1[None, :]
          + BQ.ravel()[:, None] * xi2[None, :])

    z_q  = np.tanh(DELTA * y_q)
    dy_q = -y_q + z_q @ W.T

    dm1 = (dy_q @ xi1) / HN.N
    dm2 = (dy_q @ xi2) / HN.N

    DM1   = dm1.reshape(N_QUIVER, N_QUIVER)
    DM2   = dm2.reshape(N_QUIVER, N_QUIVER)
    speed = np.sqrt(DM1**2 + DM2**2)
    speed[speed == 0] = 1e-10

    E_bg = compute_energy_2d(AA, BB, xi1, xi2, W)
    vmin = np.percentile(E_bg, 5)
    vmax = np.percentile(E_bg, 95)

    ax = axes[idx]
    ax.contourf(a_to_m(AA), a_to_m(BB), E_bg,
                levels=20, cmap='Blues_r', alpha=0.55, vmin=vmin, vmax=vmax)
    ax.contour(a_to_m(AA), a_to_m(BB), E_bg,
               levels=10, colors='steelblue', linewidths=0.4, alpha=0.4)

    ax.quiver(a_to_m(AQ), a_to_m(BQ),
              DM1 / speed, DM2 / speed,
              speed, cmap='autumn', scale=25, width=0.004, alpha=0.85)

    ax.scatter([ 1], [0], s=60, c='gold',   marker='*', zorder=8,
               label=r'$\xi^1$ attractor')
    ax.scatter([-1], [0], s=40, c='silver', marker='*', zorder=8)
    ax.axhline(0, color='k', ls='--', lw=0.5, alpha=0.35)
    ax.axvline(0, color='k', ls='--', lw=0.5, alpha=0.35)

    ax.set_xlabel(r'$m_1 = \tanh(5a)$')
    if idx == 0:
        ax.set_ylabel(r'$m_2 = \tanh(5b)$')
    ax.set_title(label + '  (k\u2248' + str(k) + ')')
    ax.legend(fontsize=7, loc='upper left', handlelength=1.0)

plt.tight_layout(pad=0.5)
fig.savefig(os.path.join(OUT_DIR, 'vector_field.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(OUT_DIR, 'vector_field.png'), bbox_inches='tight', dpi=300)
plt.close(fig)
print("  -> vector_field.pdf saved\n")

print(f"\nAll figures saved to {OUT_DIR}/")
print("  energy_2d_landscape.pdf  -- 2D contour maps (3 topologies)")
print("  energy_1d_sections.pdf   -- 1D cross-sections along xi^1")
print("  well_depth_vs_density.pdf -- well depth / barrier vs density (paper Fig. 2)")
print("  vector_field.pdf          -- dynamical flow field")
print("  well_depth_data.csv       -- quantitative data")
