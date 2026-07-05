

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd
import os
import networkx as nx

from hopfield_network import HNN
from euler_maruyama import EM

np.random.seed(42)

DENSITY       = 0.1
SIGMA_LIST    = [0, 1, 2, 3, 4]
N_SAMPLES     = 25
C_TARGET      = 8.0
C_OTHER       = 3.0

TOPOLOGIES = [
    ('small_world', 'WS p=0.0\n(Regular)',    0.0,  '#e74c3c'),
    ('small_world', 'WS p=0.1\n(Small-World)', 0.1, '#e67e22'),
    ('small_world', 'WS p=1.0\n(Random)',      1.0,  '#2ecc71'),
    ('barabasi_albert', 'BA\n(Scale-Free)',    None, '#3498db'),
    ('k_regular',   'k-Regular\n(Uniform)',   None, '#9b59b6'),
]

T_INI = 0
T_END = 30
DT    = 0.01
n_seg = 3

OUT_DIR = os.path.join('results', 'topology_compare')
os.makedirs(OUT_DIR, exist_ok=True)

def topology_metrics(G: nx.Graph, topo_label: str) -> dict:
    """Helper function."""
    N = G.number_of_nodes()
    k_mean = 2 * G.number_of_edges() / N

    Gc = G.subgraph(max(nx.connected_components(G), key=len))
    L  = nx.average_shortest_path_length(Gc) if len(Gc) < 500 else float('nan')
    C  = nx.average_clustering(G)
    return {'topology': topo_label, 'k_mean': round(k_mean, 2),
            'L': round(L, 4) if not np.isnan(L) else None,
            'C': round(C, 4)}

records = []
topo_metric_rows = []

x = np.arange(start=T_INI, stop=T_END, step=DT)
T = np.size(x)

HN_base = HNN('R', eps=0.5)
HN_base.net()

u_proto = np.random.uniform(low=C_OTHER*0.8, high=C_OTHER*1.2, size=(HN_base.P, n_seg, N_SAMPLES))
for s in range(N_SAMPLES):
    for j in range(n_seg):
        u_proto[j, j, s] = np.random.uniform(low=C_TARGET*0.9, high=C_TARGET*1.1)
        if j > 0:
            u_proto[j-1, j, s] = np.random.uniform(low=0.05, high=0.2)

u_tran = np.zeros((HN_base.N, n_seg, N_SAMPLES))
for s in range(N_SAMPLES):
    for h in range(n_seg):
        for l in range(HN_base.P):
            u_tran[:, h, s] += u_proto[l, h, s] * HN_base.mems[:, l]

for topo_name, topo_label, p_rw, color in TOPOLOGIES:
    print(f"\n{'='*55}")
    print(f"{'='*55}")

    k = int(HN_base.N * DENSITY)
    if k % 2 != 0:
        k -= 1
    k = max(2, k)
    try:
        if topo_name == 'small_world':
            G_demo = nx.watts_strogatz_graph(HN_base.N, k, p=p_rw, seed=0)
        elif topo_name == 'barabasi_albert':
            m = max(1, round(HN_base.N * DENSITY / 2))
            G_demo = nx.barabasi_albert_graph(HN_base.N, m, seed=0)
        elif topo_name == 'k_regular':
            G_demo = nx.random_regular_graph(k, HN_base.N, seed=0)
        else:
            G_demo = nx.erdos_renyi_graph(HN_base.N, DENSITY, seed=0)

        k_mean = 2 * G_demo.number_of_edges() / HN_base.N
        C_val  = nx.average_clustering(G_demo)
        topo_metric_rows.append({
            'topology': topo_label.replace('\n', ' '),
            'k_mean': round(k_mean, 2),
            'clustering': round(C_val, 4),
        })
        print(f"  k_mean={k_mean:.1f}, C={C_val:.4f}")
    except Exception as e:
        pass

    for sigma in SIGMA_LIST:
        Y = np.zeros((HN_base.N, T * n_seg, N_SAMPLES))

        for s in range(N_SAMPLES):
            HN_base.y0 = np.random.randn(HN_base.N)
            for j in range(n_seg):
                if j > 0:
                    HN_base.y0 = y[:, -1]
                em = EM(HN_base, T_INI, T_END, DT, 'M', 'c')
                y = em.Eu_Ma_Test(HN_base, sigma, u_tran[:, j, s],
                                  p_connect=DENSITY,
                                  p_rewire=p_rw if p_rw is not None else 0,
                                  topology=topo_name)
                Y[:, j*T:(j+1)*T, s] = y

        overlaps = []
        for mem_idx in range(n_seg):
            seg_start = int(mem_idx * T + T * 0.9)
            seg_end   = (mem_idx + 1) * T
            sig_seg   = np.tanh(5 * Y[:, seg_start:seg_end, :])
            m_val = float(np.mean(np.abs(
                np.einsum('n,nts->ts', HN_base.mems[:, mem_idx], sig_seg) / HN_base.N
            )))
            overlaps.append(m_val)

        records.append({
            'topology'  : topo_label.replace('\n', ' '),
            'topo_name' : topo_name,
            'p_rewire'  : p_rw,
            'sigma'     : sigma,
            'm1'        : round(overlaps[0], 4),
            'm2'        : round(overlaps[1], 4),
            'm3'        : round(overlaps[2], 4),
        })
        print(f"  sigma={sigma}: m1={overlaps[0]:.3f}, m2={overlaps[1]:.3f}, m3={overlaps[2]:.3f}")

df = pd.DataFrame(records)
df.to_csv(os.path.join(OUT_DIR, 'topology_compare_results.csv'), index=False)

topo_df = pd.DataFrame(topo_metric_rows)
topo_df.to_csv(os.path.join(OUT_DIR, 'topology_metrics.csv'), index=False)

topo_labels  = [t[1].replace('\n', ' ') for t in TOPOLOGIES]
topo_colors  = {t[1].replace('\n', ' '): t[3] for t in TOPOLOGIES}
markers      = ['o', 's', '^', 'D', 'v']
topo_markers = {t[1].replace('\n', ' '): markers[i] for i, t in enumerate(TOPOLOGIES)}

fig, ax = plt.subplots(figsize=(9, 5))
for label in topo_labels:
    sub = df[df['topology'] == label].sort_values('sigma')
    ax.plot(sub['sigma'], sub['m3'],
            color=topo_colors[label], marker=topo_markers[label],
            linewidth=2.5, markersize=9, label=label)
ax.set_xlabel(r'Noise $\sigma$', fontsize=13)
ax.set_ylabel(r'Mean Overlap $\bar{m}_3$', fontsize=13)
ax.set_title('Retrieval Quality vs Noise - Topology Comparison\n(density=0.1, S mode)', fontsize=12)
ax.legend(fontsize=9, ncol=2)
ax.set_ylim([0, 1.05])
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'topology_compare_m3_vs_sigma.pdf'), bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(10, 5))
sub0 = df[df['sigma'] == 0]
x_pos = np.arange(len(topo_labels))
width = 0.25
for i, (seg, label_seg) in enumerate([('m1', r'$\bar{m}_1$'),
                                       ('m2', r'$\bar{m}_2$'),
                                       ('m3', r'$\bar{m}_3$')]):
    vals = [float(sub0[sub0['topology'] == lb][seg].values[0])
            if len(sub0[sub0['topology'] == lb]) > 0 else 0
            for lb in topo_labels]
    ax.bar(x_pos + (i - 1) * width, vals, width,
           label=label_seg, alpha=0.85,
           color=['#e74c3c', '#2ecc71', '#3498db'][i])
ax.set_xticks(x_pos)
ax.set_xticklabels([lb.replace(' ', '\n') for lb in topo_labels], fontsize=9)
ax.set_ylabel('Mean Overlap', fontsize=12)
ax.set_title(r'Three-Segment Retrieval ($\sigma=0$) - Topology Comparison', fontsize=12)
ax.legend(fontsize=11)
ax.set_ylim([0, 1.05])
ax.axhline(0.9, color='gray', linestyle='--', linewidth=1)
ax.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'topology_compare_bar_sigma0.pdf'), bbox_inches='tight')
plt.close()

pivot = df.pivot_table(index='topology', columns='sigma', values='m3')
pivot = pivot.reindex(topo_labels)
fig, ax = plt.subplots(figsize=(9, 4))
im = ax.imshow(pivot.values, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels([str(s) for s in pivot.columns])
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels(pivot.index, fontsize=9)
ax.set_xlabel(r'$\sigma$', fontsize=12)
ax.set_title(r'$\bar{m}_3$ Heatmap - Topology x Noise', fontsize=12)
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        ax.text(j, i, f'{pivot.values[i, j]:.3f}',
                ha='center', va='center', fontsize=9)
plt.colorbar(im, ax=ax, label=r'$\bar{m}_3$')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'topology_compare_heatmap.pdf'), bbox_inches='tight')
plt.close()

for f in ['topology_compare_results.csv', 'topology_metrics.csv',
          'topology_compare_m3_vs_sigma.pdf',
          'topology_compare_bar_sigma0.pdf',
          'topology_compare_heatmap.pdf']:
    print(f"  {os.path.join(OUT_DIR, f)}")
