

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import networkx as nx

from hopfield_network import HNN
from euler_maruyama import EM
from overlap_plotting import PlotOverlap, PlotOverlapCon

params = {'ytick.labelsize': 20,
          'xtick.labelsize': 35,
          'axes.labelsize' : 30,
          'font.size' : 20}
plt.rcParams.update(params)

os.system('cls')
np.random.seed(42)

C = 'R'

eps = 0.5

sigma = [3]

d_sigma = len(sigma)

t_ini = 0
t_end = 30

dt = 0.01

x = np.arange(start=0,stop=t_end,step=dt)
T = np.size(x)

HN = HNN(C,eps)

HN.net()

y_buff = HN.y0

n = 3

S = 50

u_proto = np.random.uniform(low=2,high=5,size=(HN.P, n, S))
for s in range(S):
    for j in range(n):

        u_proto[j,j,s] = np.random.uniform(low=7,high=10)
        if j>0:
             u_proto[j-1,j,s] = np.random.uniform(low=0.05,high=0.2)

col = ['cyan' for k in range(HN.P)]
col[0] = 'red'
col[1] = 'green'
col[2] = 'blue'
col[3] = 'black'

u_tran = np.zeros((HN.N,n,S))
for s in range(S):
    for h in range(n):
        for l in range(HN.P):

            u_tran[:, h, s] += u_proto[l, h, s]*HN.mems[:,l]

topology_type = 'small_world'
rewire_list = [1.0]
density_list = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8]
sigma_sweep = [4]

for sigma_val in sigma_sweep:
    print(f"\n{'='*50}")

    os.makedirs(out_dir, exist_ok=True)

    all_records = []

    for p_rw in rewire_list:
        density_records = []

        for density in density_list:
            k = int(HN.N * density)
            if k % 2 != 0:
                k += 1
            if k >= HN.N:
                k = HN.N - 2
            print(f"p_rewire={p_rw}, density={density}, k={k}")

            Y = np.zeros((HN.N, T*n, S, 1))

            for s in range(S):
                y_buff = np.random.randn(HN.N)
                HN.y0 = y_buff
                for j in range(n):

                    EMa = EM(HN, t_ini, t_end, dt, 'M', 'c')

                    if j > 0:
                        HN.y0 = y[:, -1]

                    y = EMa.Eu_Ma_Test(HN, sigma_val, u_tran[:, j, s],
                                       p_connect=density, p_rewire=p_rw,
                                       topology=topology_type)
                    Y[:, j*T:(j+1)*T, s, 0] = y

            overlaps = []
            for mem_idx in range(n):
                seg_start = int(mem_idx * T + T * 0.9)
                seg_end = (mem_idx + 1) * T
                sig_seg = np.tanh(5 * Y[:, seg_start:seg_end, :, :])
                m = np.mean((1/HN.N) * np.abs(
                    np.einsum('n,ntsd->tsd', HN.mems[:, mem_idx], sig_seg)))
                overlaps.append(m)

            density_records.append({
                'p_rewire': p_rw, 'density': density, 'k': k,
                'm1': overlaps[0], 'm2': overlaps[1], 'm3': overlaps[2]
            })
            print(f"  m1={overlaps[0]:.3f}, m2={overlaps[1]:.3f}, m3={overlaps[2]:.3f}")

        all_records.extend(density_records)

        density_df = pd.DataFrame(density_records)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(density_df['density'], density_df['m1'], 'r-o', linewidth=3, label=r'$\bar{m}_1$')
        ax.plot(density_df['density'], density_df['m2'], 'g-s', linewidth=3, label=r'$\bar{m}_2$')
        ax.plot(density_df['density'], density_df['m3'], 'b-^', linewidth=3, label=r'$\bar{m}_3$')
        ax.set_xlabel(r'$p_{connect}$ (density)')
        ax.set_ylabel('Memory Overlap')
        ax.set_title(f'S mode, $p_{{rewire}}$={p_rw}, $\\sigma$={sigma_val}')
        ax.legend()
        ax.set_ylim([0, 1.05])
        plt.savefig(os.path.join(out_dir, f'density_sweep_prw{p_rw}_sigma{sigma_val}.pdf'), bbox_inches='tight')
        plt.close()

    all_df = pd.DataFrame(all_records)
    all_df.to_csv(os.path.join(out_dir, f'density_sweep_prw{rewire_list[0]}_sigma{sigma_val}_all.csv'), index=False)
