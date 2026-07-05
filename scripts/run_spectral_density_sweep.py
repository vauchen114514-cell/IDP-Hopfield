"""
run_spectral_density_sweep.py
"""

import numpy as np
import pandas as pd
import networkx as nx
import os

from hopfield_network import HNN

np.random.seed(42)

N_INSTANCES   = 8
P             = 10
N             = 1024
P_REWIRE_LIST = [0.0, 0.1, 0.3, 1.0]
DENSITY_LIST  = [0.05, 0.1, 0.2]

OUT_DIR = os.path.join('results', 'spectral')
os.makedirs(OUT_DIR, exist_ok=True)

def build_ws_mask(N: int, density: float, p_rw: float, seed: int) -> np.ndarray:
    k = int(N * density)
    if k % 2 != 0:
        k -= 1
    k = max(2, min(k, N - 1))
    G = nx.watts_strogatz_graph(N, k, p=p_rw, seed=seed)
    return nx.to_numpy_array(G)

def spectral_gap(W: np.ndarray, P: int) -> float:
    """Delta = lambda_P - lambda_{P+1}  (1-indexed from top)"""
    eigs = np.linalg.eigvalsh(W)
    return float(eigs[-P] - eigs[-(P + 1)])

rows = []

for density in DENSITY_LIST:
    print(f"\n{'='*50}")
    print(f"  density = {density}")
    print(f"{'='*50}")

    for p_rw in P_REWIRE_LIST:
        gaps = []

        for inst in range(N_INSTANCES):
            HN_tmp = HNN('R', 0.5)
            HN_tmp.net()
            M = build_ws_mask(N, density, p_rw, seed=inst * 100)

            W = (1.0 / N) * np.multiply(M, HN_tmp.mems @ HN_tmp.mems.T) / density
            np.fill_diagonal(W, 0)
            gaps.append(spectral_gap(W, P))

        mean_g = float(np.mean(gaps))
        std_g  = float(np.std(gaps))
        rows.append({
            'density'  : density,
            'p_rewire' : p_rw,
            'gap_mean' : round(mean_g, 6),
            'gap_std'  : round(std_g,  6),
        })
        print(f"  p={p_rw}:  Delta = {mean_g:.5f} +/- {std_g:.5f}")

df = pd.DataFrame(rows)
out_csv = os.path.join(OUT_DIR, 'spectral_gap_multi_density.csv')
df.to_csv(out_csv, index=False)
print(df.to_string(index=False))
