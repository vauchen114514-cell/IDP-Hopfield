"""
run_capacity_density_sweep.py
"""

import numpy as np
import pandas as pd
import os

from hopfield_network import HNN
from euler_maruyama import EM

np.random.seed(42)

DENSITY_LIST  = [0.05, 0.2]
P_REWIRE_LIST = [0.0, 0.1, 0.3, 1.0]
SIGMA         = 0.0
N_TRIALS      = 15
SUCCESS_THR   = 0.90

T_INI, T_END, DT = 0, 15, 0.01

P_LISTS = {
    0.05: [5, 10, 20, 30, 40, 50, 65, 80, 100, 120, 140, 160],
    0.2:  [5, 10, 20, 30, 40, 50, 65, 80, 100, 120, 140, 160, 180, 200, 220, 250],
}

OUT_DIR = os.path.join('results', 'capacity_collapse')
os.makedirs(OUT_DIR, exist_ok=True)

def run_trial(P: int, density: float, p_rw: float,
              target_idx: int, seed: int) -> float:
    np.random.seed(seed)
    HN = HNN('R', eps=0.5)
    HN.P = P
    HN.net()
    target_mem = HN.mems[:, target_idx]
    HN.y0 = target_mem.astype(float).copy()
    u  = np.zeros(HN.N)
    em = EM(HN, T_INI, T_END, DT, 'A', 'c')
    y  = em.Eu_Ma_Test(HN, SIGMA, u,
                       p_connect=density, p_rewire=p_rw,
                       topology='small_world')
    T_steps   = y.shape[1]
    seg_start = int(T_steps * 0.9)
    z_final   = np.tanh(5 * y[:, seg_start:])
    return float(np.abs(np.mean(
        np.einsum('n,nt->t', target_mem, z_final) / HN.N
    )))

def compute_alpha_c(alphas, rates):
    for i in range(len(rates) - 1):
        if rates[i] >= 0.5 >= rates[i + 1]:
            dr = rates[i + 1] - rates[i]
            if abs(dr) < 1e-9:
                return float(alphas[i])
            return float(alphas[i] + (alphas[i+1]-alphas[i]) * (0.5-rates[i]) / dr)
    return float(alphas[-1]) if rates[-1] > 0.5 else 0.0

records = []
alpha_c_rows = []

for density in DENSITY_LIST:
    p_list = P_LISTS[density]
    print(f"\n{'='*55}")
    print(f"  density = {density}  (kapprox{int(1024*density)})")
    print(f"{'='*55}")

    for p_rw in P_REWIRE_LIST:
        print(f"\n  p_rewire = {p_rw}")
        alphas_done, rates_done = [], []

        for P in p_list:
            success_count = 0
            overlaps = []
            for trial in range(N_TRIALS):
                seed = int(abs(hash(('collapse', density, p_rw, P, trial))) % (2**31))
                rng  = np.random.RandomState(seed)
                tidx = int(rng.randint(0, P))
                try:
                    ov = run_trial(P, density, p_rw, tidx, seed)
                except Exception as e:
                    print(f"    [WARN] d={density} p={p_rw} P={P} t={trial}: {e}")
                    ov = 0.0
                overlaps.append(ov)
                if ov > SUCCESS_THR:
                    success_count += 1

            sr = success_count / N_TRIALS
            alpha = round(P / 1024, 4)
            alphas_done.append(alpha)
            rates_done.append(sr)
            records.append({
                'density': density, 'p_rewire': p_rw, 'P': P,
                'alpha': alpha, 'success_rate': round(sr, 4),
                'mean_overlap': round(float(np.mean(overlaps)), 4),
                'std_overlap':  round(float(np.std(overlaps)),  4),
            })
            print(f"    P={P:3d}  alpha={alpha:.3f}  success={sr:.2f}"
                  f"  overlap={np.mean(overlaps):.3f}")

        ac = compute_alpha_c(np.array(alphas_done), np.array(rates_done))
        alpha_c_rows.append({'density': density, 'p_rewire': p_rw,
                             'alpha_c': round(ac, 4)})
        print(f"  -> alpha_c = {ac:.4f}")

existing_csv = os.path.join('results', 'capacity_nf', 'alpha_c_nf_summary.csv')
if os.path.exists(existing_csv):
    df_exist = pd.read_csv(existing_csv)
    df_d01   = df_exist[(df_exist['sigma'] == 0.0) &
                        (df_exist['p_rewire'].isin(P_REWIRE_LIST))][['p_rewire', 'alpha_c']].copy()
    df_d01['density'] = 0.1
    alpha_c_rows.extend(df_d01.to_dict('records'))

all_records_df = pd.DataFrame(records)
all_records_df.to_csv(os.path.join(OUT_DIR, 'capacity_collapse_raw.csv'), index=False)

alpha_c_df = pd.DataFrame(alpha_c_rows).sort_values(['density', 'p_rewire']).reset_index(drop=True)
alpha_c_df.to_csv(os.path.join(OUT_DIR, 'alpha_c_collapse.csv'), index=False)

print(alpha_c_df.to_string(index=False))
