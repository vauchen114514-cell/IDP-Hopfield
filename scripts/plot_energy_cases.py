

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LightSource
from matplotlib.gridspec import GridSpec
import matplotlib.cm as mplcm
import networkx as nx
from scipy.optimize import brentq

from hopfield_network import HNN

CMAP_DEFAULT = plt.get_cmap("plasma")

np.random.seed(42)

DELTA = 5
DENSITY = 0.05

N_GRID = 120
N_Q = 15
M_LIM = 0.97

def m_to_a(m):

    return np.arctanh(
        np.clip(m, -0.9999, 0.9999)
    ) / DELTA

def build_m_grids():

    m1 = np.linspace(-M_LIM, M_LIM, N_GRID)
    m2 = np.linspace(-M_LIM, M_LIM, N_GRID)

    MM1, MM2 = np.meshgrid(m1, m2)

    A_SURF = m_to_a(MM1)
    B_SURF = m_to_a(MM2)

    mq1 = np.linspace(-0.92, 0.92, N_Q)
    mq2 = np.linspace(-0.92, 0.92, N_Q)

    MQ1, MQ2 = np.meshgrid(mq1, mq2)

    AQ = m_to_a(MQ1)
    BQ = m_to_a(MQ2)

    return MM1, MM2, A_SURF, B_SURF, MQ1, MQ2, AQ, BQ

MM1, MM2, A_SURF, B_SURF, MQ1, MQ2, AQ, BQ = build_m_grids()

def build_mask(N, density, p_rewire, seed=42):

    k = max(2, int(N * density))

    if k % 2:
        k += 1

    k = min(k, N - 1)

    G = nx.watts_strogatz_graph(
        N,
        k,
        p=p_rewire,
        seed=seed
    )

    return nx.to_numpy_array(G), k

def build_W(HN, M, u):

    Dalph = (
        1 / HN.N
    ) * np.diagflat(HN.mems.T @ u)

    W = (
        1 / HN.N
    ) * np.multiply(
        M,
        HN.mems @ Dalph @ HN.mems.T
    )

    np.fill_diagonal(W, 0)

    return W

def energy_batch(y_flat, W):

    z = np.tanh(DELTA * y_flat)

    quad = -0.5 * np.sum(
        z * (z @ W),
        axis=1
    )

    scalar = np.sum(
        y_flat * z
        - (1 / DELTA) * np.log(np.cosh(DELTA * y_flat)),
        axis=1
    )

    return quad + scalar

def energy_surface(A, B, xi1, xi2, W):

    y = (
        A.ravel()[:, None] * xi1[None, :]
        + B.ravel()[:, None] * xi2[None, :]
    )

    return energy_batch(y, W).reshape(A.shape)

def flow_in_m_space(AQ, BQ, MQ1, MQ2, xi1, xi2, W, N):

    y = (
        AQ.ravel()[:, None] * xi1[None, :]
        + BQ.ravel()[:, None] * xi2[None, :]
    )

    z = np.tanh(DELTA * y)

    dy = -y + z @ W.T

    da = (dy @ xi1 / N).reshape(AQ.shape)
    db = (dy @ xi2 / N).reshape(AQ.shape)

    dm1 = DELTA * (1 - MQ1 ** 2) * da
    dm2 = DELTA * (1 - MQ2 ** 2) * db

    return dm1, dm2

def find_fp(coeff):

    if coeff * DELTA <= 1:
        return None

    try:
        return brentq(
            lambda a: a - coeff * np.tanh(DELTA * a),
            0.001,
            3.0
        )

    except ValueError:
        return None

def plot_energy_panel(
    ax,
    W,
    xi1,
    xi2,
    N,
    title,
    coeff1,
    coeff2,
    a_star=None,
    b_star=None,
    elev=30,
    azim=-50,
    cmap=CMAP_DEFAULT
):

    E = energy_surface(
        A_SURF,
        B_SURF,
        xi1,
        xi2,
        W
    )

    vmin = E.min()
    vmax = E.max()

    e_range = vmax - vmin

    if e_range < 1e-6:
        e_range = 1.0

    z_floor = vmin - 0.14 * e_range

    norm = plt.Normalize(
        vmin=vmin,
        vmax=vmin + 0.92 * (vmax - vmin)
    )

    ls = LightSource(
        azdeg=300,
        altdeg=38
    )

    rgb = ls.shade(
        E,
        cmap=cmap,
        norm=norm,
        blend_mode='overlay'
    )

    ax.plot_surface(
        MM1,
        MM2,
        E,
        facecolors=rgb,
        linewidth=0,
        antialiased=True,
        shade=False,
        rcount=N_GRID,
        ccount=N_GRID
    )

    ax.contourf(
        MM1,
        MM2,
        E,
        levels=18,
        zdir='z',
        offset=z_floor,
        cmap=cmap,
        alpha=0.82
    )

    ax.contour(
        MM1,
        MM2,
        E,
        levels=10,
        zdir='z',
        offset=z_floor,
        colors='k',
        linewidths=0.25,
        alpha=0.22
    )

    dm1, dm2 = flow_in_m_space(
        AQ,
        BQ,
        MQ1,
        MQ2,
        xi1,
        xi2,
        W,
        N
    )

    speed = np.hypot(dm1, dm2)

    speed[speed < 1e-12] = 1e-12

    dm1n = dm1 / speed
    dm2n = dm2 / speed

    ax.quiver(
        MQ1,
        MQ2,
        np.full_like(dm1n, z_floor),
        dm1n,
        dm2n,
        np.zeros_like(dm1n),
        length=0.11,
        color='#DDDDDD',
        alpha=0.65,
        arrow_length_ratio=0.42,
        linewidth=0.8,
        normalize=False
    )

    def mark(m1_eq, m2_eq, stable):

        a_eq = m_to_a(m1_eq)

        if m2_eq == 0:
            b_eq = 0
        else:
            b_eq = m_to_a(m2_eq)

        y_eq = a_eq * xi1 + b_eq * xi2

        E_eq = float(
            energy_batch(
                y_eq[None, :],
                W
            )[0]
        )

        col = '#00DD44' if stable else '#FF7700'

        mk = '*' if stable else 'o'

        sz = 90 if stable else 50

        ax.scatter(
            [m1_eq],
            [m2_eq],
            [E_eq],
            s=sz,
            c=col,
            marker=mk,
            edgecolors='k',
            linewidths=0.8,
            depthshade=False
        )

        ax.plot(
            [m1_eq, m1_eq],
            [m2_eq, m2_eq],
            [z_floor, E_eq],
            color='#BBBBBB',
            lw=0.8,
            ls='--'
        )

    origin_stable = (
        coeff1 * DELTA < 1
        and coeff2 * DELTA < 1
    )

    mark(0, 0, origin_stable)

    if a_star is not None:

        m1s = np.tanh(DELTA * a_star)

        if b_star is not None:

            m2s = np.tanh(DELTA * b_star)

            for s1 in [-1, 1]:
                for s2 in [-1, 1]:
                    mark(s1 * m1s, s2 * m2s, True)

            mark( m1s, 0, False)
            mark(-m1s, 0, False)
            mark(0,  m2s, False)
            mark(0, -m2s, False)

        else:

            mark( m1s, 0, True)
            mark(-m1s, 0, True)

    elif b_star is not None:

        m2s = np.tanh(DELTA * b_star)

        mark(0,  m2s, True)
        mark(0, -m2s, True)

    ax.set_xlabel(r'$m_1$', fontsize=10)
    ax.set_ylabel(r'$m_2$', fontsize=10)

    ax.set_zlabel('')

    ax.text2D(
        0.02,
        0.56,
        r'$E$',
        transform=ax.transAxes,
        fontsize=10
    )

    ax.set_title(
        title,
        fontsize=11,
        pad=10
    )

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-90, 100)

    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])

    ax.tick_params(axis='x', labelsize=7)
    ax.tick_params(axis='y', labelsize=7)
    ax.tick_params(axis='z', labelsize=7)

    ax.view_init(
        elev=elev,
        azim=azim
    )

    ax.dist = 9

    ax.set_proj_type('ortho')

    ax.set_box_aspect((1, 1, 0.72))

    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    ax.grid(False)

HN = HNN('R', 0.5)

HN.net()

xi1 = HN.mems[:, 0]
xi2 = HN.mems[:, 1]

ALPHA_CASES = [

    (
        1.5,
        1.0,
        r'A: $\delta d\alpha_1 < 1,\ \delta d\alpha_2 < 1$'
        '\n(confusion state)',
        -50
    ),

    (
        1.5,
        6.5,
        r'B: $\delta d\alpha_1 < 1,\ \delta d\alpha_2 > 1$'
        '\n(distractor retrieval)',
        40
    ),

    (
        8.5,
        3.5,
        r'C: $\delta d\alpha_1 > 1,\ \delta d\alpha_2 < 1$'
        '\n(target retrieval)',
        -50
    ),

    (
        8.5,
        8.5,
        r'D: $\delta d\alpha_1 > 1,\ \delta d\alpha_2 > 1$'
        '\n(two attractors)',
        -65
    ),
]

fig = plt.figure(figsize=(8.4, 8.6))

gs = GridSpec(
    2,
    2,
    wspace=0.08,
    hspace=0.18
)

axes = [

    fig.add_subplot(gs[0, 0], projection='3d'),
    fig.add_subplot(gs[0, 1], projection='3d'),

    fig.add_subplot(gs[1, 0], projection='3d'),
    fig.add_subplot(gs[1, 1], projection='3d')
]

M_demo, _ = build_mask(
    HN.N,
    DENSITY,
    0.1
)

for idx, (s1, s2, label, azim) in enumerate(ALPHA_CASES):

    u_demo = s1 * xi1 + s2 * xi2

    W_demo = build_W(
        HN,
        M_demo,
        u_demo
    )

    coeff1 = DENSITY * float(
        (1 / HN.N) * xi1 @ u_demo
    )

    coeff2 = DENSITY * float(
        (1 / HN.N) * xi2 @ u_demo
    )

    a_star = find_fp(coeff1)
    b_star = find_fp(coeff2)

    plot_energy_panel(
        axes[idx],
        W_demo,
        xi1,
        xi2,
        HN.N,
        title=label,
        coeff1=coeff1,
        coeff2=coeff2,
        a_star=a_star,
        b_star=b_star,
        elev=30,
        azim=azim
    )

plt.savefig(
    'energy_3d_cases.png',
    dpi=300,
    bbox_inches='tight'
)

plt.savefig(
    'energy_3d_cases.pdf',
    dpi=300,
    bbox_inches='tight'
)

plt.show()
