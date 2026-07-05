"""Euler-Maruyama integrator for sparse Hopfield dynamics."""

import networkx as nx
import numpy as np
from tqdm import tqdm

class EM:
    """Integrate M-mode or A-mode Hopfield dynamics."""

    def __init__(self, HN, t_ini, t_end, dt, C, I):
        self.t0 = t_ini
        self.T = t_end
        self.dt = dt
        self.delta = 5
        self.tau1 = 1
        self.tau2 = 1
        self.C = C
        self.In = I

    def Eu_Ma_Test(self, HN, sigma, u, p_connect=0.2, p_rewire=0, topology="random"):
        x = np.arange(start=self.t0, stop=self.T, step=self.dt)
        y = np.zeros((HN.N, np.size(x)))
        M = self._connectivity_mask(HN.N, p_connect, p_rewire, topology)

        is_u_dynamic = len(np.shape(u)) > 1
        W_static = self._precompute_weight(HN, u, M, p_connect, is_u_dynamic)
        y[:, 0] = HN.y0

        for t in tqdm(range(np.size(x) - 1)):
            if self.C == "M":
                I = u[:, t] if is_u_dynamic else u
            elif self.C == "A":
                I = self._autonomous_input(x[t], u, HN.N, is_u_dynamic, t)
            else:
                raise ValueError(f"Unknown dynamics mode: {self.C}")

            field = self.hop_field_test(y[:, t], HN, I, M, W_precomputed=W_static)
            y[:, t + 1] = y[:, t] + field * self.dt + sigma * np.sqrt(self.dt) * np.random.randn(HN.N)

        return y

    def _connectivity_mask(self, n, p_connect, p_rewire, topology):
        if topology == "small_world":
            k = self._even_degree(n, p_connect, round_up=True)
            try:
                return nx.to_numpy_array(nx.watts_strogatz_graph(n, k, p=p_rewire))
            except nx.NetworkXException:
                return np.ones((n, n))

        if topology == "small_world_2d":
            return self._grid_ws_mask(n, p_connect, p_rewire, directions=4)

        if topology == "small_world_2d_star":
            return self._grid_ws_mask(n, p_connect, p_rewire, directions=8)

        if topology == "barabasi_albert":
            m = max(1, round(n * p_connect / 2))
            return nx.to_numpy_array(nx.barabasi_albert_graph(n, m))

        if topology == "k_regular":
            k = self._even_degree(n, p_connect, round_up=False)
            try:
                return nx.to_numpy_array(nx.random_regular_graph(k, n))
            except nx.NetworkXException:
                return nx.to_numpy_array(nx.watts_strogatz_graph(n, k, p=1.0))

        if topology == "random":
            return np.random.choice([0, 1], size=(n, n), p=[1 - p_connect, p_connect])

        return np.ones((n, n))

    @staticmethod
    def _even_degree(n, p_connect, round_up):
        k = int(n * p_connect)
        if k % 2 != 0:
            k = k + 1 if round_up else k - 1
        return max(2, min(k, n - 1))

    def _grid_ws_mask(self, n, p_connect, p_rewire, directions):
        side = int(np.sqrt(n))
        if side * side != n:
            raise ValueError("N must be a perfect square for 2D topologies.")

        r = max(1, int(n * p_connect) // directions)
        r = min(r, side // 2)
        G = nx.Graph()
        G.add_nodes_from(range(n))

        if directions == 4:
            offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        else:
            offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

        def node_idx(row, col):
            return (row % side) * side + (col % side)

        for row in range(side):
            for col in range(side):
                node = node_idx(row, col)
                for dr, dc in offsets:
                    for step in range(1, r + 1):
                        neighbor = node_idx(row + dr * step, col + dc * step)
                        if node != neighbor:
                            G.add_edge(node, neighbor)

        self._rewire_edges(G, n, p_rewire)
        return nx.to_numpy_array(G)

    @staticmethod
    def _rewire_edges(G, n, p_rewire):
        for eu, ev in list(G.edges()):
            if np.random.rand() < p_rewire:
                G.remove_edge(eu, ev)
                candidates = [node for node in range(n) if node != eu and not G.has_edge(eu, node)]
                if candidates:
                    G.add_edge(eu, int(np.random.choice(candidates)))

    def _precompute_weight(self, HN, u, M, p_connect, is_u_dynamic):
        if self.C == "A":
            W = (1 / HN.N) * np.multiply(M, HN.mems @ HN.mems.T) / p_connect
        elif self.C == "M" and not is_u_dynamic:
            Dalph = (1 / HN.N) * np.diagflat(HN.mems.T @ u)
            W = (1 / HN.N) * np.multiply(M, HN.mems @ Dalph @ HN.mems.T)
        else:
            return None

        W[np.arange(HN.N), np.arange(HN.N)] = 0
        return W

    def _autonomous_input(self, time, u, n, is_u_dynamic, step):
        if self.In != "m":
            return u[:, step] if is_u_dynamic else u

        active = time < 1 or 8 < time < 9 or 10 < time < 11 or 15 < time < 16 or 19 < time < 20
        if active:
            return u[:, step] if is_u_dynamic else u
        return np.zeros(n)

    def g_fun_test(self, y):
        return np.tanh(self.delta * y)

    def hop_field_test(self, y, HN, u, M, W_precomputed=None):
        z = self.g_fun_test(y)

        if W_precomputed is not None:
            if self.C == "M":
                return -y + W_precomputed @ z
            if self.C == "A":
                return -y + W_precomputed @ z + u
            raise ValueError(f"Unknown dynamics mode: {self.C}")

        if self.C == "M":
            Dalph = (1 / HN.N) * np.diagflat(HN.mems.T @ u)
            W = (1 / HN.N) * np.multiply(M, HN.mems @ Dalph @ HN.mems.T)
            W[np.arange(HN.N), np.arange(HN.N)] = 0
            return -y + W @ z

        if self.C == "A":
            W = (1 / HN.N) * np.multiply(M, HN.mems @ HN.mems.T)
            W[np.arange(HN.N), np.arange(HN.N)] = 0
            return -y + W @ z + u

        raise ValueError(f"Unknown dynamics mode: {self.C}")
