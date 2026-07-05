"""Hopfield network container and memory-pattern generator."""

import numpy as np

class HNN:
    """Generate binary memory patterns and initial states."""

    def __init__(self, C, eps):
        self.Co = C
        self.N = 2**10
        self.P = 10
        self.eps = eps

    def net(self):
        if self.Co == "O":
            C = np.ones((2, 2))
            C[1, 1] = -1
            C0 = np.copy(C)
            for _ in range(int(np.log2(self.N / 2))):
                C = np.kron(C, C0)
            C = C[:, 1:]
        elif self.Co == "R":
            C = np.random.choice([-1, 1], (self.N, self.N))
        else:
            raise ValueError(f"Unknown memory type: {self.Co}")

        idx = np.random.permutation(range(self.N - 1))[: self.P]
        self.mems = C[:, idx]

    def y0_gen(self):
        self.y0 = np.random.randn(self.N)
