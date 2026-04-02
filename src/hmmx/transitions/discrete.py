import numpy as np
from hmmx.transitions.base import Transmission

class DiscreteTransition(Transmission):
    def __init__(self, states, matrix):
        super().__init__(states)

        self.matrix = np.array(matrix, dtype=float)
        self.validate()

        self.log_matrix = np.log(self.matrix + 1e-12)

    def validate(self):
        n = len(self.states.categories)

        if self.matrix.shape != (n, n):
            raise ValueError("Transition matrix must be (num_states x num_states)")

        if not np.allclose(self.matrix.sum(axis=1), 1.0):
            raise ValueError("Each row must sum to 1")

    def log_prob(self, i: int, j: int) -> float:
        return self.log_matrix[i, j]

    def log_prob_row(self, i: int) -> np.ndarray:
        return self.log_matrix[i]  # shape: (num_states,)
    def update_row(self, i: int, probs: np.ndarray) -> None:
        probs = np.asarray(probs)
    
        # normalize (safety)
        probs = probs / probs.sum()
    
        # avoid log(0)
        eps = 1e-12
        probs = np.clip(probs, eps, 1.0)
    
        self.matrix[i] = probs
        self.log_matrix[i] = np.log(probs)