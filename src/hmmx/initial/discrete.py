import numpy as np
from hmmx.initial.base import Initial

class DiscreteInitial(Initial):
    def __init__(self, states, probs):
        super().__init__(states)

        self.probs = np.array(probs, dtype=float)
        self.validate()
        self.log_probs = np.log(self.probs + 1e-12)

    def validate(self):
        n = len(self.states.categories)

        if len(self.probs) != n:
            raise ValueError("Initial distribution must match number of states")

        if not np.isclose(self.probs.sum(), 1.0):
            raise ValueError("Initial probabilities must sum to 1")

    def log_prob(self, i: int) -> float:
        return self.log_probs[i]

    def log_prob_vector(self) -> np.ndarray:
        return self.log_probs
    
    def update(self, probs: np.ndarray) -> None:
        probs = np.asarray(probs)

        # safety: normalize
        probs = probs / probs.sum()

        # avoid log(0)
        eps = 1e-12
        probs = np.clip(probs, eps, 1.0)

        self.probs = probs