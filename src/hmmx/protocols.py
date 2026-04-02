from typing import Protocol
import numpy as np

class InitialProtocol(Protocol):
    def log_prob(self, i: int) -> float: ...
    def log_prob_vector(self) -> np.ndarray: ...


class TransitionProtocol(Protocol):
    def log_prob(self, i: int, j: int) -> float: ...
    def log_prob_row(self, i: int) -> np.ndarray: ...


class EmissionProtocol(Protocol):
    def log_prob(self, x) -> np.ndarray:
        """Returns (num_states,)"""
    
    def log_prob_sequence(self, xs) -> np.ndarray:
        """Returns (T, num_states)"""