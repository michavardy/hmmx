from abc import ABC, abstractmethod
import numpy as np

class Transmission(ABC):
    def __init__(self, states):
        self.states = states

    @abstractmethod
    def log_prob(self, observations: np.ndarray) -> np.ndarray:
        """
        Returns:
            shape = (T, num_states)
        """
        pass