# hmmx/emissions/base.py

from abc import ABC, abstractmethod
import numpy as np

class Emission(ABC):
    def __init__(self, states):
        self.states = states

    @abstractmethod
    def log_prob(self, observation) -> np.ndarray:
        """
        Returns:
            shape = (num_states,)
        """
        pass

    @abstractmethod
    def log_prob_sequence(self, observations: np.ndarray) -> np.ndarray:
        """
        Returns:
            shape = (T, num_states)
        """
        pass
    
    @abstractmethod
    def prob(self, observation) -> np.ndarray:
        """
        Returns:
            shape = (num_states,)
        """
        pass

    @abstractmethod
    def prob_sequence(self, observations: np.ndarray) -> np.ndarray:
        """
        Returns:
            shape = (T, num_states)
        """
        pass