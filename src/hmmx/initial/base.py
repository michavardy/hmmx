from abc import ABC, abstractmethod
import numpy as np

class Initial(ABC):
    def __init__(self, states):
        self.states = states

    @abstractmethod
    def log_prob(self, i: int) -> float:
        raise NotImplementedError

    @abstractmethod
    def log_prob_vector(self) -> np.ndarray:
        raise NotImplementedError
    
    @abstractmethod
    def update(self, probs: np.ndarray) -> None:
        """Update initial state distribution (expects normalized probabilities)"""
        raise NotImplementedError