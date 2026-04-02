import numpy as np
from hmmx.emissions.base import Emission

class DiscreteEmission(Emission):
    def __init__(self, states, prob_table):
        super().__init__(states)
        self.prob_table = prob_table  # shape (num_states, num_symbols)

    def log_prob(self, observation):
        return np.log(self.prob_table[:, observation])

    def log_prob_sequence(self, observations):
        return np.log(self.prob_table[:, observations].T)

    def prob(self, observation):
        return self.prob_table[:, observation]

    def prob_sequence(self, observations):
        return self.prob_table[:, observations].T