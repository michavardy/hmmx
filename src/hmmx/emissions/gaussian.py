import numpy as np
from scipy.stats import norm
from hmmx.emissions.base import Emission

class GaussianEmission(Emission):
    def __init__(self, states, mus, sigmas):
        super().__init__(states)
        self.mus = np.array(mus)
        self.sigmas = np.array(sigmas)
        self.validate()
        
    def validate(self):
        if len(self.mus) != len(self.states.categories):
            raise ValueError("Length of mus must match number of hidden states")
        if len(self.sigmas) != len(self.states.categories):
            raise ValueError("Length of sigmas must match number of hidden states")
        if np.any(self.sigmas <= 0):
            raise ValueError("All sigmas must be positive")

    def log_prob(self, observation):
        return np.array([
            norm.logpdf(observation, loc=mu, scale=sigma)
            for mu, sigma in zip(self.mus, self.sigmas)
        ])

    def log_prob_sequence(self, observations):
        observations = np.asarray(observations)
        return np.stack([
            norm.logpdf(observations, loc=mu, scale=sigma)
            for mu, sigma in zip(self.mus, self.sigmas)
        ], axis=1)
    
    def prob(self, observation):
        return np.array([
            norm.pdf(observation, loc=mu, scale=sigma)
            for mu, sigma in zip(self.mus, self.sigmas)
        ])

    def prob_sequence(self, observations):
        observations = np.asarray(observations)
        return np.stack([
            norm.pdf(observations, loc=mu, scale=sigma)
            for mu, sigma in zip(self.mus, self.sigmas)
        ], axis=1)
    
    def update(self, state_index: int, observations, weights):
        """
        Update Gaussian parameters for a single state using weighted observations.
        
        Args:
            state_index: Index of the hidden state
            observations: List or array of observations
            weights: Corresponding gamma weights for this state
        """
        observations = np.asarray(observations)
        weights = np.asarray(weights)
        
        # Weighted mean
        weighted_sum = np.sum(weights * observations)
        weight_total = np.sum(weights)
        new_mu = weighted_sum / weight_total
        
        # Weighted variance
        new_sigma = np.sqrt(np.sum(weights * (observations - new_mu)**2) / weight_total)
        
        # Update
        self.mus[state_index] = new_mu
        self.sigmas[state_index] = new_sigma
    
    def update_all(self, observations, gamma):
        """
        Update all states at once.
        
        gamma: array of shape (T, N)
        """
        for i in range(len(self.states.categories)):
            self.update(i, observations, gamma[:, i])
    
    def __repr__(self):
        return f"GaussianEmission(states={self.states.categories}, mus={self.mus}, sigmas={self.sigmas})"