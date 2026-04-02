from typing import Any
import numpy as np
from hmmx.protocols import InitialProtocol, TransitionProtocol, EmissionProtocol
from hmmx.components.training import fit_hmm
from hmmx.components.inference import viterbi
import copy

class HiddenStates:
    def __init__(self, categories: list[str]):
        self.categories = categories
        
class Observations:
    def __init__(self, sequence: list[Any]):
        self.sequence = sequence

class HMM:
    def __init__(self, hidden_states: HiddenStates, initial: InitialProtocol, transition: TransitionProtocol, emissions: EmissionProtocol):
        self.hidden_states = hidden_states
        self.initial = initial
        self.transition = transition
        self.emissions = emissions
        self.alpha = None
        self.beta = None
        self.gamma = None
        self.xi = None
        self.P_O = None

        
    def fit(self, observations:list[Any], max_iter=100, tol=1e-6):
        fit_hmm(self, observations, max_iter, tol)
    
    def inference(self, observations:list[Any]) -> list[Any]:
        inference = viterbi(self, observations)
        inference = [self.hidden_states.categories[state_index] for state_index in inference]
        return inference
    
    def copy(self):
        return copy.deepcopy(self)
    
    def __repr__(self):
        return f"""
            HMM(
                hidden_states={self.hidden_states.categories}, 
                initial={self.initial.log_prob_vector()}, 
                transition={self.transition.log_matrix}, 
                emissions={self.emissions}
                )
        """

