from __future__ import annotations
from typing import TYPE_CHECKING
import numpy as np



if TYPE_CHECKING:

    from hmmx.models import HMM, HiddenStates, Observations


def viterbi(hmm: HMM, observations: Observations) -> list[int]:
    T = len(observations.sequence)
    N = len(hmm.hidden_states.categories)
    
    # Initialize the Viterbi matrix and backpointer
    viterbi_matrix = np.full((T, N), -np.inf)  # log probabilities
    backpointer = np.zeros((T, N), dtype=int)
    
    # Initialization step
    for i in range(N):
        try:
            viterbi_matrix[0, i] = (
                hmm.initial.log_prob_vector()[i] + 
                hmm.emissions.log_prob(observations.sequence[0])[i]
            )
        except Exception as e:
            breakpoint()
    
    # Recursion step
    for t in range(1, T):
        for j in range(N):
            max_prob = -np.inf
            max_state = 0
            for i in range(N):
                prob = (
                    viterbi_matrix[t-1, i] 
                    + hmm.transition.log_matrix[i, j] 
                    + hmm.emissions.log_prob(observations.sequence[t])[j]
                )
                if prob > max_prob:
                    max_prob = prob
                    max_state = i
            viterbi_matrix[t, j] = max_prob
            backpointer[t, j] = max_state
    
    # Termination step
    best_path_prob = -np.inf
    best_last_state = 0
    for i in range(N):
        if viterbi_matrix[T-1, i] > best_path_prob:
            best_path_prob = viterbi_matrix[T-1, i]
            best_last_state = i
    
    # Backtrack to find the best path
    best_path = [best_last_state]
    for t in range(T-1, 0, -1):
        best_path.append(backpointer[t, best_path[-1]])
    
    return list(reversed(best_path))