from __future__ import annotations
from typing import Any
from typing import TYPE_CHECKING
import torch
from tqdm import tqdm



if TYPE_CHECKING:
    from hmmx.models import HMM


def exit_condition(prev_expected_value: float, current_expected_value: float, tol: float, current_iter: int, max_iter: int) -> bool:
    if current_iter == 0:
        return False
    return (
        abs(current_expected_value - prev_expected_value) / (abs(prev_expected_value) + 1e-8) < tol
        or current_iter >= max_iter
    )

def forward_algorithm_log(hmm: HMM, observations:list[Any]):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32

    N = len(hmm.hidden_states.categories)
    T = len(observations)
    log_alpha = torch.zeros((T, N), device=device, dtype=dtype)
    log_scales = torch.zeros(T, device=device, dtype=dtype)
    
    initial_probability = torch.tensor(hmm.initial.log_prob_vector(), device=device, dtype=dtype)
    initial_emission_probability = torch.tensor(hmm.emissions.log_prob(observations[0]), device=device, dtype=dtype)
    log_alpha[0] = initial_probability + initial_emission_probability
    log_scales[0] = torch.logsumexp(log_alpha[0], dim=0)
    log_alpha[0] = log_alpha[0] - log_scales[0]
    
    transition_log_prob = torch.as_tensor(
        [hmm.transition.log_prob_row(i) for i in range(N)],
        device=device,
        dtype=dtype,
    )

    for t in tqdm(range(1, T), desc="Calculating Forward Algorithm"):
        emission_log_prob = torch.as_tensor(
            hmm.emissions.log_prob(observations[t]),
            device=device,
            dtype=dtype,
        )
        log_alpha[t] = (
            torch.logsumexp(log_alpha[t - 1].unsqueeze(1) + transition_log_prob, dim=0)
            + emission_log_prob
        )
        log_scales[t] = torch.logsumexp(log_alpha[t], dim=0)
        log_alpha[t] = log_alpha[t] - log_scales[t]

    return log_scales.sum(), log_alpha, log_scales

def backward_algorithm_log(hmm: HMM, observations:list[Any], log_scales):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32

    N = len(hmm.hidden_states.categories)
    T = len(observations)
    log_beta = torch.zeros((T, N), device=device, dtype=dtype)

    transition_log_prob = torch.as_tensor(
        [hmm.transition.log_prob_row(i) for i in range(N)],
        device=device,
        dtype=dtype,
    )

    for t in tqdm(range(T - 2, -1, -1), desc="Calculating Backward Algorithm"):
        emission_log_prob = torch.as_tensor(
            hmm.emissions.log_prob(observations[t + 1]),
            device=device,
            dtype=dtype,
        )
        log_beta[t] = torch.logsumexp(
            transition_log_prob + emission_log_prob + log_beta[t + 1], dim=1
        ) - log_scales[t + 1]

    return log_beta

def calculate_xi(hmm: HMM, observations:list[Any], log_alpha, log_beta, log_scales):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32

    N = len(hmm.hidden_states.categories)
    T = len(observations)
    log_xi = torch.zeros((T - 1, N, N), device=device, dtype=dtype)

    transition_log_prob = torch.as_tensor(
        [hmm.transition.log_prob_row(i) for i in range(N)],
        device=device,
        dtype=dtype,
    )

    for t in tqdm(range(T - 1), desc="Calculating Xi"):
        emission_log_prob = torch.as_tensor(
            hmm.emissions.log_prob(observations[t + 1]),
            device=device,
            dtype=dtype,
        )
        log_xi[t] = (
            log_alpha[t].unsqueeze(1)
            + transition_log_prob
            + emission_log_prob
            + log_beta[t + 1]
            - log_scales[t + 1]
        )

    return log_xi

def get_likelihood(hmm: HMM, observations:list[Any]) -> float:
    log_P_O, _, _ = forward_algorithm_log(hmm, observations)
    return log_P_O.item()

def get_posteriors(hmm: HMM, observations:list[Any]) -> HMM:
    log_P_O, log_alpha, log_scales = forward_algorithm_log(hmm, observations)
    log_beta = backward_algorithm_log(hmm, observations, log_scales)
    log_gamma = log_alpha + log_beta
    log_gamma = log_gamma - torch.logsumexp(log_gamma, dim=1, keepdim=True)
    log_xi = calculate_xi(hmm, observations, log_alpha, log_beta, log_scales)
    hmm.alpha = log_alpha
    hmm.beta = log_beta
    hmm.gamma = log_gamma
    hmm.xi = log_xi
    hmm.P_O = log_P_O
    return hmm

def sanity_check(hmm: HMM, current_expected_value: float, prev_expected_value: float, sanity_tol=1e-2):
    assert torch.all(torch.abs(1 - torch.exp(hmm.gamma).sum(dim=1)) < sanity_tol), "Sanity check failed: gamma sums do not equal 1 within tolerance."
    assert torch.all(torch.abs(1 - torch.exp(hmm.xi).sum(dim=(1, 2))) < sanity_tol), "Sanity check failed: xi sums do not equal 1 within tolerance."
    assert current_expected_value >= prev_expected_value - 1e-6, "Log-likelihood decreased — EM bug or numerical issue"
    
def baum_welch_update(hmm: HMM, next_hmm: HMM, observations:list[Any]) -> HMM:
    
    gamma = torch.exp(hmm.gamma)
    xi = torch.exp(hmm.xi)
    
    next_hmm.initial.update(gamma[0].cpu().numpy())
    

    xi_sum = xi.sum(dim=0).cpu().numpy()
    gamma_sum = gamma[:-1].sum(dim=0).cpu().numpy()
    
    # transitions 
    for i in range(len(hmm.hidden_states.categories)):
        if gamma_sum[i] > 0:
            next_hmm.transition.update_row(i, xi_sum[i] / gamma_sum[i])
    
    # Update emission probabilities
    gamma_np = torch.exp(hmm.gamma).cpu().numpy()  # shape: (T, N)
    next_hmm.emissions.update_all(observations, gamma_np)
    
    return next_hmm

def fit_hmm(hmm, observations:list[Any], max_iter=100, tol=1e-2):
    current_iter = 0
    prev_expected_value = float("-inf")
    hmm = get_posteriors(hmm, observations)
    current_expected_value = hmm.P_O
    
    while not exit_condition(prev_expected_value, current_expected_value, tol, current_iter, max_iter):
        
        # M-step: Update parameters
        next_hmm = baum_welch_update(hmm, hmm.copy(), observations)
        # E-step: Calculate posteriors
        next_hmm = get_posteriors(next_hmm, observations)
        sanity_check(next_hmm, next_hmm.P_O, current_expected_value)
        
        # evaluate
        prev_expected_value = current_expected_value
        current_expected_value =  next_hmm.P_O
        print(f"Iter {current_iter}: logP = {current_expected_value:.6f}")
        
        # step
        current_iter += 1
        hmm = next_hmm
        

    return hmm