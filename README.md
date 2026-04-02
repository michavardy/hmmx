
# hmmx

Minimal Hidden Markov Model components for experimentation and inference.

## Installation

```bash
pip install git+https://github.com/michavardy/hmmx.git
```

## Usage

An HMM in `hmmx` is assembled from three parts: an initial state distribution, a state transition model, and an emission model. The example below defines a small discrete HMM and decodes the most likely hidden-state sequence for an observation stream.

### Example

```python
from hmmx import HMM, HiddenStates, Observations
from hmmx.initial.discrete import DiscreteInitial
from hmmx.transitions.discrete import DiscreteTransition
from hmmx.emissions.discrete import DiscreteEmission

states = HiddenStates(["rainy", "sunny"])

model = HMM(
	hidden_states=states,
	initial=DiscreteInitial(states, [0.6, 0.4]),
	transition=DiscreteTransition(states, [[0.7, 0.3], [0.4, 0.6]]),
	emissions=DiscreteEmission(states, [[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]]),
)

observations = Observations([0, 1, 2])
model.fit(observations.sequence)
hidden_path = model.inference(observations)
```

- `HiddenStates` defines the label set.
- `DiscreteInitial` sets the starting probabilities.
- `DiscreteTransition` defines the state-to-state transition matrix.
- `DiscreteEmission` maps each state to probabilities over integer-encoded observation symbols.
- `hidden_path` returns the decoded state labels.

## Design

`hmmx` is designed around interchangeable model components. Initial distributions, transition models, and emission models are separate modules with well-defined interfaces, so implementations can be swapped without changing the `HMM` container.

The current package includes discrete initial and transition components, plus both discrete and Gaussian emission models. Custom components should follow the same interface contracts used by `HMM`, keeping the library modular, explicit, and easy to extend.
