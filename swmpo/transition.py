"""A transition is a triple consisting of a source state, an action
and a next state."""
from dataclasses import dataclass
import torch


@dataclass
class Transition:
    source_state: torch.Tensor
    action: torch.Tensor
    next_state: torch.Tensor


def get_vector(
        source_state: torch.Tensor,
        action: torch.Tensor,
        ) -> torch.Tensor:
    """Return the transition as a single vector."""
    vector = torch.cat([
        source_state,
        action,
    ])
    return vector
