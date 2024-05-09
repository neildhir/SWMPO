"""A transition is a triple consisting of a source state, an action
and a next state."""
from dataclasses import dataclass
import torch


@dataclass
class Transition:
    source_state: torch.Tensor
    action: torch.Tensor
    next_state: torch.Tensor


def equals(
        t1: Transition,
        t2: Transition,
        ) -> bool:
    if not torch.equal(t1.source_state, t2.source_state):
        return False
    if not torch.equal(t1.action, t2.action):
        return False
    if not torch.equal(t1.next_state, t2.next_state):
        return False
    return True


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
