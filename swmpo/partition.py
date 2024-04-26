"""Partition of a dataset of state transitions guided by synthesis of
local neural models."""
from dataclasses import dataclass
from swmpo.transition import Transition
from swmpo.local_model import get_local_model
from swmpo.model import get_raw_error
import random
import torch

from swmpo.transition import get_vector


@dataclass
class StatePartitionItem:
    """A partition of a dataset of partitions."""
    local_model: torch.nn.Module
    subset: list[Transition]


class PartitionSortingError(Exception):
    pass


def item_contains_transition(
        item: StatePartitionItem,
        transition: Transition,
        ) -> bool:
    """Return whether the transition appears
    in the partition item."""
    for transition2 in item.subset:
        x1 = get_vector(transition.source_state, transition.action)
        x2 = get_vector(transition2.source_state, transition2.action)
        if x1.equal(x2):
            return True
    return False


def get_initial_transition_n(
        item: StatePartitionItem,
        episodes: list[list[Transition]],
        ) -> int:
    """Return the number of times a transition occurs in the partition item."""
    # Extract initial transitions
    initial_transitions = [
        episode[0]
        for episode in episodes
        if len(episode) > 0
    ]

    # Filter-in the initial transitions that
    # appear in the partition item
    occurrances = [
        initial_transition
        for initial_transition in initial_transitions
        if item_contains_transition(
            item=item,
            transition=initial_transition
        )
    ]
    return len(occurrances)



def get_sorted_partition(
        partition: list[StatePartitionItem],
        episodes: list[list[Transition]],
        ) -> list[StatePartitionItem]:
    """Sort the partition so that the partition item with the most
    initial transitions is first."""
    # Identify first item
    sorted_partition = list(reversed(sorted(
        partition,
        key=lambda item: get_initial_transition_n(
            item=item,
            episodes=episodes
        )
    )))
    return sorted_partition


class PartitioningError(Exception):
    def __init__(self, message: str):
        super().__init__(message)


def get_partition_greedy(
        episodes: list[list[Transition]],
        max_error: float,
        hidden_sizes: list[int],
        logarithm_constant: float,
        learning_rate: float,
        state_optimization_iter_n: int,
        dt: float,
        seed: str,
        ) -> list[StatePartitionItem]:
    """Returns a partition of the set of transitions in the given episodes.
    Each subset of the partition has a corresponding neural model of the
    dynamics in that subset.

    The returned state machine will be sorted so that the first item contains
    the first transition in the input episodes. If that is not possible,
    `PartitionSortingError` will be raised.
    """
    _random = random.Random(seed)
    # Flatten transitions
    transitions = [
        transition
        for episode in episodes
        for transition in episode
    ]

    # Track transitions that are not yet modelled
    remaining_transitions = transitions

    # Iteratively partition dataset
    state_partition = list[StatePartitionItem]()
    while len(remaining_transitions) > 0:
        # Find a model that models a subset of the data
        local_model = get_local_model(
            remaining_transitions,
            hidden_sizes=hidden_sizes,
            logarithm_constant=logarithm_constant,
            learning_rate=learning_rate,
            iter_n=state_optimization_iter_n,
            dt=dt,
            seed=str(_random.random()),
        )

        # Identify the subset of the data approximated by the local model
        modelled_transitions = list()
        new_remaining_transitions = list()
        for transition in remaining_transitions:
            # Decide if transition is approximated by local model
            transition_error = get_raw_error(
                transition=transition,
                model=local_model,
                dt=dt,
            )
            if transition_error < max_error:
                modelled_transitions.append(transition)
            else:
                new_remaining_transitions.append(transition)

        if len(modelled_transitions) == 0:
            subset_information = "\n".join([
                f"Subset {i} size: {len(subset.subset)}"
                for i, subset in enumerate(state_partition)
            ])
            raise PartitioningError(
                "Local model synthesis returned too bad of a model "
                f"after {len(state_partition)} subsets were identified "
                f"with {len(remaining_transitions)} remaining transitions! "
                "\n"
                f"{subset_information}"
            )

        item = StatePartitionItem(
            local_model=local_model,
            subset=modelled_transitions,
        )
        state_partition.append(item)

        # Update set of remaining transitions
        remaining_transitions = new_remaining_transitions

    # Sort state partition so that the first item contains the first
    # transition of the episodes
    state_partition = get_sorted_partition(
        episodes=episodes,
        partition=state_partition,
    )

    # Assemble state partition
    return state_partition
