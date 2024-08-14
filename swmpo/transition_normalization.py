"""Normalize datasets of trajectories."""
from dataclasses import dataclass
from swmpo.transition import Transition
import statistics
import torch


@dataclass
class TransitionStatistics:
    """Per-feature statistics."""
    state_means: list[float]
    state_stdevs: list[float]
    action_means: list[float]
    action_stdevs: list[float]


def get_transition_statistics(
    transitions: list[Transition],
) -> TransitionStatistics:
    state_feature_n = len(transitions[0].source_state)
    action_feature_n = len(transitions[0].action)

    state_feature_values = [list() for _ in range(state_feature_n)]
    action_feature_values = [list() for _ in range(action_feature_n)]

    for transition in transitions:
        s1 = transition.source_state.tolist()
        s2 = transition.source_state.tolist()
        a = transition.action.tolist()

        for s in [s1, s2]:
            for i, value in enumerate(s):
                state_feature_values[i].append(value)

        for i, value in enumerate(a):
            action_feature_values[i].append(value)

    state_means = [
        statistics.mean(vals)
        for vals in state_feature_values
    ]
    state_stdevs = [
        statistics.stdev(vals)
        for vals in state_feature_values
    ]
    action_means = [
        statistics.mean(vals)
        for vals in action_feature_values
    ]
    action_stdevs = [
        statistics.stdev(vals)
        for vals in action_feature_values
    ]

    stats = TransitionStatistics(
        state_means=state_means,
        state_stdevs=state_stdevs,
        action_means=action_means,
        action_stdevs=action_stdevs,
    )
    return stats


def get_normalized_state(
    state: torch.Tensor,
    stats: TransitionStatistics,
) -> torch.Tensor:
    vals = [
        (val-stats.state_means[i])/stats.state_stdevs[i]
        for i, val in enumerate(state)
    ]
    norm_state = torch.stack(vals)
    return norm_state


def get_normalized_action(
    action: torch.Tensor,
    stats: TransitionStatistics,
) -> torch.Tensor:
    vals = [
        (val-stats.action_means[i])/stats.action_stdevs[i]
        for i, val in enumerate(action)
    ]
    norm_state = torch.stack(vals)
    return norm_state


def get_normalized_transition(
    transition: Transition,
    stats: TransitionStatistics,
) -> Transition:
    norm_transition = Transition(
        source_state=get_normalized_state(transition.source_state, stats),
        next_state=get_normalized_state(transition.next_state, stats),
        action=get_normalized_action(transition.action, stats),
    )
    return norm_transition


def get_normalized_trajectories(
    trajectories: list[list[Transition]],
) -> list[list[Transition]]:
    """Normalize trajectory vectors using dataset statistics."""
    transitions = [
        transition
        for trajectory in trajectories
        for transition in trajectory
    ]
    stats = get_transition_statistics(transitions)
    normalized_trajectories = [
        [
            get_normalized_transition(
                transition,
                stats,
            )
            for transition in trajectory
        ]
        for trajectory in trajectories
    ]
    return normalized_trajectories


