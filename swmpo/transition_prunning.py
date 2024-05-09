"""Transition prunning.

A transition occurs when the label between consecutive transitions changes.
For example, in this sequence we transition from mode 0 to mode 3 once and
from mode 3 to mode 2 once:

| Transition | Mode |
| ---------- | ---- |
| $t_1$      | 1    |
| $t_2$      | 1    |
| $t_3$      | 3    |
| $t_4$      | 3    |
| $t_5$      | 2    |
| $t_6$      | 2    |

In each transition, the mode label is the index of the neural network that
should be used to predict the evolution of the system. This labels are assigned
by identifying the neural network in the ensemble with the minimum error for
that transition.

As an example of what prunning a transition means, prunning the transition to
mode 3 results in either of the following two sequences:

Option 1:

| Transition | Mode |
| ---------- | ---- |
| $t_1$      | 1    |
| $t_2$      | 1    |
| $t_3$      | 1    |
| $t_4$      | 1    |
| $t_5$      | 2    |
| $t_6$      | 2    |

Option 2:

| Transition | Mode |
| ---------- | ---- |
| $t_1$      | 1    |
| $t_2$      | 1    |
| $t_3$      | 2    |
| $t_4$      | 2    |
| $t_5$      | 2    |
| $t_6$      | 2    |

We are interested in prunning transitions that offer minimal benefit to
prediction accuracy. This is a way to navigate the complexity-accuracy
tradeoff: more complex state machines can be more accurate, but are more prone
to overfitting and less interpretable.
"""
from swmpo.model import get_raw_error
from swmpo.transition import Transition
from swmpo.transition import equals as is_transition_equal
from swmpo.partition import StatePartitionItem
import torch


Label = int


def is_forward_prunnable(labels: list[Label], i: int) -> bool:
    # Check that the immediate previous label is different
    if i == 0:
        return False
    return labels[i-1] != labels[i]


def forward_prune(labels: list[Label], i: int) -> list[Label]:
    new_labels = list(labels)
    for j in range(i, len(new_labels)):
        # Stop relabeling when we get to the next label
        if labels[j] != labels[i]:
            break
        new_labels[j] = labels[i-1]

    return new_labels


def is_backward_prunnable(labels: list[Label], i: int) -> bool:
    # Check that we just transitioned and there exists a transition in the future
    if not is_forward_prunnable(labels, i):
        return False
    for j in range(i, len(labels)):
        if labels[j] != labels[i]:
            return True
    return False


def get_next_change_index(labels: list[Label], i: int) -> int:
    for k in range(i, len(labels)):
        if labels[k] != labels[i]:
            return k
    raise ValueError(f"No transition in the future!")


def backward_prune(labels: list[Label], i: int) -> list[Label]:
    new_labels = list(labels)
    k = get_next_change_index(labels, i)
    for j in range(i, k):
        new_labels[j] = labels[k]
    return new_labels


def is_prunnable(labels: list[Label], i: int) -> bool:
    is_fp = is_forward_prunnable(labels, i)
    is_bp = is_backward_prunnable(labels, i)
    return is_fp or is_bp


def get_performance_hit(
        t: list[Transition],
        l1: list[Label],
        l2: list[Label],
        modes: list[torch.nn.Module],
        dt: float,
        ) -> float:
    perf_hits = list()

    for ti, l1i, l2i in zip(t, l1, l2):
        e1 = get_raw_error(ti, modes[l1i], dt)
        e2 = get_raw_error(ti, modes[l2i], dt)
        perf_hit = e2 - e1
        perf_hits.append(perf_hit)

    return max(perf_hits)


def prune(
        t: list[Transition],
        l: list[Label],
        i: int,
        modes: list[torch.nn.Module],
        dt: float,
        ) -> list[Label]:
    is_fp = is_forward_prunnable(l, i)
    is_bp = is_backward_prunnable(l, i)

    assert is_fp or is_bp

    if is_fp and not is_bp:
        return forward_prune(l, i)
    elif is_bp and not is_fp:
        return backward_prune(l, i)

    l_fp = forward_prune(l, i)
    l_bp = backward_prune(l, i)

    perf_hit_fp = get_performance_hit(t, l, l_fp, modes, dt)
    perf_hit_bp = get_performance_hit(t, l, l_bp, modes, dt)

    if perf_hit_fp < perf_hit_bp:
        return l_fp
    return l_bp


def _is_epsilon_prunnable(
        t: list[Transition],
        l: list[Label],
        i: int,
        modes: list[torch.nn.Module],
        dt: float,
        epsilon: float,
        ) -> bool:
    if not is_prunnable(l, i):
        return False

    l2 = prune(t, l, i, modes, dt)

    perf_hit = get_performance_hit(t, l, l2, modes, dt)

    return perf_hit < epsilon


def is_epsilon_prunnable(
        t: list[Transition],
        l: list[Label],
        modes: list[torch.nn.Module],
        dt: float,
        epsilon: float,
        ) -> bool:
    for i in range(len(t)):
        if _is_epsilon_prunnable(t, l, i, modes, dt, epsilon):
            return True
    return False


def greedy_epsilon_prune(
        t: list[Transition],
        l: list[Label],
        modes: list[torch.nn.Module],
        dt: float,
        epsilon: float,
        ) -> list[Label]:
    for i in range(len(t)):
        if _is_epsilon_prunnable(t, l, i, modes, dt, epsilon):
            l2 = prune(t, l, i, modes, dt)
            return l2
    raise ValueError("No epsilon-prunnable transition found!")


def get_label(
        transition: Transition,
        partition: list[StatePartitionItem],
        ) -> int:
    """Return the subset of the partition that contains the transition."""
    for i, subset in enumerate(partition):
        for subset_transition in subset.subset:
            if is_transition_equal(transition, subset_transition):
                return i
    raise ValueError("Transition is not in any subset!")


def get_labels(
        episode: list[Transition],
        partition: list[StatePartitionItem],
        ) -> list[Label]:
    """Helper function to assign a labels to each transition in the episode
    corresponding to the index of the subset of the partition in which the
    transition is."""
    labels = [
        get_label(transition=transition, partition=partition)
        for transition in episode
    ]
    return labels


def _get_greedily_prunned_partition(
        partition: list[StatePartitionItem],
        episode: list[Transition],
        error_tolerance: float,
        dt: float,
        ) -> list[StatePartitionItem]:
    """Helper function to prune a partition with respect to a single episode."""
    t = episode
    epsilon = error_tolerance
    modes = [
        item.local_model
        for item in partition
    ]
    labels = get_labels(
        episode=episode,
        partition=partition,
    )
    original_labels = list(labels)

    # Greedily prune transitions until there are no more transitions
    # to prune.
    while is_epsilon_prunnable(t, labels, modes, dt, epsilon):
        new_labels = greedy_epsilon_prune(t, labels, modes, dt, epsilon)
        perf_hit = get_performance_hit(t, original_labels, new_labels, modes, dt)
        if perf_hit > epsilon:
            break
        else:
            labels = new_labels

    new_subsets = [
        list()
        for _ in set(original_labels)
    ]

    # Assemble each new subset of the partition
    for subset_label in sorted(set(original_labels)):
        subset = list()
        for j, transition in enumerate(episode):
            label = labels[j]
            if label == subset_label:
                subset.append(transition)
        new_subsets[subset_label] = subset

    partition_items = [
        StatePartitionItem(
            local_model=item.local_model,
            subset=subset,
            hidden_sizes=item.hidden_sizes,
        )
        for item, subset in zip(partition, new_subsets)
    ]
    return partition_items


def get_greedily_prunned_partition(
        partition: list[StatePartitionItem],
        episodes: list[list[Transition]],
        error_tolerance: float,
        dt: float,
        ) -> list[StatePartitionItem]:
    """Reassign transitions to different subsets to minimize the
    number of transitions between subsets along the given episodes.

    All of the transitions in the episode must be in the partition.

    A sequence of transitions in the episode is moved from one subset
    to another if all of them are in the same subset originally and
    moving them induces at most `error_tolerance` prediction error

    The partition will have as many subsets, and each new subset
    `i` corresponds roughly to the same subset `i` from the old partition."""
    for episode in episodes:
        partition = _get_greedily_prunned_partition(
            partition=partition,
            episode=episode,
            error_tolerance=error_tolerance,
            dt=dt,
        )
    return partition
