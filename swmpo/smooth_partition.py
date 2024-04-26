"""Partition of a dataset of state transitions guided by synthesis of
local neural models and fuzzy sets."""
from swmpo.partition import StatePartitionItem
from swmpo.partition import get_sorted_partition
from swmpo.transition import Transition
from swmpo.model import get_relu_mlp
from dataclasses import dataclass
import random
import torch


@dataclass
class SmoothStatePartitionItem:
    local_model: torch.nn.Module
    membership_vector: torch.Tensor


def get_random_membership_vector(
        seed: str,
        size: int,
        ) -> torch.Tensor:
    """Return a random membership vector."""
    _random = random.Random(seed)
    vector = [
        2*_random.random()-1
        for _ in range(size)
    ]
    return torch.tensor(vector)


def get_train_model_output(
        X: torch.Tensor,
        membership_vectors: torch.Tensor,
        models: list[torch.nn.Module],
        ) -> torch.Tensor:
    """Return the output of the module with the highest membership value
    for each item in the batch."""
    chosen_models = membership_vectors.argmax(dim=0)
    Y = torch.stack([
        models[chosen_models[i]](X[i])
        for i in range(len(X))
    ])
    return Y


def get_equipartition_loss(membership_vectors: torch.Tensor) -> torch.Tensor:
    """Return the partition loss. The closest the partition is to an
    equally-sized partition, the lower the loss is."""
    P = membership_vectors
    n = P.size()[1]

    # Identify owner subset for every element
    owner_subset = membership_vectors.argmax(dim=0)

    # Compute smooth subset sizes
    zero = torch.tensor(0.0)
    smooth_sizes = torch.stack([
        sum([P[i][j] for j in range(n) if owner_subset[j] == i], start=zero)
        for i in range(len(P))
    ])

    # Loss is ratio of biggest subset to smallest subset
    score = torch.min(smooth_sizes)/torch.max(smooth_sizes)
    return 1 - score


def get_entropy_loss(membership_vectors: torch.Tensor) -> torch.Tensor:
    """Return the entropy of the given membership vectors."""
    x = membership_vectors.flatten().tanh()
    entropy = torch.sum(-x*x.log())
    return entropy


def get_transition_loss(membership_vectors: torch.Tensor) -> torch.Tensor:
    """Return the transition loss of the given membership vectors, penalizing
    membership change.

    This assumes the membership vectors are sorted over time and correspond
    to a single episode.
    """
    transition_costs = list()
    for i in range(len(membership_vectors)):
        for j in range(1, len(membership_vectors[i])):
            transition_cost = (membership_vectors[i][j] - membership_vectors[i])**2
            transition_costs.append(transition_cost)
    return torch.mean(torch.stack(transition_costs))


def get_partition_loss(membership_vectors: torch.Tensor) -> torch.Tensor:
    """Return the loss of how much the partition vectors look like a partition.
    All elements should be close to -1 or 1."""
    settines = (membership_vectors.abs()-1)**2
    return torch.mean(settines)


def loss_function(
        Y_predicted: torch.Tensor,
        Y_target: torch.Tensor,
        membership_vectors: torch.Tensor,
        ) -> torch.Tensor:
    """Return the loss of the smooth partition objective."""
    mse_loss = torch.nn.functional.mse_loss(Y_predicted, Y_target)
    equipartition_loss = get_equipartition_loss(membership_vectors)
    #entropy_loss = get_entropy_loss(membership_vectors)
    transition_loss = get_transition_loss(membership_vectors)
    partition_loss = get_partition_loss(membership_vectors)
    loss = 0.7*mse_loss.log() + 0.2*equipartition_loss + 0.02*transition_loss + 0.1*partition_loss
    return loss


def get_optimized_smooth_partition(
        transitions: list[Transition],
        hidden_sizes: list[int],
        learning_rate: float,
        iter_n: int,
        dt: float,
        size: int,
        seed: str,
        ) -> list[SmoothStatePartitionItem]:
    """Return the smooth subsets of a partition optimized with gradient descent."""
    _random = random.Random(seed)

    # Find size of the states
    state_size = len(transitions[0].source_state)
    action_size = len(transitions[0].action)
    input_size = state_size + action_size
    output_size = state_size

    # Initialize local models
    models = [
        get_relu_mlp(
            input_size=input_size,
            hidden_sizes=hidden_sizes,
            output_size=output_size,
            seed=str(_random.random()),
        )
        for _ in range(size)
    ]

    # Initialize subset vectors
    membership_vectors = torch.stack([
        get_random_membership_vector(
            seed=str(_random.random()),
            size=len(transitions),
        )
        for _ in range(size)
    ])
    membership_vectors.requires_grad_(True)

    # Initialize optimization algorithm
    parameters = [membership_vectors]
    for model in models:
        parameters.extend(model.parameters())
    optimizer = torch.optim.Adam(
        params=parameters,
        lr=learning_rate,
    )
    optimizer.zero_grad()

    # Build regression targets
    X_list = list()
    Y_target_list = list()
    for transition in transitions:
        x = torch.cat([transition.source_state, transition.action])
        X_list.append(x)
        target= transition.next_state
        Y_target_list.append(target)
    X = torch.stack(X_list).clone().detach()
    state_size = len(transitions[0].source_state)
    X_state = X[:, :state_size]
    Y_target = torch.stack(Y_target_list).clone().detach()


    # Run gradient descent
    for _ in range(iter_n):
        # Use entire dataset as batch for now
        batch = list(range(len(X)))
        batch_membership_vectors = membership_vectors[:, batch]

        # Step model. We are assuming data comes from an Euler-integrated
        # simulation: x_{t+1} = x_t + f(x)*dt
        # We want to approximate f(x)
        X_dot = get_train_model_output(X, batch_membership_vectors, models)
        Y_predicted = X_state + X_dot*dt
        loss = loss_function(
            Y_predicted,
            Y_target,
            membership_vectors=batch_membership_vectors,
        )
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        print(_, membership_vectors[:, 10])

    # Assemble partition items
    partition = list[SmoothStatePartitionItem]()
    for i in range(size):
        partition_item = SmoothStatePartitionItem(
            local_model=models[i],
            membership_vector=membership_vectors[i],
        )
        partition.append(partition_item)
    return partition


def get_partition_smooth(
        episodes: list[list[Transition]],
        hidden_sizes: list[int],
        learning_rate: float,
        optimization_iter_n: int,
        dt: float,
        size: int,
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

    # Optimize smooth partition
    smooth_partition = get_optimized_smooth_partition(
        transitions=transitions,
        hidden_sizes=hidden_sizes,
        learning_rate=learning_rate,
        iter_n=optimization_iter_n,
        dt=dt,
        size=size,
        seed=str(_random.random()),
    )

    # Harden partition
    state_partition = list[StatePartitionItem]()
    P = torch.stack([
        smooth_partition[i].membership_vector
        for i in range(len(smooth_partition))
    ])
    for i, subset in enumerate(smooth_partition):
        modelled_transitions = list()
        for j in range(len(transitions)):
            if P[i][j].equal(P[:, j].max()):
                modelled_transitions.append(transitions[j])

        partition_item = StatePartitionItem(
            local_model=subset.local_model,
            subset=modelled_transitions,
        )
        state_partition.append(partition_item)

    for i, item in enumerate(state_partition):
        print(f"Subset {i} size: {len(item.subset)}")

    # Sort state partition so that the first item contains the first
    # transition of the episodes
    state_partition = get_sorted_partition(
        episodes=episodes,
        partition=state_partition,
    )

    # Assemble state partition
    return state_partition
