"""Partition of a dataset of state transitions guided by synthesis of local
neural models that weights samples for a model by the error of the other
models."""
from swmpo.transition import Transition
from swmpo.model import get_input_output_size, get_raw_error
from swmpo.partition import StatePartitionItem
from swmpo.partition import get_sorted_partition
from swmpo.model import get_relu_mlp
from dataclasses import dataclass
import random
import torch


def get_model_weights(
        errors_per_model: torch.Tensor,
        ) -> torch.Tensor:
    """Helper function to compute the error weight for every model
    in the ensemble.

    Samples for which no model performs well get weighted more.

    Input `errors_per_model` is of size `(model_n, datapoints_n)`.

    Output is of size `(model_n, datapoints_n)`.
    """
    # Compute minimum error for each data point
    # This is of size (datapoints_n,)
    min_errors = errors_per_model.min(dim=0).values

    # Compute the error weight for each model and data point
    #
    # (In this comment model indices are `i` and data point indices are `j`)
    #
    # What we want is:
    # output[i, j] = min(errors_per_model[:, j]) * 1/errors_per_model[i, j]
    #
    # Now, torch.mul(input, other) has the following semantics:
    #     out_i = input_i * other_i
    #
    # Because errors_per_model^T[i] is a tensor, we can do
    #     error_weights[j, i] = min_errors[j] * 1/errors_per_model^T[j, i]
    # Now error_weights organizes data in the form (datapoint_n, model_n),
    # so our desired output is error_weights.transpose()
    error_weights = torch.mul(
        min_errors.unsqueeze(1),
        1/errors_per_model.transpose(0, 1),
    )
    return error_weights.transpose(0, 1)


def get_loss(
        errors_per_model: torch.Tensor,
        iter_i: int,
        ) -> torch.Tensor:
    """Helper function to compute the weighted error for the given model.
    Samples for which no model performs well get weighted more.

    - errors_per_model is of size `(model_n, datapoints_n)`.
    """
    weights = get_model_weights(errors_per_model).detach()
    weights = weights**(8)
    weighted_errors = torch.mul(weights, errors_per_model)
    return torch.mean(weighted_errors.flatten())


def get_subsets(
    local_models: list[torch.nn.Module],
    transitions: list[Transition],
    dt: float,
) -> list[list[Transition]]:
    """Helper function to partition the dataset according to the given local
    models, assigning each transition to the subset of the model
    with the lowest prediction error."""
    # Get errors of each model in each transition
    errors = [
        [
            get_raw_error(
                transition=transitions[j],
                model=local_models[i],
                dt=dt,
            )
            for j in range(len(transitions))
        ]
        for i in range(len(local_models))
    ]

    subsets = list()
    for i in range(len(local_models)):
        # Find the transitions that this model performs best in
        model_subset = list()
        for j in range(len(transitions)):
            # Get error
            min_error_i = min(
                list(range(len(local_models))),
                key=lambda ip: errors[ip][j],
            )
            if i == min_error_i:
                model_subset.append(transitions[j])
        subsets.append(model_subset)
    return subsets


@dataclass
class OptimizationResult:
    partition: list[StatePartitionItem]
    loss_log: list[float]


def get_optimized_error_partition(
        transitions: list[Transition],
        hidden_sizes: list[int],
        learning_rate: float,
        iter_n: int,
        dt: float,
        size: int,
        seed: str,
        batch_size: int,
        device: str,
        verbose: bool,
        ) -> OptimizationResult:
    """Helper function to optimize the partition ensemble by error weighting."""
    _random = random.Random(seed)

    # Find size of the states
    input_size, output_size = get_input_output_size(transitions[0])

    # Initialize local models
    models = [
        get_relu_mlp(
            input_size=input_size,
            hidden_sizes=hidden_sizes,
            output_size=output_size,
            seed=str(_random.random()),
        ).to(device).train(True)
        for _ in range(size)
    ]

    # Initialize optimization algorithm
    parameters = list()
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
        target = transition.next_state
        Y_target_list.append(target)
    X = torch.stack(X_list).clone().detach()
    state_size = len(transitions[0].source_state)
    X_state = X[:, :state_size]
    Y_target = torch.stack(Y_target_list).clone().detach()

    # Run gradient descent
    loss_log = list()
    indices = list(range(len(X)))
    for iter_i in range(iter_n):
        # Sample batch
        batch_is = _random.sample(
            indices,
            k=min(len(indices), batch_size),
        )
        X_batch = X[batch_is]
        X_state_batch = X_state[batch_is]
        Y_target_batch = Y_target[batch_is]
        X_batch = X_batch.to(device=device)
        X_state_batch = X_state_batch.to(device=device)
        Y_target_batch = Y_target_batch.to(device=device)

        # Step model. We are assuming data comes from an Euler-integrated
        # simulation: x_{t+1} = x_t + f(x)*dt
        # We want to approximate f(x)
        X_dot_per_model = [
            models[i](X_batch)
            for i in range(len(models))
        ]
        Y_predicted_per_model = [
            X_state_batch + X_dot_per_model[i]*dt
            for i in range(len(models))
        ]

        # Get model errors
        errors_per_model = torch.stack([
            (Y_predicted_per_model[i] - Y_target_batch).norm(dim=1)
            for i in range(len(models))
        ])

        # Aggregate weighted errors
        loss = get_loss(errors_per_model, iter_i)

        # Step optimization algorithm
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Log losses
        loss_log.append(loss.item())

        if verbose:
            print(f"[get_optimized_error_partition] Iter: {iter_i}; Loss: {loss.item()}")

    models = [
        model.to(device="cpu").eval()
        for model in models
    ]

    # Assemble partition items
    partition = list[StatePartitionItem]()
    subsets = get_subsets(
        local_models=models,
        transitions=transitions,
        dt=dt,
    )
    for i in range(size):
        partition_item = StatePartitionItem(
            local_model=models[i],
            subset=subsets[i],
            hidden_sizes=hidden_sizes,
        )
        partition.append(partition_item)

    optimization_result = OptimizationResult(
        partition=partition,
        loss_log=loss_log,
    )
    return optimization_result


def get_partition_biased_by_errors(
        episodes: list[list[Transition]],
        hidden_sizes: list[int],
        learning_rate: float,
        optimization_iter_n: int,
        dt: float,
        size: int,
        seed: str,
        batch_size: int,
        device: str,
        verbose: bool,
        ) -> OptimizationResult:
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
    optimization_result = get_optimized_error_partition(
        transitions=transitions,
        hidden_sizes=hidden_sizes,
        learning_rate=learning_rate,
        iter_n=optimization_iter_n,
        dt=dt,
        size=size,
        verbose=verbose,
        batch_size=batch_size,
        device=device,
        seed=str(_random.random()),
    )

    # Sort state partition so that the first item contains the first
    # transition of the episodes
    state_partition = get_sorted_partition(
        episodes=episodes,
        partition=optimization_result.partition,
    )

    optimization_result = OptimizationResult(
        partition=state_partition,
        loss_log=optimization_result.loss_log,
    )
    return optimization_result
