"""Partition of a dataset of state transitions guided by synthesis of local
neural models that weights samples for a model by the error of the other
models."""
import math
from swmpo.transition import Transition
from swmpo.model import get_input_output_size, get_raw_error
from swmpo.partition import StatePartitionItem
from swmpo.partition import get_sorted_partition
from swmpo.model import get_relu_mlp
from dataclasses import dataclass
import statistics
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

    ## DEBUG: smooth weights. This assumes a single trajectory and
    ## ordered errors per model.
    #window_size = 5
    #new_weights = torch.zeros_like(weights)
    #for model_i in range(len(weights)):
    #    for data_i in range(len(weights[model_i])):
    #        window_start = max(0, data_i-window_size//2)
    #        window_end = min(len(weights[model_i]), data_i+window_size//2)
    #        window = weights[model_i][window_start:window_end]
    #        window_average = window.mean()
    #        new_weights[model_i][data_i] = window_average
    #weights = new_weights.detach()
    #weights = weights.softmax(0)
    ## /DEBUG

    errors_per_model = torch.log(errors_per_model)

    weighted_errors = torch.mul(weights, errors_per_model)
    return weighted_errors.flatten().mean()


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


def _get_optimized_model(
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

        ## DEBUG: sample consecutive datapoints
        #i = _random.sample(indices, k=1)[0]
        #batch_is = list(range(min(i, len(indices)-2), min(len(indices), i+batch_size)))
        ## /DEBUG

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


def get_optimized_model(
        transitions: list[Transition],
        hidden_sizes: list[int],
        learning_rate: float,
        iter_n: int,
        dt: float,
        seed: str,
        batch_size: int,
        device: str,
        verbose: bool,
        ) -> torch.nn.Module:
    """Helper function to optimize the partition ensemble by error weighting."""
    _random = random.Random(seed)

    # Find size of the states
    input_size, output_size = get_input_output_size(transitions[0])

    # Initialize local models
    model = get_relu_mlp(
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        output_size=output_size,
        seed=str(_random.random()),
    ).to(device).train(True)

    # Initialize optimization algorithm
    parameters = list()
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
        # Do entire dataset as batch
        batch_is = list(indices)

        ## DEBUG: sample consecutive datapoints
        #i = _random.sample(indices, k=1)[0]
        #batch_is = list(range(min(i, len(indices)-2), min(len(indices), i+batch_size)))
        ## /DEBUG

        X_batch = X[batch_is]
        X_state_batch = X_state[batch_is]
        Y_target_batch = Y_target[batch_is]
        X_batch = X_batch.to(device=device)
        X_state_batch = X_state_batch.to(device=device)
        Y_target_batch = Y_target_batch.to(device=device)

        # Step model. We are assuming data comes from an Euler-integrated
        # simulation: x_{t+1} = x_t + f(x)*dt
        # We want to approximate f(x)
        X_dot = model(X_batch)
        Y_predicted_per_model = X_state_batch + X_dot*dt

        # Get model errors
        errors = (Y_predicted_per_model - Y_target_batch).norm(dim=1)

        # Aggregate weighted errors
        loss = errors.mean()

        # Step optimization algorithm
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Log losses
        loss_log.append(loss.item())

        if verbose:
            print(f"[get_optimized_error_partition] Iter: {iter_i}; Loss: {loss.item()}")

    return model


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
    # Assume we are given a single trajectory
    # TODO: this should be renamed in the signature to avoid ambiguity
    trajectory = transitions

    buckets = [
        set[int]()
        for _ in range(size)
    ]

    _random = random.Random(seed)

    # Assemble models
    live_models: list[None | torch.nn.Module] = [
        None
        for _ in range(size)
    ]

    # Helper function
    def get_trained_model(bucket: set[int]) -> torch.nn.Module:
        # Identify dataset
        bucket_transitions = [
            transitions[i]
            for i in bucket
        ]

        # Train model
        model = get_optimized_model(
            transitions=bucket_transitions,
            hidden_sizes=hidden_sizes,
            learning_rate=learning_rate,
            iter_n=iter_n,
            dt=dt,
            seed=seed,
            batch_size=batch_size,
            device=device,
            verbose=False,
        )
        return model

    def get_threshold(
            trained_model: torch.nn.Module,
            bucket: set[int]
        ) -> float:
        """Get the threshold loss for this model over this subset of the
        data."""
        # Get the loss over each datapoint
        transitions = [
            trajectory[t]
            for t in bucket
        ]
        losses = [
            get_raw_error(transition, trained_model, dt=dt)
            for transition in transitions
        ]

        if len(losses) == 0:
            return math.inf

        # Compute the threshold
        mean = statistics.mean(losses)
        if len(losses) < 2:
            threshold = mean + 0.1
        else:
            stdev = statistics.stdev(losses)
            threshold = mean + 2*stdev
        return threshold

    # Iterate over the trajectory
    current_model = 0
    current_window_len = 0
    for t in range(len(trajectory)):
        print(f"Optimizing on t={t}/{len(trajectory)}")
        print(f"Current model: {current_model}")
        # We assume current transition is in the dataset
        current_bucket = list(sorted(buckets[current_model]))
        bucket_dataset = set(current_bucket) | set([t])

        # Train current model on the bucket
        model = get_trained_model(bucket_dataset)

        # Decide if we need to change models using the loss of the
        # last element
        last_loss = get_raw_error(
            transition=trajectory[t],
            model=model,
            dt=dt,
        )
        print(f"Loss of current model on t: {last_loss}")

        # Compute the threshold
        threshold = get_threshold(model, set(current_bucket))
        print(f"Threshold: {threshold}")

        # Avoid erratic transitions
        next_model: int
        #if last_loss <= threshold and can_change:
        if last_loss <= threshold or current_window_len < 10:
            # We don't have to change models
            next_model = current_model
            current_window_len += 1

            # Cache current model
            live_models[current_model] = model
        else:
            # We have to change model. Decide which model to change to.
            current_window_len = 0

            # Test every existing model on the current transition
            model_losses = list[tuple[int, float]]()
            for i, candidate_model in enumerate(live_models):
                if candidate_model is None:
                    continue
                if i == current_model:
                    continue
                loss = get_raw_error(
                    transition=trajectory[t],
                    model=model,
                    dt=dt,
                )
                model_losses.append((i, loss))

            empty_models = [
                i
                for i in range(size)
                if live_models[i] is None
            ]
            if len(model_losses) == 0:
                # If there are no other initialized models yet, change to the
                # first empty model
                next_model = empty_models[0]
            elif min([l for _, l in model_losses]) < threshold:
                # Else, if there is a model that has good performance,
                # assign it to that model
                next_model = min(model_losses, key=lambda il: il[1])[0]
            elif len(empty_models) > 0:
                # Else, all models have bad performance and there is an
                # empty model. Assign it to an empty model.
                next_model = empty_models[0]
            else:
                # Else, there are no empty models nor acceptable models. Assign
                # it to the best performing model.
                next_model = min(model_losses, key=lambda il: il[1])[0]

        # Add it the transition to the bucket of the model
        buckets[next_model].add(t)

        # Update current model
        current_model = next_model

    # Assemble partition items
    partition = list[StatePartitionItem]()
    for i in range(size):
        if len(buckets[i]) == 0:
            continue

        # Build and train final models
        model = get_trained_model(buckets[i])
        subset = [
            transitions[t]
            for t in buckets[i]
        ]
        partition_item = StatePartitionItem(
            local_model=model,
            subset=subset,
            hidden_sizes=hidden_sizes,
        )
        partition.append(partition_item)

    loss_log = list()  # TODO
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
    # DEBUG TEMP while I experiment with temporal dependencies
    assert len(episodes) == 1
    transitions = episodes[0]
    # /DEBUG

    # Flatten transitions
    #transitions = [
    #    transition
    #    for episode in episodes
    #    for transition in episode
    #]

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
