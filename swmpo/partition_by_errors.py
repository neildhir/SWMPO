"""Partition of a dataset of state transitions guided by synthesis of local
neural models that weights samples for a model by the error of the other
models."""
from swmpo.transition import Transition
from swmpo.model import get_input_output_size
from swmpo.partition import StatePartitionItem
from swmpo.partition import get_sorted_partition
from swmpo.model import get_relu_mlp
from dataclasses import dataclass
from sklearn.cluster import KMeans
import random
import torch
import numpy as np


@dataclass
class OptimizationResult:
    partition: list[StatePartitionItem]
    loss_log: list[float]


def get_optimized_model(
        transitions: list[Transition],
        input_size: int,
        output_size: int,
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



    # Initialize local models
    model = get_relu_mlp(
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        output_size=output_size,
        seed=str(_random.random()),
    ).to(device).train(True)

    if len(transitions) == 0:
        return model.eval()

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

        # Sample batch
        i = _random.sample(indices, k=1)[0]
        batch_is = list(range(min(i, len(indices)-2), min(len(indices), i+batch_size)))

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

    return model.eval()


@dataclass
class AutoEncoder:
    encoder: torch.nn.Module
    decoder: torch.nn.Module
    loss_log: list[float]


def prune_short_transitions(
    modes: list[int],
) -> list[int]:
    """Prune short transitions."""
    # Credit: maxine perroni-scharf
    new_modes = list()
    for i, label in enumerate(modes):
        # Do not prune the ends
        new_mode: int
        if i == 0:
            new_mode = label
        elif i == len(modes) - 1:
            new_mode = label
        else:
            prev_label = modes[i-1]
            next_label = modes[i+1]
            if prev_label == next_label:
                new_mode = prev_label
            else:
                new_mode = label
        new_modes.append(new_mode)
    return new_modes


def get_clusters(
    autoencoder: AutoEncoder,
    trajectories: list[list[Transition]],
    cluster_n: int,
) -> list[set[tuple[int, int]]]:
    """Partition the given dataset of transitions into disjoint subsets.
    The returned sets contain the indices of the transitions in the set."""
    # Bookkeeping
    vector_indices = list[tuple[int, int]]()
    location_index = dict()
    for i, trajectory in enumerate(trajectories):
        for j, transition in enumerate(trajectory):
            location = (i, j)
            index = len(vector_indices)
            vector_indices.append(location)
            location_index[location] = index

    # Get the latent vector for each transition
    encoded_vectors = list()
    for i, trajectory in enumerate(trajectories):
        for j, transition in enumerate(trajectory):
            raw_vector = torch.cat([
                transition.source_state,
                transition.action,
                transition.next_state,
            ])
            encoded_vector = autoencoder.encoder(raw_vector.unsqueeze(0)).squeeze()
            encoded_vectors.append(encoded_vector)

    # Cluster latent vectors
    kmeans = KMeans(
        n_clusters=cluster_n,
    )

    X = torch.stack(encoded_vectors).detach().numpy()
    labels = kmeans.fit_predict(X)
    centroids = kmeans.cluster_centers_


    # Calculate distances to centroids
    distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)

    
    thresholds = [[] for _ in range(cluster_n)]    
    num_in_cluster = [0, 0, 0, 0, 0]
    
    #do this instead but make the distance_thresholds to be the average + 2*std

    for i, label in enumerate(labels):
        distance = distances[i, label]
        thresholds[label].append(distance)
        num_in_cluster[label] += 1

    distance_thresholds = [np.mean(threshold) + np.std(threshold) for threshold in thresholds]

    d = []

    for i, label in enumerate(labels):

        distance_threshold = distance_thresholds[label]    

        if distances[i, label] > distance_threshold:


            labels[i] = 5


    # Prune short transitions
    new_labels = list(labels)
    for i, trajectory in enumerate(trajectories):
        # Reconstruct sequence of assigned modes
        modes = list()
        for j, transition in enumerate(trajectory):
            location = (i, j)
            index = location_index[location]
            mode = labels[index]
            modes.append(mode)

        # Prune sequence of modes until convergence
        new_modes = prune_short_transitions(modes)
        while tuple(new_modes) != tuple(modes):
            modes = new_modes
            new_modes = prune_short_transitions(new_modes)
        print(new_modes)

        # Add new labels
        for j, new_mode in enumerate(new_modes):
            location = (i, j)
            index = location_index[location]
            new_labels[index] = new_mode
    labels = new_labels

    # Assemble clusters
    clusters = [
        set[tuple[int, int]]()
        for _ in range(cluster_n + 1)
    ]
    for i, cluster_i in enumerate(labels):
        location = vector_indices[i]
        clusters[cluster_i].add(location)



    return clusters



def get_autoencoder(
        trajectories: list[list[Transition]],
        hidden_sizes: list[int],
        latent_size: int,
        learning_rate: float,
        iter_n: int,
        seed: str,
        batch_size: int,
        device: str,
        verbose: bool,
) -> AutoEncoder:
    """Return an autoencoder optimized on the given dataset of transitions."""
    _random = random.Random(seed)

    # Flatten transitions
    transitions = [
        transition
        for episode in trajectories
        for transition in episode
    ]


    # Find size of the states
    input_size, output_size = get_input_output_size(transitions[0])
    data_size = input_size + output_size

    # Initialize local models
    encoder = get_relu_mlp(
        input_size=data_size,
        hidden_sizes=hidden_sizes,
        output_size=latent_size,
        seed=str(_random.random()),
    ).to(device).train(True)
    decoder = get_relu_mlp(
        input_size=latent_size,
        hidden_sizes=hidden_sizes,
        output_size=data_size,
        seed=str(_random.random()),
    ).to(device).train(True)

    # Initialize optimization algorithm
    parameters = list()
    parameters.extend(encoder.parameters())
    parameters.extend(decoder.parameters())
    optimizer = torch.optim.Adam(
        params=parameters,
        lr=learning_rate,
    )
    optimizer.zero_grad()

    # Build regression targets
    X_list = list()
    for transition in transitions:
        x = torch.cat([
            transition.source_state,
            transition.action,
            transition.next_state,
        ])
        X_list.append(x)
    X = torch.stack(X_list).clone().detach()

    # Run gradient descent
    loss_log = list()
    indices = list(range(len(X)))
    for iter_i in range(iter_n):

        # Sample batch
        batch_is = _random.sample(indices, k=min(batch_size, len(indices)))

        X_batch = X[batch_is]
        Y_target_batch = X_batch.to(device=device)

        # Get autoencoder output
        Y_predicted = decoder(encoder(X_batch))

        # Get model errors
        errors = (Y_predicted - Y_target_batch).norm(dim=1)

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

    autoencoder = AutoEncoder(
        encoder=encoder.eval(),
        decoder=decoder.eval(),
        loss_log=loss_log,
    )
    return autoencoder



def get_optimized_error_partition(
        trajectories: list[list[Transition]],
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

    # Train autoencoder
    autoencoder = get_autoencoder(
        trajectories=trajectories,
        hidden_sizes=hidden_sizes,
        learning_rate=learning_rate,
        latent_size=8,  # TODO: parametrize
        iter_n=iter_n,
        seed=str(_random.random()),
        batch_size=batch_size,
        device=device,
        verbose=verbose,
    )

    # Cluster latent state
    clusters = get_clusters(
        autoencoder=autoencoder,
        trajectories=trajectories,
        cluster_n=size,
    )

    for cluster in clusters:
        if len(cluster) > 0:
            subset = [
            trajectories[i][j]
            for (i, j) in cluster
        ]
            input_size, output_size = get_input_output_size(subset[0])



    # Assemble partition items
    partition = list[StatePartitionItem]()
    for cluster in clusters[:-1]:
        subset = [
            trajectories[i][j]
            for (i, j) in cluster
        ]



        model = get_optimized_model(
            transitions=subset,
            input_size=input_size,
            output_size=output_size,
            hidden_sizes=hidden_sizes,
            learning_rate=learning_rate,
            iter_n=iter_n,
            dt=dt,
            seed=str(_random.random()),
            batch_size=batch_size,
            device=device,
            verbose=verbose,
        )
        partition_item = StatePartitionItem(
            local_model=model,
            subset=subset,
            hidden_sizes=hidden_sizes,
        )
        partition.append(partition_item)

    #reclassify bad data
    
    bad_subset = [
            trajectories[i][j]
            for (i, j) in clusters[-1]
        ]

    print(len(bad_subset))
    print("length of bad subset")

    #for each trajectory in clusters[-1], see which model performs the best for it and add it to the partition item
    for point in bad_subset:

        best_model = None
        best_loss = float('inf')
        best_i = 0
        for i, item in enumerate(partition):
            model = item.local_model

            #classify the point using the model
            transition = point
            X_list = list()
            Y_target_list = list()
            x = torch.cat([transition.source_state, transition.action])
            X_list.append(x)
            target = transition.next_state
            Y_target_list.append(target)
            X = torch.stack(X_list).clone().detach()
            Y_target = torch.stack(Y_target_list).clone().detach()
            X = X.to(device=device)
            Y_target = Y_target.to(device=device)
            X_state = X[:, :input_size]
            Y_predicted = model(X)
            errors = (Y_predicted - Y_target).norm(dim=1)
            loss = errors.mean()
            print(loss)

            if loss < best_loss:
                best_loss = loss
                best_model = model
                best_i = i

        #add the point to the best model
        partition[best_i].subset.append(point)


        #print which partition we are adding to
        print("adding to" + str(best_i))

    new_partition = partition

    #Optional, retrain with bad data included:
    '''
    new_partition = list[StatePartitionItem]()
    for item in partition:
        subset = item.subset


        model = get_optimized_model(
            transitions=subset,
            input_size=input_size,
            output_size=output_size,
            hidden_sizes=hidden_sizes,
            learning_rate=learning_rate,
            iter_n=iter_n,
            dt=dt,
            seed=str(_random.random()),
            batch_size=batch_size,
            device=device,
            verbose=verbose,
        )
        new_partition_item = StatePartitionItem(
            local_model=model,
            subset=subset,
            hidden_sizes=hidden_sizes,
        )
        new_partition.append(new_partition_item)

    
    '''


    # Assemble result
    #TODO USE CORRECT LOSS LOG
    loss_log = autoencoder.loss_log
    optimization_result = OptimizationResult(
        partition=new_partition,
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

    # Optimize smooth partition
    optimization_result = get_optimized_error_partition(
        trajectories=episodes,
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
