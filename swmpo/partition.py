"""Partition of a dataset of state transitions guided by synthesis of
local neural models."""
from dataclasses import dataclass
from swmpo.transition import Transition
from swmpo.transition import get_vector
from swmpo.model import get_input_output_size
from swmpo.transition_normalization import VectorStats
from swmpo.transition_normalization import get_vector_stats
from swmpo.transition_normalization import get_normalized_vector
from swmpo.transition_prunning.island_prunning import prune_short_transitions
from swmpo.model import get_relu_mlp
from sklearn.preprocessing import StandardScaler
from functools import cached_property
import sklearn.cluster
import random
import torch
from torch.distributions.multivariate_normal import MultivariateNormal
import umap

# Avoid pytorch from doing threading. This is so that the script doesn't
# take over the computer's resources. You can remove these lines if not running
# on a lab computer.
torch.set_num_threads(1)


@dataclass
class StatePartitionItem:
    """A partition of a dataset of partitions."""
    local_model: torch.nn.Module
    subset: list[Transition]
    hidden_sizes: list[int]

    @cached_property
    def transition_vectors_as_set_of_tuples(self) -> set[tuple[float, ...]]:
        vectors = set[tuple[float, ...]]()
        for transition2 in self.subset:
            x = get_vector(transition2.source_state, transition2.action)
            vectors.add(tuple(x.tolist()))
        return vectors


class PartitionSortingError(Exception):
    pass


def item_contains_transition(
        item: StatePartitionItem,
        transition: Transition,
        ) -> bool:
    """Return whether the transition appears
    in the partition item."""
    x = tuple(get_vector(transition.source_state, transition.action).tolist())
    return x in item.transition_vectors_as_set_of_tuples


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
    occurrences = [
        initial_transition
        for initial_transition in initial_transitions
        if item_contains_transition(
            item=item,
            transition=initial_transition
        )
    ]
    return len(occurrences)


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


def get_partition_modes(
    trajectory: list[Transition],
    partition: list[StatePartitionItem],
) -> list[int]:
    """Return the list of indices of each transition in the trajectory."""
    modes = list()
    for transition in trajectory:
        index = None
        for i, item in enumerate(partition):
            if item_contains_transition(item, transition):
                index = i
        assert index is not None, "Partition doesn't contain transition!"
        modes.append(index)
    return modes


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
    """Helper function to optimize the partition ensemble by error
    weighting."""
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

        # Sample batch
        i = _random.sample(indices, k=1)[0]
        batch_is = list(
            range(min(i, len(indices)-2), min(len(indices), i+batch_size))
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

    return model.eval().cpu()


@dataclass
class AutoEncoder:
    encoder: torch.nn.Module
    decoder: torch.nn.Module
    encoder_normalization: VectorStats
    decoder_normalization: VectorStats
    loss_log: list[float]


def get_embedded_transition(
    transition: Transition,
    autoencoder: AutoEncoder,
    device: str,
) -> list[float]:
    """Get the embedded representation of the given transition."""
    raw_vector = torch.cat([
        transition.source_state,
        transition.action,
        # transition.next_state,
    ])
    norm_vector = get_normalized_vector(
        raw_vector,
        autoencoder.encoder_normalization,
    ).to(device)
    encoded_vector = autoencoder.encoder(norm_vector.unsqueeze(0)).squeeze()
    return encoded_vector.detach().cpu().numpy().tolist()


def get_clusters(
    autoencoder: AutoEncoder,
    trajectories: list[list[Transition]],
    cluster_n: int,
    min_island_size: int,
    dimensionality_reduce: int | None,
    device: str,
) -> list[set[tuple[int, int]]]:
    """Partition the given dataset of transitions into disjoint subsets.
    The returned sets contain the indices of the transitions in the set."""
    # Bookkeeping
    vector_indices = list[tuple[int, int]]()
    location_index = dict()
    for i, trajectory in enumerate(trajectories):
        for j, _ in enumerate(trajectory):
            location = (i, j)
            index = len(vector_indices)
            vector_indices.append(location)
            location_index[location] = index

    # Get the latent vector for each transition
    encoded_vectors = list()
    for trajectory in trajectories:
        for transition in trajectory:
            embedding = get_embedded_transition(
                transition,
                autoencoder=autoencoder,
                device=device,
            )
            encoded_vectors.append(embedding)
    X = torch.tensor(encoded_vectors)

    # Normalize embeddings
    X = StandardScaler().fit_transform(X)
    if dimensionality_reduce is not None:
        reducer = umap.UMAP(n_components=dimensionality_reduce)
        X = reducer.fit_transform(X)

    # Cluster latent vectors
    cluster = sklearn.cluster.KMeans(
        n_clusters=cluster_n,
    )
    labels = cluster.fit_predict(X)

    for trajectory in trajectories:
        assert len(trajectory) > 0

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

        # Prune sequence of modes
        new_modes = prune_short_transitions(modes, min_island_size)

        # Add new labels
        for j, new_mode in enumerate(new_modes):
            location = (i, j)
            index = location_index[location]
            new_labels[index] = new_mode
    labels = new_labels

    # Assemble clusters
    clusters = [
        set[tuple[int, int]]()
        for _ in range(cluster_n)
    ]
    for i, cluster_i in enumerate(labels):
        location = vector_indices[i]
        clusters[cluster_i].add(location)

    # Remove empty clusters
    clusters = [
        cluster
        for cluster in clusters
        if len(cluster) > 0
    ]
    return clusters


def get_mean_information_content(
    X: torch.tensor,  # shape (vector_n, feature_n)
) -> torch.Tensor:
    """Return the mean information content of the given set of vectors
    with respect to a multi-variate Gaussian distribution centered at 0
    with unit variance.

    We assume features are independent.
    """
    # Get the log probability of each vector
    _, feature_n = X.size()
    loc = torch.zeros((feature_n,))
    scale = torch.ones((feature_n,))
    # Because we assume the variables are independent, then we use
    # a diagonal covariance matrix
    covariance_matrix = torch.diag(scale)
    n = MultivariateNormal(
        loc=loc,
        covariance_matrix=covariance_matrix,
    )
    log_probs = torch.stack([
        n.log_prob(vector)
        for vector in X
    ])
    return (-log_probs).sum().mean()


def get_distribution(X: torch.Tensor) -> MultivariateNormal:
    """Return the Gaussian that maximizes the likelihood of the given
    list of vectors. X is assumed to be of shape (sample_n, feature_n).

    (This assumes variables
    """
    sample_n, feature_n = X.size()
    features = X.T
    feature_stdevs, feature_means = torch.std_mean(features, dim=1)

    ## HACK: make sure features don't have zero stdev
    #for i in range(len(feature_stdevs)):
    #    if not feature_stdevs[i].is_nonzero():
    #        print("[get_distribution] Feature with zero stdev!")
    #        feature_stdevs[i] = torch.tensor(0.0001)
    ## /HACk

    # Because we assume the variables are independent, then we use
    # a diagonal covariance matrix
    covariance_matrix = torch.diag(feature_stdevs)

    assert tuple(feature_means.size()) == (feature_n,)
    assert tuple(covariance_matrix.size()) == (feature_n, feature_n)
    n = MultivariateNormal(
        loc=feature_means,
        covariance_matrix=covariance_matrix,
    )
    return n


def get_mutual_information(
    X: torch.Tensor,
    Y: torch.Tensor,
) -> torch.Tensor:
    """Approximate the mutual information between X and Y.

    This assumes that the distributions P_X, P_Y and P_(X, Y) are
    Gaussians.

    X and Y are assumed to be of shape (sample_n, features1_n) and
    (sample_n, features2_n) respectively.
    """
    # Characterize P(X, Y), P(X) and P(Y)
    PX = get_distribution(X)
    PY = get_distribution(Y)
    XY = torch.cat([X, Y], dim=1)
    PXY = get_distribution(XY)

    # Formula is
    # I(X, Y) = \int x in X \int y in Y P(x, y) * log(P(x, y)/(P(x)*P(y))) dxdy
    #         = \int x in X \int y in Y P(x, y) * (log(P(x, y)) - log(P(x)*log(P(y)))) dxdy
    #         = \int x in X \int y in Y P(x, y) * (log(P(x, y)) - (log(P(x)) + log(P(y)))) dxdy
    #
    # Making \int and log(P(-)) notation more concise
    #
    #         = int x int y  P(x, y) * (logP(x, y) - (logP(x) + logP(y))) dxdy
    #         = int x int y  P(x, y) * (logP(x, y) - logP(x) - logP(y)) dxdy
    log_pX = PX.log_prob(X)
    log_pY = PY.log_prob(Y)

    # Speed
    pos = dict()
    allpairs = list()
    for i, x in enumerate(X):
        for j, y in enumerate(Y):
            pos[(i, j)] = len(allpairs)
            allpairs.append(torch.cat([x, y]))
    log_pXY = PXY.log_prob(torch.stack(allpairs))
    # /Speed

    summands = list()
    for i, _ in enumerate(X):
        log_px = log_pX[i]
        for j, _ in enumerate(Y):
            log_py = log_pY[j]
            log_pxy = log_pXY[pos[(i, j)]]
            pxy = log_pxy.exp()
            summand = pxy * (log_pxy - log_px - log_py)
            summands.append(summand)

    return torch.mean(torch.stack(summands))


def get_predictive_residual_encoder(
    trajectories: list[list[Transition]],
    hidden_sizes: list[int],
    latent_size: int,
    learning_rate: float,
    iter_n: int,
    dt: float,
    seed: str,
    batch_size: int,
    information_content_regularization_scale: float,
    mutual_information_content_regularization_scale: float,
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
    state_size = len(transitions[0].source_state)
    action_size = len(transitions[0].action)

    # Initialize local models
    encoder = get_relu_mlp(
        input_size=state_size+action_size,
        hidden_sizes=hidden_sizes,
        output_size=latent_size,
        seed=str(_random.random()),
    ).to(device).train(True)
    decoder = get_relu_mlp(
        input_size=latent_size+action_size,
        hidden_sizes=hidden_sizes,
        output_size=state_size,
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
    Y_list = list()
    U_list = list()
    for transition in transitions:
        x = torch.cat([transition.source_state, transition.action])
        X_list.append(x.tolist())
        U_list.append(transition.action.tolist())
        target = (transition.next_state - transition.source_state)/dt
        Y_list.append(target.tolist())

    encoder_normalization = get_vector_stats(X_list)
    decoder_normalization = get_vector_stats(Y_list)
    action_normalization = get_vector_stats(U_list)
    X_list = [
        get_normalized_vector(torch.tensor(x), encoder_normalization).tolist()
        for x in X_list
    ]
    Y_list = [
        get_normalized_vector(torch.tensor(y), decoder_normalization).tolist()
        for y in Y_list
    ]
    U_list = [
        get_normalized_vector(torch.tensor(u), action_normalization).tolist()
        for u in U_list
    ]

    X = torch.tensor(X_list)
    Y = torch.tensor(Y_list)
    U = torch.tensor(U_list)

    # Run gradient descent
    loss_log = list()
    indices = list(range(len(X)))
    for iter_i in range(iter_n):

        # Sample batch
        batch_is = _random.sample(indices, k=min(batch_size, len(indices)))

        X_batch = X[batch_is].clone().detach().to(device=device)
        Y_batch = Y[batch_is].clone().detach().to(device=device)
        U_batch = U[batch_is].clone().detach().to(device=device)

        # Get autoencoder output
        X_encoded = encoder(X_batch)
        Y_predicted = decoder(torch.cat([X_encoded, U_batch], dim=1))

        # Get model errors
        errors = (Y_predicted - Y_batch)

        # Get information bottleneck regularization term
        information_content = information_content_regularization_scale * \
            get_mean_information_content(X_encoded)

        # Get mutual information bottleneck regularization term
        mutual_information = mutual_information_content_regularization_scale *\
            get_mutual_information(X_encoded, Y_batch)

        # Aggregate weighted errors
        loss = errors.square().mean()
        loss = loss + information_content
        loss = loss + mutual_information

        # Step optimization algorithm
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Log losses
        loss_log.append(loss.item())

        if verbose:
            print(f"[get_predictive_residual_encoder] Iter: {iter_i}; Loss: {loss.item()}")

    autoencoder = AutoEncoder(
        encoder=encoder.eval(),
        decoder=decoder.eval(),
        encoder_normalization=encoder_normalization,
        decoder_normalization=decoder_normalization,
        loss_log=loss_log,
    )
    return autoencoder


@dataclass
class OptimizationResult:
    partition: list[StatePartitionItem]
    loss_log: list[float]
    autoencoder: AutoEncoder


def get_optimized_error_partition(
    trajectories: list[list[Transition]],
    hidden_sizes: list[int],
    learning_rate: float,
    latent_size: int,
    iter_n: int,
    mode_model_iter_n: int,
    clustering_dimensionality_reduce: int | None,
    clustering_information_content_regularization_scale: float,
    clustering_mutual_information_content_regularization_scale: float,
    dt: float,
    size: int,
    seed: str,
    min_island_size: int,
    batch_size: int,
    device: str,
    verbose: bool,
) -> OptimizationResult:
    """Helper function to optimize the partition ensemble by error weighting."""
    _random = random.Random(seed)

    # Normalize trajectory vectors
    if verbose:
        print("Normalizing trajectories for autoencoder")

    # Train autoencoder
    autoencoder = get_predictive_residual_encoder(
        trajectories=trajectories,
        hidden_sizes=hidden_sizes,
        learning_rate=learning_rate,
        latent_size=latent_size,
        iter_n=iter_n,
        seed=str(_random.random()),
        dt=dt,
        batch_size=batch_size,
        information_content_regularization_scale=clustering_information_content_regularization_scale,
        mutual_information_content_regularization_scale=clustering_mutual_information_content_regularization_scale,
        device=device,
        verbose=verbose,
    )

    # Cluster latent state
    clusters = get_clusters(
        autoencoder=autoencoder,
        trajectories=trajectories,
        cluster_n=size,
        min_island_size=min_island_size,
        dimensionality_reduce=clustering_dimensionality_reduce,
        device=device,
    )

    # Assemble partition items
    partition = list[StatePartitionItem]()
    for cluster in clusters:
        subset = [
            trajectories[i][j]
            for (i, j) in cluster
        ]
        model = get_optimized_model(
            transitions=subset,
            hidden_sizes=hidden_sizes,
            learning_rate=learning_rate,
            iter_n=mode_model_iter_n,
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

    # Assemble result
    loss_log = autoencoder.loss_log
    optimization_result = OptimizationResult(
        partition=partition,
        loss_log=loss_log,
        autoencoder=autoencoder,
    )
    return optimization_result


def get_partition(
    episodes: list[list[Transition]],
    hidden_sizes: list[int],
    learning_rate: float,
    latent_size: int,
    optimization_iter_n: int,
    mode_model_iter_n: int,
    clustering_dimensionality_reduce: int | None,
    clustering_information_content_regularization_scale: float,
    dt: float,
    size: int,
    min_island_size: int,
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
    # TODO: use different weights for the two information content terms
    optimization_result = get_optimized_error_partition(
        trajectories=episodes,
        hidden_sizes=hidden_sizes,
        learning_rate=learning_rate,
        iter_n=optimization_iter_n,
        dt=dt,
        latent_size=latent_size,
        mode_model_iter_n=mode_model_iter_n,
        clustering_dimensionality_reduce=clustering_dimensionality_reduce,
        clustering_information_content_regularization_scale=clustering_information_content_regularization_scale,
        clustering_mutual_information_content_regularization_scale=clustering_information_content_regularization_scale,
        size=size,
        verbose=verbose,
        batch_size=batch_size,
        min_island_size=min_island_size,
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
        autoencoder=optimization_result.autoencoder,
    )
    return optimization_result
