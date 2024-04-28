"""State machine synthesizer inspired by the STUN algorithm."""
from dataclasses import dataclass
from itertools import product
from sklearn.tree import DecisionTreeClassifier
from swmpo.transition import get_vector
from swmpo.transition import Transition
from swmpo.transition_predicates import get_transition_predicates
from swmpo.partition import get_partition_greedy
from swmpo.partition_by_errors import get_partition_biased_by_errors
from swmpo.smooth_partition import get_partition_smooth
from swmpo.model import get_raw_error
import torch
import sklearn.tree
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
from joblib import dump
from pathlib import Path
import random
from itertools import product
import json


@dataclass
class StateMachine:
    """
    - transition_histogram[i][j]: how many times transition (i, j) was
      taken in the training data.
    """
    local_models: list[torch.nn.Module]
    transition_predicates: list[list[DecisionTreeClassifier|None]]
    transition_histogram: list[list[int]]


def state_machine_model(
        state_machine: StateMachine,
        state: torch.Tensor,
        action: torch.Tensor,
        current_node: int,
        dt: float,
    ) -> tuple[torch.Tensor, int]:
    node_indices = list(range(len(state_machine.local_models)))
    x = get_vector(state, action)

    # Predict next state
    f = state_machine.local_models[current_node]
    next_state = state + f(x)*dt

    # Test each transition predicate
    acceptable_next_states = list()
    for j in node_indices:
        predicate = state_machine.transition_predicates[current_node][j]
        if predicate is not None:
            robustness_value = predicate.predict(x.detach().reshape(1, -1).numpy())
        else:
            robustness_value = 0.0
        if robustness_value > 0.0:
            acceptable_next_states.append(j)

    # Identify next state
    if len(acceptable_next_states) == 0:
        next_node = current_node
    else:
        next_node = acceptable_next_states[0]

    return (next_state, next_node)


def get_visited_states(
        state_machine: StateMachine,
        initial_state: int,
        episode: list[Transition],
        dt: float,
        ) -> list[int]:
    """Return the sequence of states that the state machine traversed when
    processing the list of state-action tuples.

    In case of ties, we arbitrarily choose the first accepted transition.
    """
    current_node = initial_state
    visited_nodes = [current_node]
    for transition in episode:
        _, next_node = state_machine_model(
            state_machine=state_machine,
            state=transition.source_state,
            action=transition.action,
            current_node=current_node,
            dt=dt,
        )

        # Transition
        current_node = next_node
        visited_nodes.append(next_node)
    return visited_nodes


def get_local_model_errors(
        state_machine: StateMachine,
        episode: list[Transition],
        dt: float,
        ) -> list[list[float]]:
    """Return the list of errors of each state for each transition in the
    episode. The returned value is a list of `len(state_machine.local_models)`
    lists of size `len(episode)`."""
    episode_errors = list()
    for transition in episode:
        # Evaluate each model in the current transition
        transition_errors = [
            get_raw_error(transition, model, dt)
            for model in state_machine.local_models
        ]
        episode_errors.append(transition_errors)
    return episode_errors


def serialize_state_machine(
        state_machine: StateMachine,
        output_dir: Path,
        ):
    """Serialize the state machine to the given directory.
    Output directory is assumed to exist.
    """
    # Serialize local models
    local_models_dir = output_dir/"local_models"
    local_models_dir.mkdir()
    for i, model in enumerate(state_machine.local_models):
        model_path = local_models_dir/f"{i}.pt"
        torch.save(model.state_dict(), model_path)

    # Serialize transition predicates
    transition_predicates_dir = output_dir/"transition_predicates"
    transition_predicates_dir.mkdir()
    state_indices = list(range(len(state_machine.transition_predicates)))
    for i, j in product(state_indices, state_indices):
        # Serialize actual predicate
        transition_predicate = state_machine.transition_predicates[i][j]
        transition_predicate_path = transition_predicates_dir/f"{i}-{j}.joblib"
        dump(transition_predicate, transition_predicate_path)

        # Also save a diagram for visualization
        if transition_predicate is not None:
            transition_predicate_plot_path = transition_predicates_dir/f"{i}-{j}.svg"
            fig = Figure()
            _ = FigureCanvas(fig)
            ax = fig.add_subplot()
            sklearn.tree.plot_tree(transition_predicate, ax=ax)
            fig.savefig(transition_predicate_plot_path)

    # Serialize transition histogram
    transition_histogram_path = output_dir/f"transition_histogram.json"
    json_str = json.dumps(state_machine.transition_histogram, indent=2)
    with open(transition_histogram_path, "wt") as fp:
        fp.write(json_str)

    # Plot transition matrix
    transition_histogram_plot_path = output_dir/"transition_histogram.svg"
    fig = Figure()
    _ = FigureCanvas(fig)
    ax = fig.add_subplot()
    M = state_machine.transition_histogram
    ax.imshow(M)
    for i in range(len(M)):
        for j in range(len(M[i])):
            ax.text(j, i, str(state_machine.transition_histogram[i][j]),
                           ha="center", va="center", color="w")
    ticks = list(range(len(M)))
    ax.set_xticks(ticks, labels=[str(t) for t in ticks])
    ax.set_yticks(ticks, labels=[str(t) for t in ticks])
    ax.set_title("Transition histogram")
    fig.savefig(transition_histogram_plot_path)


def get_state_machine_greedy(
        episodes: list[list[Transition]],
        max_error: float,
        hidden_sizes: list[int],
        logarithm_constant: float,
        learning_rate: float,
        state_optimization_iter_n: int,
        dt: float,
        seed: str,
        ) -> StateMachine:
    """Synthesize a state machine that approximates the dynamics
    of the given transitions."""
    _random = random.Random(seed)

    # Partition data. The partition induces the nodes of the state machine.
    state_partition = get_partition_greedy(
        episodes=episodes,
        max_error=max_error,
        hidden_sizes=hidden_sizes,
        logarithm_constant=logarithm_constant,
        learning_rate=learning_rate,
        state_optimization_iter_n=state_optimization_iter_n,
        dt=dt,
        seed=str(_random.random()),
    )

    # Characterize the transition predicates between the sets of the partition.
    partition = [item.subset for item in state_partition]
    transition_predicates = get_transition_predicates(
        partition=partition,
        seed=str(_random.random()),
    )

    # Assemble state machine
    local_models = [item.local_model for item in state_partition]
    state_machine = StateMachine(
        local_models=local_models,
        transition_predicates=transition_predicates.transition_predicates,
        transition_histogram=transition_predicates.transition_histogram,
    )
    return state_machine


def get_state_machine_smooth(
        episodes: list[list[Transition]],
        hidden_sizes: list[int],
        learning_rate: float,
        state_optimization_iter_n: int,
        dt: float,
        partition_size: int,
        seed: str,
        ) -> StateMachine:
    """Synthesize a state machine that approximates the dynamics
    of the given transitions."""
    _random = random.Random(seed)

    # Partition data. The partition induces the nodes of the state machine.
    state_partition = get_partition_smooth(
        episodes=episodes,
        hidden_sizes=hidden_sizes,
        learning_rate=learning_rate,
        optimization_iter_n=state_optimization_iter_n,
        dt=dt,
        size=partition_size,
        seed=str(_random.random()),
    )

    # Characterize the transition predicates between the sets of the partition.
    partition = [item.subset for item in state_partition]
    transition_predicates = get_transition_predicates(
        partition=partition,
        seed=str(_random.random()),
    )

    # Assemble state machine
    local_models = [item.local_model for item in state_partition]
    state_machine = StateMachine(
        local_models=local_models,
        transition_predicates=transition_predicates.transition_predicates,
        transition_histogram=transition_predicates.transition_histogram,
    )
    return state_machine


def get_state_machine_by_error_weighting(
        episodes: list[list[Transition]],
        hidden_sizes: list[int],
        learning_rate: float,
        state_optimization_iter_n: int,
        partition_size: int,
        dt: float,
        seed: str,
    ) -> StateMachine:
    """Synthesize a state machine that approximates the dynamics of the given
    transitions."""
    _random = random.Random(seed)

    # Partition data. The partition induces the nodes of the state machine.
    state_partition = get_partition_biased_by_errors(
        episodes=episodes,
        hidden_sizes=hidden_sizes,
        learning_rate=learning_rate,
        optimization_iter_n=state_optimization_iter_n,
        dt=dt,
        size=partition_size,
        seed=str(_random.random()),
    )

    # Characterize the transition predicates between the sets of the partition.
    partition = [item.subset for item in state_partition]
    transition_predicates = get_transition_predicates(
        partition=partition,
        seed=str(_random.random()),
    )

    # Assemble state machine
    local_models = [item.local_model for item in state_partition]
    state_machine = StateMachine(
        local_models=local_models,
        transition_predicates=transition_predicates.transition_predicates,
        transition_histogram=transition_predicates.transition_histogram,
    )
    return state_machine


def get_state_machine_errors(
        state_machine: StateMachine,
        episode: list[Transition],
        initial_state: int,
        dt: float,
        ) -> list[float]:
    """Return the errors of each state of the state machine."""
    current_node = initial_state
    errors = list()
    for transition in episode:
        predicted_next_state, next_node = state_machine_model(
            state_machine=state_machine,
            state=transition.source_state,
            action=transition.action,
            current_node=current_node,
            dt=dt,
        )

        # Log error
        error = (predicted_next_state - transition.next_state).norm().item()
        errors.append(error)

        # Transition
        current_node = next_node
    return errors
