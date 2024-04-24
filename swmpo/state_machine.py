"""State machine synthesizer inspired by the STUN algorithm."""
from dataclasses import dataclass
from itertools import product
from sklearn.tree import DecisionTreeClassifier
from examples.state_machine_synthesis.transition import get_vector
from examples.state_machine_synthesis.transition import Transition
from examples.state_machine_synthesis.transition_predicates import get_transition_predicates
from examples.state_machine_synthesis.partition import get_partition
from examples.state_machine_synthesis.local_model import get_raw_error
import torch
import sklearn.tree
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib as mpl
from matplotlib import cm
import matplotlib.colors
from joblib import dump
from pathlib import Path
import random
import tempfile
import networkx as nx
from itertools import product
import ffmpeg
import json
import numpy as np


@dataclass
class StateMachine:
    """
    - transition_histogram[i][j]: how many times transition (i, j) was
      taken in the training data.
    """
    local_models: list[torch.nn.Module]
    transition_predicates: list[list[DecisionTreeClassifier]]
    transition_histogram: list[list[int]]


def get_visited_states(
        state_machine: StateMachine,
        initial_state: int,
        episode: list[Transition],
        ) -> list[int]:
    """Return the sequence of states that the state machine traversed when
    processing the list of state-action tuples.

    In case of ties, we arbitrarily choose the first accepted transition.
    """
    node_indices = list(range(len(state_machine.local_models)))
    current_node = initial_state
    visited_nodes = [current_node]
    for transition in episode:
        # Test each transition predicate
        acceptable_next_states = list()
        for j in node_indices:
            predicate = state_machine.transition_predicates[current_node][j]
            x = get_vector(transition).detach().reshape(1, -1).numpy()
            robustness_value = predicate.predict(x)
            if robustness_value > 0.0:
                acceptable_next_states.append(j)

        # Identify next state
        if len(acceptable_next_states) == 0:
            next_node = current_node
        else:
            next_node = acceptable_next_states[0]

        # Transition
        current_node = next_node
        visited_nodes.append(next_node)
    return visited_nodes


def get_local_model_errors(
        state_machine: StateMachine,
        episode: list[Transition],
        ) -> list[list[float]]:
    """Return the list of errors of each state for each transition in the
    episode."""
    episode_errors = list()
    for transition in episode:
        # Evaluate each model in the current transition
        transition_errors = [
            get_raw_error(transition, model)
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


def get_state_machine(
        episodes: list[list[Transition]],
        max_error: float,
        hidden_sizes: list[int],
        logarithm_constant: float,
        learning_rate: float,
        state_optimization_iter_n: int,
        seed: str,
        ) -> StateMachine:
    """Synthesize a state machine that approximates the dynamics
    of the given transitions."""
    _random = random.Random(seed)

    # Partition data. The partition induces the nodes of the state machine.
    state_partition = get_partition(
        episodes=episodes,
        max_error=max_error,
        hidden_sizes=hidden_sizes,
        logarithm_constant=logarithm_constant,
        learning_rate=learning_rate,
        state_optimization_iter_n=state_optimization_iter_n,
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


def plot_state_machine(
        state_machine: StateMachine,
        active_state: int,
        output_path: Path,
        ):
    """Plot the state machine diagram."""
    G = nx.DiGraph()
    state_indices = list(range(len(state_machine.local_models)))
    for i, j in product(state_indices, state_indices):
        # Check that the transition is possible
        if state_machine.transition_histogram[i][j] > 0:
            G.add_edge(i, j)

    # Create matplotlib figure
    fig = Figure()
    _ = FigureCanvas(fig)
    ax = fig.add_subplot()

    # Decide node colors
    node_color = [
        "blue" if state == active_state else "black"
        for state in state_indices
    ]

    # Plot
    nx.draw_circular(G, ax=ax, node_color=node_color)

    # Save figure
    fig.suptitle('Active state')
    fig.savefig(output_path)


def plot_animation(
        state_machine: StateMachine,
        visited_states: list[int],
        output_path: Path,
        fps: int,
        ):
    """Plot an animation of the given state machine."""
    with tempfile.TemporaryDirectory() as tdir:
        frame_dir = Path(tdir)
        for i, state in enumerate(visited_states):
            state_path = frame_dir/(f"{i}.png").rjust(10)
            plot_state_machine(
                state_machine=state_machine,
                active_state=state,
                output_path=state_path,
            )
        (
            ffmpeg
            .input(frame_dir/"*.png", pattern_type="glob", framerate=fps)
            .output(str(output_path))
            .run(quiet=True)
        )


def plot_state_machine_errors(
        state_machine: StateMachine,
        local_model_errors: list[float],
        max_error: float,
        output_path: Path,
        ):
    """Plot the state machine diagram coloring the nodes according to
    their prediction error."""
    G = nx.DiGraph()
    state_indices = list(range(len(state_machine.local_models)))
    for i, j in product(state_indices, state_indices):
        # Check that the transition is possible
        if state_machine.transition_histogram[i][j] > 0:
            G.add_edge(i, j)

    # Create matplotlib figure
    fig = Figure()
    _ = FigureCanvas(fig)
    ax = fig.add_subplot()

    # Decide node colors
    cmap = mpl.colormaps['viridis']
    norm = matplotlib.colors.Normalize(vmin=0.0, vmax=max_error)
    mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
    node_color = [
        mappable.to_rgba(np.array([error]))[0]
        for error in local_model_errors
    ]

    # Plot
    nx.draw_circular(G, ax=ax, node_color=node_color)

    # Add colorbar
    fig.colorbar(mappable, ax=ax)

    # Save figure
    fig.suptitle('Node errors')
    fig.savefig(output_path)


def plot_errors_animation(
        state_machine: StateMachine,
        local_model_errors: list[list[float]],
        output_path: Path,
        fps: int,
        ):
    """Plot an animation of the given state machine."""
    max_error = max(max(errors) for errors in local_model_errors)
    with tempfile.TemporaryDirectory() as tdir:
        frame_dir = Path(tdir)
        for i, errors in enumerate(local_model_errors):
            state_path = frame_dir/(f"{i}.png").rjust(10)
            plot_state_machine_errors(
                state_machine=state_machine,
                local_model_errors=errors,
                max_error=max_error,
                output_path=state_path,
            )
        (
            ffmpeg
            .input(frame_dir/"*.png", pattern_type="glob", framerate=fps)
            .output(str(output_path))
            .run(quiet=True)
        )
