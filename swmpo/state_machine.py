"""State machine synthesizer inspired by the STUN algorithm."""
from dataclasses import dataclass
from itertools import product
from sklearn.tree import DecisionTreeClassifier
from swmpo.transition import get_vector
from swmpo.transition import Transition
from swmpo.transition_predicates import get_transition_predicates
from swmpo.partition import get_partition_greedy
from swmpo.smooth_partition import get_partition_smooth
from swmpo.model import get_raw_error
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
        robustness_value = predicate.predict(x.detach().reshape(1, -1).numpy())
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


def plot_state_machine_errors_diagram(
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
            plot_state_machine_errors_diagram(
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


def get_starts_widths(visited_states: list[int]) -> tuple[list[int], list[int], list[int]]:
    """Helper function to compute the starts and widths for matplotlib's `barh`
    function, for visualizing sequences of visited states."""
    starts = [0]
    widths = list()
    current_width = 0
    colors = list()
    previous_state = visited_states[0]
    for i in range(1, len(visited_states)):
        current_width += 1
        current_state = visited_states[i]
        if current_state != previous_state:
            starts.append(i)
            colors.append(previous_state)
            widths.append(current_width)
            current_width = 0
        previous_state = current_state
    # Trailing transition
    if current_width != 0:
        colors.append(visited_states[-1])
        widths.append(current_width)
    return starts, widths, colors

def plot_state_machine_errors(
        state_machine: StateMachine,
        episode: list[Transition],
        initial_state: int,
        dt: float,
        output_path: Path,
        ):
    """Plot the error of the state machine for predicting the given episode."""
    local_model_errors = get_local_model_errors(
        state_machine=state_machine,
        episode=episode,
        dt=dt,
    )
    state_machine_errors = get_state_machine_errors(
        state_machine=state_machine,
        episode=episode,
        initial_state=initial_state,
        dt=dt,
    )

    # Create matplotlib figure
    fig = Figure()
    _ = FigureCanvas(fig)

    # Choose model colors
    cmap = mpl.colormaps['Pastel1']
    local_model_colors = cmap(list(range(len(state_machine.local_models))))

    # Plot errors
    ax1 = fig.add_subplot(2, 1, 1)
    local_model_errors = get_local_model_errors(
        state_machine=state_machine,
        episode=episode,
        dt=dt,
    )
    x = list(range(len(local_model_errors)))
    for i in range(len(state_machine.local_models)):
        model_errors = [
            local_model_errors[j][i]
            for j in x
        ]
        color = local_model_colors[i]
        ax1.plot(x, model_errors, label=f"Local model {i}", color=color)
    x = list(range(len(state_machine_errors)))
    ax1.plot(
        x,
        state_machine_errors,
        color='black',
        linestyle='--',
        label=f"Full state machine",
    )
    ax1.set_xlim(left=0, right=len(x))

    # Plot active states
    ax2 = fig.add_subplot(2, 1, 2)
    labels = ["Visited states"]
    visited_states = get_visited_states(
        state_machine=state_machine,
        initial_state=initial_state,
        episode=episode,
        dt=dt,
    )
    starts, widths, colors = get_starts_widths(visited_states)
    color = [local_model_colors[i] for i in colors]
    ax2.barh(labels, widths, left=starts, height=0.5, color=color)
    ax2.set_xlim(left=0, right=len(x))

    # Save figure
    fig.legend()
    fig.suptitle('State machine prediction errors')
    fig.savefig(output_path)
