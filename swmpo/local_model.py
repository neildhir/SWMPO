"""Fit auto-regressive models to data using an optimization objective that
encourages approximating a subset of the dataset accurately, rather than
approximating the entire set poorly.

Data is assumed to be of the form (state, action, next state).

Behind the curtains, the model is a residual model.
"""
from swmpo.transition import Transition
from swmpo.model import get_relu_mlp
import torch


def loss_function(X, Y, logarithm_constant: float):
    mse_loss = torch.nn.functional.mse_loss(X, Y)
    loss = torch.log(logarithm_constant*mse_loss)
    return loss


def get_local_model(
        transitions: list[Transition],
        hidden_sizes: list[int],
        logarithm_constant: float,
        learning_rate: float,
        iter_n: int,
        dt: float,
        seed: str,
    ) -> torch.nn.Module:
    """Returns a neural network optimized which models a subset of the
    transitions.

    The method assumes data comes from a an Euler-integrated
    simulation: `x_{t+1} = x_t + f(x)*dt`. The model is trained to
    approximate `f(x)`.

    The network is optimized with Adam using a logarithmic loss function which
    biases the optimization to model accurately a subset of the data instead of
    badly approximating the entire dataset."""
    # Find size of the states
    state_size = len(transitions[0].source_state)
    action_size = len(transitions[0].action)

    # Instantiate model
    model = get_relu_mlp(
        input_size=state_size + action_size,
        hidden_sizes=hidden_sizes, output_size=state_size,
        seed=seed,
    )

    # Initialize optimization algorithm
    optimizer = torch.optim.Adam(
        params=model.parameters(),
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
        # Step model. We are assuming data comes from an Euler-integrated
        # simulation: x_{t+1} = x_t + f(x)*dt
        # We want to approximate f(x)
        Y_predicted = X_state + model(X)*dt
        loss = loss_function(
            Y_predicted,
            Y_target,
            logarithm_constant=logarithm_constant,
        )
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    return model
