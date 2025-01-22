from dataclasses import dataclass
from swmpo.transition import Transition
from swmpo.transition_normalization import VectorStats
from swmpo.transition_normalization import get_vector_stats
from swmpo.transition_normalization import get_normalized_vector
from swmpo.transition_normalization import get_raw_vector
from swmpo.world_models.model import get_relu_mlp
import random
import torch


@dataclass
class WorldModel:
    model: torch.nn.Module
    state_normalization: VectorStats
    action_normalization: VectorStats
    loss_log: list[float]

    def get_prediction(
        self,
        source_state: torch.Tensor,
        action: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """Helper function to output the prediction of the model."""
        source_state = get_normalized_vector(
            source_state,
            self.state_normalization,
        )
        action = get_normalized_vector(action, self.action_normalization)
        x = torch.cat([source_state, action]).unsqueeze(0)
        predicted = source_state + self.model(x)*dt
        predicted = predicted.squeeze()
        predicted = get_raw_vector(predicted, self.state_normalization)
        return predicted

    def get_raw_error(
        self,
        transition: Transition,
        dt: float,
    ) -> float:
        """Helper function to get the L2 distance between the prediction
        of the model and the ground-truth data."""
        predicted = self.get_prediction(
            source_state=transition.source_state,
            action=transition.action,
            dt=dt,)
        error = (predicted - transition.next_state).norm()
        return float(error.item())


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
) -> WorldModel:
    """Helper function to optimize the partition ensemble by error
    weighting."""
    _random = random.Random(seed)

    # Find size of the states
    state_size = len(transitions[0].source_state)
    action_size = len(transitions[0].action)

    # Initialize local models
    model = get_relu_mlp(
        input_size=state_size+action_size,
        hidden_sizes=hidden_sizes,
        output_size=state_size,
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
    # tm1 is "t minus 1". E.g., stm1 = s{t-1}
    # Similarly, tp1 is "t plus 1".
    St_list = list[list[float]]()
    At_list = list[list[float]]()
    Stp1_list = list[list[float]]()
    for transition in transitions:
        st = transition.source_state
        at = transition.action
        stp1 = transition.next_state

        St_list.append(st.tolist())
        At_list.append(at.tolist())
        Stp1_list.append(stp1.tolist())

    state_normalization = get_vector_stats(St_list)
    action_normalization = get_vector_stats(At_list)

    St_list = [
        get_normalized_vector(torch.tensor(x), state_normalization).tolist()
        for x in St_list
    ]
    At_list = [
        get_normalized_vector(torch.tensor(x), action_normalization).tolist()
        for x in At_list
    ]
    Stp1_list = [
        get_normalized_vector(torch.tensor(x), state_normalization).tolist()
        for x in Stp1_list
    ]

    St = torch.tensor(St_list)
    At = torch.tensor(At_list)
    Stp1 = torch.tensor(Stp1_list)

    mse = torch.nn.MSELoss()

    # Run gradient descent
    loss_log = list[float]()
    indices = list(range(len(St)))
    print(f"[get_predictive_residual_mode] Dataset size: {len(indices)}")

    # To avoid clutering stdout, print 10 times during the training
    print_iter_is = [0, iter_n-1]
    print_iter_is.extend(list(range(0, iter_n, iter_n//10)))

    # Iterate gradient based optimization
    for iter_i in range(iter_n):

        # Sample batch
        batch_is = _random.sample(indices, k=min(batch_size, len(indices)))

        St_batch = St[batch_is].to(device=device)
        At_batch = At[batch_is].to(device=device)
        Stp1_batch = Stp1[batch_is].to(device=device)

        StAt_batch = torch.cat([St_batch, At_batch], dim=1)

        # Get model output
        DeltaSt_batch_predicted = model(StAt_batch)
        Stp1_batch_predicted = St_batch + DeltaSt_batch_predicted*dt

        # Get model errors
        target = Stp1_batch
        output = Stp1_batch_predicted

        # Get cost
        loss = mse(target, output)

        # Step optimization algorithm
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Log losses
        loss_log.append(loss.item())

        if verbose and iter_i in print_iter_is:
            print(f"[get_predictive_residual_encoder] Iter: {iter_i+1}/{iter_n}; Loss: {loss.item()}")

    world_model = WorldModel(
        model=model.eval(),
        state_normalization=state_normalization,
        action_normalization=action_normalization,
        loss_log=loss_log,
    )
    return world_model
