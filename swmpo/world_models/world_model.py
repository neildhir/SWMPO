from dataclasses import dataclass
from swmpo.transition import Transition
from swmpo.transition_normalization import VectorStats
from swmpo.transition_normalization import serialize_vector_stats
from swmpo.transition_normalization import deserialize_vector_stats
from swmpo.transition_normalization import get_vector_stats
from swmpo.transition_normalization import get_normalized_vector
from swmpo.transition_normalization import get_raw_vector
from swmpo.world_models.model import get_relu_mlp
import random
import torch
import tempfile
import json
import shutil
from pathlib import Path
import zipfile


@dataclass
class WorldModel:
    model: torch.nn.Module
    state_normalization: VectorStats
    action_normalization: VectorStats
    input_size: int
    hidden_sizes: list[int]
    output_size: int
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
        #predicted = source_state + self.model(x)*dt
        predicted = self.model(x)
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


def serialize_model(
    model: WorldModel,
    output_zip_path: Path,
):
    """Serialize the given model to a ZIP file."""
    assert output_zip_path.suffix == ".zip"
    with tempfile.TemporaryDirectory() as tmpdirname:
        output_dir = Path(tmpdirname)

        # Save model
        model_path = output_dir/"model.pt"
        torch.save(model.model.state_dict(), model_path)

        # Save stats
        state_normalization_path = output_dir/"state_normalization.json"
        action_normalization_path = output_dir/"action_normalization.json"
        serialize_vector_stats(
            model.state_normalization,
            state_normalization_path,
        )
        serialize_vector_stats(
            model.action_normalization,
            action_normalization_path,
        )

        # Serialize loss log
        loss_log_path = output_dir/"loss_log.json"
        with open(loss_log_path, "wt") as fp:
            json.dump(model.loss_log, fp, indent=2)

        # Save architecture
        architecture = dict(
            input_size=model.input_size,
            output_size=model.output_size,
            hidden_sizes=model.hidden_sizes,
        )
        architecture_path = output_dir/"architecture.json"
        with open(architecture_path, "wt") as fp:
            json.dump(architecture, fp, indent=2)

        # ZIP directory
        _ = shutil.make_archive(
            str(output_zip_path.with_suffix("")),
            'zip',
            output_dir
        )


def deserialize_model(
    zip_path: Path,
) -> WorldModel:
    with tempfile.TemporaryDirectory() as tmpdirname:
        output_dir = Path(tmpdirname)

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(output_dir)

        # Load architecture
        with open(output_dir/"architecture.json", "rt") as fp:
            architecture = json.load(fp)

        input_size = int(architecture["input_size"])
        hidden_sizes = list[int](architecture["hidden_sizes"])
        output_size = int(architecture["output_size"])

        # Instantiate new MLP
        model = get_relu_mlp(
            input_size=input_size,
            hidden_sizes=hidden_sizes,
            output_size=output_size,
            seed="",  # Doesn't matter: we will overwrite the weights
        )

        # Load weights
        model_path = output_dir/"model.pt"
        state_dict = torch.load(model_path, weights_only=True)
        model.load_state_dict(state_dict)
        model = model.eval()

        # Load normalization stats
        state_normalization_path = output_dir/"state_normalization.json"
        action_normalization_path = output_dir/"action_normalization.json"
        state_normalization = deserialize_vector_stats(
            state_normalization_path,
        )
        action_normalization = deserialize_vector_stats(
            action_normalization_path,
        )

        # Load loss log
        loss_log_path = output_dir/"loss_log.json"
        with open(loss_log_path, "rt") as fp:
            loss_log = list[float](json.load(fp))

        world_model = WorldModel(
            model=model,
            input_size=input_size,
            output_size=output_size,
            hidden_sizes=hidden_sizes,
            state_normalization=state_normalization,
            action_normalization=action_normalization,
            loss_log=loss_log,
        )

    return world_model


def get_optimized_model(
    trajectories: list[list[Transition]],
    hyperparameters: dict[str, str | int | float | list[int]],
    dt: float,
    seed: str,
    verbose: bool,
) -> WorldModel:
    """Helper function to optimize the partition ensemble by error
    weighting."""
    hidden_sizes = hyperparameters["hidden_layer_sizes"]
    assert isinstance(hidden_sizes, list)
    learning_rate = hyperparameters["learning_rate"]
    iter_n = hyperparameters["max_iter"]
    trajectory_batch_size = hyperparameters["trajectory_batch_size"]
    device = hyperparameters["device"]
    _random = random.Random(seed)

    # Find size of the states
    state_size = len(trajectories[0][0].source_state)
    action_size = len(trajectories[0][0].action)

    # Initialize local models
    input_size = state_size + action_size
    output_size = state_size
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
    # tm1 is "t minus 1". E.g., stm1 = s{t-1}
    # Similarly, tp1 is "t plus 1".
    St_list = list[list[float]]()
    At_list = list[list[float]]()
    Stp1_list = list[list[float]]()
    trajectory_indices = list[list[int]]()
    for i, trajectory in enumerate(trajectories):
        tis = list[int]()
        for j, transition in enumerate(trajectory):
            st = transition.source_state
            at = transition.action
            stp1 = transition.next_state

            tis.append(len(St_list))

            St_list.append(st.tolist())
            At_list.append(at.tolist())
            Stp1_list.append(stp1.tolist())

        trajectory_indices.append(tis)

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

    # DEBUG
    St = St.to(device=device)
    At = At.to(device=device)
    Stp1 = Stp1.to(device=device)
    # /DEBUG

    mse = torch.nn.MSELoss()

    # Run gradient descent
    loss_log = list[float]()
    indices = list(range(len(St)))
    print(f"[get_optimized_model] Dataset size: {len(indices)}")
    print(f"[get_optimized_model] Trajectory number: {len(trajectories)}")
    print(f"[get_optimized_model] Observation space size: {state_size}")
    print(f"[get_optimized_model] Action space size: {action_size}")

    # To avoid clutering stdout, print 10 times during the training
    print_iter_is = [0, iter_n-1]
    print_iter_is.extend(list(range(0, iter_n, max(1, iter_n//10))))

    # Iterate gradient based optimization
    trajectory_is = list(range(len(trajectories)))
    sample_size = min(len(trajectory_is), trajectory_batch_size)
    for iter_i in range(iter_n):

        # Sample trajectory batch
        trajectory_is = _random.sample(trajectory_is, sample_size)
        batch_losses = list[torch.Tensor]()

        for trajectory_i in trajectory_is:
            # Find indices
            ts = trajectory_indices[trajectory_i]

            # Find trajectory vectors
            #St_traj = St[ts].to(device=device)
            #At_traj = At[ts].to(device=device)
            #Stp1_traj = Stp1[ts].to(device=device)
            St_traj = St[ts]
            At_traj = At[ts]
            Stp1_traj = Stp1[ts]

            St_At_traj = torch.cat([St_traj, At_traj], dim=1)

            # Predict Stp1 from St
            #Delta_St_traj_pred = model(St_At_traj)
            #Stp1_traj_pred = St_traj + Delta_St_traj_pred*dt
            Stp1_traj_pred = model(St_At_traj)

            ## Predict Stp1 by unrolling from St[0]
            stp1_traj_unrolled_pred = list[torch.Tensor]()
            st = St_traj[0]
            # Disable batchnorm layers, which cannot process single inputs
            model.eval()  # Does not disable gradient calculations
            for i, _ in enumerate(Stp1_traj):
                st_at = torch.cat([st, At_traj[i]]).unsqueeze(0)
                #delta_st_pred = model(st_at).squeeze()
                #stp1 = st + delta_st_pred*dt
                stp1 = model(st_at).squeeze()
                stp1_traj_unrolled_pred.append(stp1)
                st = stp1.clip(-3, 3)
            model.train()
            Stp1_traj_unrolled_pred = torch.stack(stp1_traj_unrolled_pred)

            # Get model errors
            target = Stp1_traj
            output = Stp1_traj_pred
            output2 = Stp1_traj_unrolled_pred
            batch_loss = 1/2*mse(target, output) + 1/2*mse(target, output2)

            batch_losses.append(batch_loss)

        # Step optimization algorithm
        loss = torch.stack(batch_losses).mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Log losses
        loss_log.append(loss.item())

        if verbose and iter_i in print_iter_is:
            print(f"[get_optimized_model] Iter: {iter_i+1}/{iter_n}; Loss: {loss.item()}")

    world_model = WorldModel(
        model=model.eval(),
        state_normalization=state_normalization,
        action_normalization=action_normalization,
        input_size=input_size,
        output_size=output_size,
        hidden_sizes=hidden_sizes,
        loss_log=loss_log,
    )
    return world_model
