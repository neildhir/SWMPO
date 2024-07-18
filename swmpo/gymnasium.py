"""Augment MDPs with state machines using Gymnasium's API."""
from gymnasium import Wrapper
from swmpo.state_machine import StateMachine
from swmpo.state_machine import state_machine_model
import numpy as np
from gymnasium import spaces
import torch


def get_one_hot_encoding(
    active_i: int,
    total_n: int,
) -> list[float]:
    """Get the one-hot encoding of the given active class."""
    one_hot_vector = [
        0.0 if i != active_i else 1.0
        for i in range(total_n)
    ]
    return one_hot_vector


def get_augmented_observation(
    obs: np.ndarray,
    active_i: int,
    total_n: int,
) -> np.ndarray:
    """Augment the observation with a one-hot encoding
    vector of the current state of the state machine."""
    one_hot_vector = np.array(get_one_hot_encoding(active_i, total_n))
    augmented_observation = np.concatenate((
        obs,
        one_hot_vector,
    ))
    return augmented_observation


class DeepSynthWrapper(Wrapper):
    """Augment an environment with information from a state machine.

    This wrapper modifies observations and rewards:
    - reward is augmented providing a constant value for each new
      node visited during an episode.
    - observations are augmented with a one-hot encoding of the state
      of the state machine.

    It is expected the wrapped env returns a dict with a `state` key that
    contains a `torch.Tensor` that will be used to update the state machine.

    This augmented version of an MDP was proposed in Hasanbeig et al, 2021.
    """

    def __init__(
            self,
            env,
            state_machine: StateMachine,
            initial_state_machine_state: int,
            extrinsic_reward_scale: float,
            dt: float,
            ):
        super().__init__(env)
        old_space = env.observation_space
        encoding_len = len(get_one_hot_encoding(
            initial_state_machine_state, len(state_machine.local_models),
        ))
        low = np.concatenate((
            old_space.low,
            np.array([0.0 for _ in range(encoding_len)]),
        ))
        high = np.concatenate((
            old_space.high,
            np.array([1.0 for _ in range(encoding_len)]),
        ))
        self.observation_space = spaces.Box(
            low=low,
            high=high,
            dtype=np.float32,
        )
        self.initial_node = initial_state_machine_state
        self.current_node = initial_state_machine_state
        self.state_machine = state_machine
        self.extrinsic_reward_scale = extrinsic_reward_scale
        self.visited_nodes = set()
        self.dt = dt

    def reset(self, *args, **kwargs):
        self.current_node = self.initial_node
        self.visited_nodes = set()

        obs, info = self.env.reset(*args, **kwargs)
        augmented_obs = get_augmented_observation(
            obs=obs,
            active_i=self.current_node,
            total_n=len(self.state_machine.local_models),
        )
        return augmented_obs, info

    def step(self, action):
        # Step environment
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Step node machine
        _state = info["state"]
        if not isinstance(_state, torch.Tensor):
            if isinstance(_state, np.ndarray):
                state = torch.from_numpy(_state)
            else:
                state = torch.tensor(_state)
        else:
            state = _state
        _, new_node = state_machine_model(
            state_machine=self.state_machine,
            state=state,
            action=torch.from_numpy(action),
            current_node=self.current_node,
            dt=self.dt,
        )

        # Update state machine and visited nodes
        self.visited_nodes = self.visited_nodes | {new_node}
        self.current_node = new_node

        # Get extrinsic reward
        should_reward = self.current_node not in self.visited_nodes
        extrinsic_reward = 1.0 if should_reward else 0.0
        augmented_reward = reward + self.extrinsic_reward_scale*extrinsic_reward

        # Get augmented observation
        augmented_obs = get_augmented_observation(
            obs=obs,
            active_i=self.current_node,
            total_n=len(self.state_machine.local_models),
        )

        return augmented_obs, augmented_reward, terminated, truncated, info
