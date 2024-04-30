"""Augment MDPs with state machines using Gymnasium's API."""
from gymnasium import Wrapper
from swmpo.state_machine import StateMachine
from swmpo.state_machine import state_machine_model
import torch


class DeepSynthWrapper(Wrapper):
    """Modify the reward function of the environment to provide a reward
    for each new node visited during an episode.

    It is expected the wrapped env returns a dict with a `state` key that
    contains a `torch.Tensor` of the underlying dynamical system.

    This implementation assumes the space of observations from the environment
    and the node space over which the node machine operates are the same.

    This was proposed in Hasanbeig et al, 2021.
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
        self.initial_node = initial_state_machine_state
        self.current_node = initial_state_machine_state
        self.state_machine = state_machine
        self.extrinsic_reward_scale = extrinsic_reward_scale
        self.visited_nodes = set()
        self.dt = dt


    def reset(self, *args, **kwargs):
        self.current_node = self.initial_node
        self.visited_nodes = set()
        return self.env.reset(*args, **kwargs)


    def step(self, action):
        # Step environment
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Step node machine
        state = info["state"]
        _, new_node = state_machine_model(
            state_machine=self.state_machine,
            state=state,
            action=torch.from_numpy(action),
            current_node=self.current_node,
            dt=self.dt,
        )

        # Get extrinsic reward
        should_reward = new_node not in self.visited_nodes
        extrinsic_reward = 1.0 if should_reward else 0.0
        reward = reward + self.extrinsic_reward_scale*extrinsic_reward

        # Update state machine and visited nodes
        self.visited_nodes = self.visited_nodes | {new_node}
        self.current_node = new_node

        return obs, reward, terminated, truncated, info
