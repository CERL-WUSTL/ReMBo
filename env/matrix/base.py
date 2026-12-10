"""
Base for Iterated Matrix Games
"""


import gymnasium as gym
import numpy as np
import jax
import jax.numpy as jnp

from functools import partial
from gymnasium.spaces import Discrete, Tuple, MultiDiscrete, MultiBinary


@partial(jax.jit, static_argnums=(1,))
def make_onehot(index: int, max_size: int):
    return jnp.zeros(shape=(max_size,)).at[index].set(1)


class BaseMatrixGame(gym.Env):
    """
    Base environment for iterated matrix games.
    """

    def __init__(self, num_agents, num_actions, num_steps, history, centralized_view=True):
        self.num_agents = num_agents
        self.num_actions = num_actions
        self.num_steps = num_steps
        self.history = history
        self.centralized_view = centralized_view

        self.action_space = MultiDiscrete(np.full((self.num_agents,), self.num_actions), start=np.full((self.num_agents,), 0))
        self.observation_space = MultiBinary([1+history*num_agents*num_actions,])
        self.time_step = None
        self.last_obs = None

    def reset(self):
        self.time_step = 0
        obs = np.array([1] + [0] * self.history * self.num_agents * self.num_actions)
        self.last_obs = obs
        return obs

    def step(self, actions):
        self.time_step += 1
        if self.history > 0:
            obs = np.zeros_like(self.last_obs)
            if self.time_step <= self.history:
                for i, act in enumerate(actions):
                    act_onehot = make_onehot(act, self.num_actions)
                    obs[1 + self.num_actions * self.history * i + 
                        (self.time_step - 1) * self.num_actions: 1 + self.num_actions * self.history * 
                            i + (self.time_step) * (self.num_actions)] = act_onehot
            else:
                for i, act in enumerate(actions):
                    act_onehot = make_onehot(act, self.num_actions)
                    if self.history > 1:
                        obs[1 + self.num_actions * self.history * i : 1 +
                            self.num_actions * self.history * i  +
                            (self.history - 1) * self.num_actions] = obs[1 + self.num_actions * self.history * i + self.num_actions : 1 +
                            self.num_actions * self.history * i  +
                            (self.history) * self.num_actions]
                    obs[1 + self.num_actions * self.history * i +
                            (self.history - 1) * self.num_actions : 1 + 
                            self.num_actions * self.history * i +
                            (self.history) * self.num_actions] = act_onehot

        else:
            obs = np.zeros((1,))
        self.last_obs = obs
        done = np.full((self.num_agents), self.time_step == self.num_steps)
        return obs, done, 'info'