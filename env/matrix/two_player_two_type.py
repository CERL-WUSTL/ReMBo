"""
2 Player Iterated Prisoner's dilemma environment
"""

import gymnasium as gm
import numpy as np

from gymnasium.spaces import Discrete, Tuple, MultiDiscrete
from env.matrix.base import BaseMatrixGame
from util.myfunctools import get_types_1hot_flat


class TwoPlayerTwoTypeGame(BaseMatrixGame):
    """
    Base environment for iterated matrix games.
    """

    def __init__(self, config):
        super().__init__(num_agents=2, num_actions=config.num_actions, num_steps=config.num_steps, history=config.history)
        
        # self.payoff = np.array([[3., 4.], [0., 1.]])
        # self.payoff = np.array([[3., 4.], [1., 0.]])
        # self.num_types = 1
        # self.types = np.zeros((self.num_agents,), dtype=np.int32)
        self.num_types = 2
        self.payoff_dict_0 = config.payoff_dict_0
        self.payoff_dict_1 = config.payoff_dict_1

    def reset(self):
        obs = super().reset()
        self.types = np.random.choice(self.num_types, self.num_agents)
        self.payoff0 = np.array(self.payoff_dict_0[str(self.types[0]) +  ' ' + str(self.types[1])])
        self.payoff1 = np.array(self.payoff_dict_1[str(self.types[0]) +  ' ' + str(self.types[1])])
        return obs, self.types
    
    def reset_with_types(self, types):
        obs = super().reset()
        self.types = np.array(types)
        self.payoff0 = np.array(self.payoff_dict_0[str(self.types[0]) +  ' ' + str(self.types[1])])
        self.payoff1 = np.array(self.payoff_dict_1[str(self.types[0]) +  ' ' + str(self.types[1])])

        return obs, self.types

    def step(self, actions):
        obs, done, _ = super().step(actions)
        rewards = np.array([self.payoff0[actions[0], actions[1]], self.payoff1[actions[0], actions[1]]])
        if self.centralized_view:
            obs = obs.reshape(-1)
        return obs, rewards, done, _