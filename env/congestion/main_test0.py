"""
Sequential Test 1
"""


import gymnasium as gym
import numpy as np
import importlib
import igraph as ig
# import networkx as nx

from gymnasium.spaces import Discrete, Tuple, MultiDiscrete, MultiBinary
from util.myfunctools import get_cong_obs_1hot_batch
 


class MainTestCongestion(gym.Env):

    def __init__(self, config, centralized_view=True):
        self.num_agents = config.num_agents
        self.num_steps = config.max_steps
        self.cost_coef = config.cost_coef
        self.cost_exp = config.cost_exp
        self.centralized_view = centralized_view
        self.graph = ig.Graph([(0, 1), (0, 2), (0, 3), (0, 4), (1, 3), (2, 3), (1, 4), (2, 4)])
        self.graph.es['coef'] = [self.cost_coef, self.cost_coef, self.cost_coef, self.cost_coef, 1, 1, 1, 1]
        self.graph.es['exp'] = [self.cost_exp, self.cost_exp, self.cost_exp, self.cost_exp, 0, 0, 0, 0]
        self.num_types = len(self.graph.vs)
        self.vertex_size = len(self.graph.vs)

        self.inc_list = self.graph.get_inclist()
        self.adj_list = self.graph.get_adjlist()

        self.max_actions = max([len(l) for l in self.adj_list])
        self.num_actions = self.max_actions

        self.action_space = MultiDiscrete(np.full((self.num_agents,), self.max_actions), start=np.zeros((self.num_agents,)))
        self.observation_space = MultiBinary((self.num_agents, self.vertex_size))
        self.time_step = None
        self.obs = None
        self.success = None

    def reset(self):
        self.time_step = 0
        
        types_list = []
        obs_list = []
        for i in range(self.num_agents):
            obs = np.random.choice(range(self.vertex_size), 1)
            obs_list += [[obs.item()]]
            t = np.random.choice(np.setdiff1d(range(self.vertex_size), [obs.item()]), 1)
            types_list += [t.item()]
        self.types = np.array(types_list)
        self.obs = np.array(obs_list)
        onehot_obs = get_cong_obs_1hot_batch(self.obs, self.vertex_size)

        action_mask = []
        for i in range(self.num_agents):
            a_mask = [1 if j + 1 <= len(self.inc_list[self.obs[i].item()]) else 0 for j in range(self.max_actions)]
            action_mask += a_mask
        action_mask = np.array(action_mask)
        self.success = self.obs.squeeze() == self.types
        return onehot_obs, self.types, action_mask

    def step(self, actions):
        taken_path = dict.fromkeys(self.graph.es.indices, 0)
        next_obs = self.obs.copy()
        rewards = np.zeros(next_obs.squeeze().shape)
        action_mask = []

        for i, a in enumerate(actions):
            cur_pos = self.obs[i].item()
            assert a + 1 <= len(self.inc_list[cur_pos])
            if cur_pos != self.types[i]:
                path = self.inc_list[cur_pos][a]
                target = self.adj_list[cur_pos][a]
                next_obs[i] = target
                taken_path[path] += 1
                a_mask = [1 if j + 1 <= len(self.inc_list[target]) else 0 for j in range(self.max_actions)]
                action_mask += a_mask
            else:
                next_obs[i] = cur_pos
                a_mask = [1 if j + 1 <= len(self.inc_list[cur_pos]) else 0 for j in range(self.max_actions)]
                action_mask += a_mask
        
        for i, a in enumerate(actions):
            if self.obs[i].item() != self.types[i]:
                cur_pos = self.obs[i].item()
                path = self.inc_list[cur_pos][a]
                target = self.adj_list[cur_pos][a]

                rewards[i] = - ((taken_path[path] / self.num_agents) ** self.graph.es['exp'][path]) * self.graph.es['coef'][path]

            else:
                rewards[i] = 0

        self.obs = next_obs

        onehot_obs = get_cong_obs_1hot_batch(self.obs, self.vertex_size)
        action_mask = np.array(action_mask)
        self.time_step += 1

        self.success = self.obs.squeeze() == self.types
        
        if self.time_step < self.num_steps:
            done = self.obs.squeeze() == self.types
        else:
            done = np.full((self.num_agents, ), True)
        return onehot_obs, rewards, done, action_mask


def main():
    raise NotImplementedError
  


if __name__ == "__main__":
    main()