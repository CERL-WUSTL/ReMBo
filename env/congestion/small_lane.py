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
        self.agent_per_step = config.agent_per_step
        assert config.num_agents % self.agent_per_step == 0
        self.num_steps = config.max_steps
        self.centralized_view = centralized_view
        self.graph = ig.Graph([(1, 2), (1, 3),
                               (2, 3), (3, 2),
                               (2, 4), (3, 5),
                               (4, 5), (5, 4),
                               (4, 6), (5, 7)], directed=True)

        self.lane_exp = [1, 1]
        self.lane_coef = [1, 3]
        self.lane_capacity = self.agent_per_step
        self.num_types = 2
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
        
        self.types = np.random.choice(range(self.num_types), self.num_agents)
        self.env_types = self.types + 6
        self.obs = np.concatenate([np.ones((self.agent_per_step, 1), dtype=np.int32),
                                   np.zeros((self.num_agents - self.agent_per_step, 1), dtype=np.int32)], axis=0)
        onehot_obs = get_cong_obs_1hot_batch(self.obs, self.vertex_size)

        action_mask = []
        for i in range(self.num_agents):
            if self.obs[i].item() == 0:
                a_mask = [1 for j in range(self.max_actions)]
            else:
                a_mask = [1 if j + 1 <= len(self.inc_list[self.obs[i].item()]) else 0 for j in range(self.max_actions)]
            action_mask += a_mask
        action_mask = np.array(action_mask)

        self.success = self.obs.squeeze() == self.env_types
        return onehot_obs, self.types, action_mask

    def step(self, actions):
        next_obs = self.obs.copy()
        rewards = np.zeros(next_obs.squeeze().shape)
        action_mask = []
        cur_lane_util = np.zeros((6,), dtype=np.int32)
        picked_lane = np.full((self.num_agents,), -1)

        change_lane = np.zeros((2,), dtype=np.int32)
        affected_agents = np.zeros((self.num_agents,), dtype=np.int32)
        self.time_step += 1

        for i, a in enumerate(actions):
            cur_pos = self.obs[i].item()
            assert a + 1 <= len(self.inc_list[cur_pos]) or cur_pos == 0 or cur_pos >= 6, print(i, a, cur_pos)
            if cur_pos == 0:
                a_mask = [1 for j in range(self.max_actions)]
                action_mask += a_mask
                if i // self.agent_per_step == self.time_step:
                    next_obs[i] = 1
                else:
                    next_obs[i] = cur_pos


            elif cur_pos == 1:
                if a == 0:
                    next_obs[i] = 2
                    cur_lane_util[0] += 1
                    picked_lane[i] = 0
                else:
                    next_obs[i] = 3
                    cur_lane_util[3] += 1
                    picked_lane[i] = 3
                a_mask = [1 for j in range(self.max_actions)]
                action_mask += a_mask

            elif cur_pos == 2:
                if a == 0:
                    next_obs[i] = 4
                    cur_lane_util[1] += 1
                    picked_lane[i] = 1
                else:
                    change_lane[0] += 1
                    next_obs[i] = 5
                    cur_lane_util[4] += 1
                    picked_lane[i] = 4
                a_mask = [1 for j in range(self.max_actions)]
                action_mask += a_mask

            elif cur_pos == 3:
                if a == 0:
                    next_obs[i] = 5
                    cur_lane_util[4] += 1
                    picked_lane[i] = 4
                else:
                    change_lane[0] += 1
                    next_obs[i] = 4
                    cur_lane_util[1] += 1
                    picked_lane[i] = 1
                a_mask = [1 for j in range(self.max_actions)]
                action_mask += a_mask

            elif cur_pos == 4:
                if a == 0:
                    next_obs[i] = 6
                    cur_lane_util[2] += 1
                    picked_lane[i] = 2
                else:
                    change_lane[1] += 1
                    next_obs[i] = 7
                    cur_lane_util[5] += 1
                    picked_lane[i] = 5
                a_mask = [1 for j in range(self.max_actions)]
                action_mask += a_mask

            elif cur_pos == 5:
                if a == 0:
                    next_obs[i] = 7
                    cur_lane_util[5] += 1
                    picked_lane[i] = 5
                else:
                    change_lane[1] += 1
                    next_obs[i] = 6
                    cur_lane_util[2] += 1
                    picked_lane[i] = 2
                a_mask = [1 for j in range(self.max_actions)]
                action_mask += a_mask

            elif cur_pos == 6:
                if a == 0:
                    next_obs[i] = 6
                else:
                    next_obs[i] = 6
                a_mask = [1 for j in range(self.max_actions)]
                action_mask += a_mask


            elif cur_pos == 7:
                if a == 0:
                    next_obs[i] = 7
                else:
                    next_obs[i] = 7
                a_mask = [1 for j in range(self.max_actions)]
                action_mask += a_mask
                
        for i in range(self.num_agents):
            if self.obs[i].item() < 4 and self.obs[i].item() > 0:
                affected_agents[i] += change_lane[0].item()
            if self.obs[i].item() < 6 and self.obs[i].item() > 0:
                affected_agents[i] += change_lane[1].item()
        
        for i, a in enumerate(actions):
            if self.obs[i].item() < 6 and self.obs[i].item() > 0:
                if picked_lane[i] == 0:
                    rewards[i] -= (((cur_lane_util[0] + cur_lane_util[1] + \
                                      cur_lane_util[2] + 2 * affected_agents[i].item()) / (self.lane_capacity)) ** self.lane_exp[0]) * self.lane_coef[0]
                elif picked_lane[i] == 1:
                    rewards[i] -= (((cur_lane_util[1] + \
                                      cur_lane_util[2] + 2 * affected_agents[i].item()) / (self.lane_capacity)) ** self.lane_exp[0])  * self.lane_coef[0]
                elif picked_lane[i] == 2:
                    rewards[i] -= (((cur_lane_util[2] + 2 * affected_agents[i].item()) / (self.lane_capacity)) ** self.lane_exp[0])  * self.lane_coef[0]
                    if self.env_types[i] == 6:
                        rewards[i] += 20
                elif picked_lane[i] == 3:
                    rewards[i] -= (((cur_lane_util[3] + cur_lane_util[4] + \
                                      cur_lane_util[5] + 2 * affected_agents[i].item()) / (self.lane_capacity)) ** self.lane_exp[1])  * self.lane_coef[1]
                elif picked_lane[i] == 4:
                    rewards[i] -= (((cur_lane_util[4] + \
                                      cur_lane_util[5] + 2 * affected_agents[i].item()) / (self.lane_capacity)) ** self.lane_exp[1])  * self.lane_coef[1]
                elif picked_lane[i] == 5:
                    rewards[i] -= (((cur_lane_util[5] + 2 * affected_agents[i].item()) / (self.lane_capacity)) ** self.lane_exp[1])  * self.lane_coef[1]
                    if self.env_types[i] == 7:
                        rewards[i] += 20
                

            else:
                rewards[i] = 0

        self.obs = next_obs

        onehot_obs = get_cong_obs_1hot_batch(self.obs, self.vertex_size)
        action_mask = np.array(action_mask)

        self.success = self.obs.squeeze() == self.env_types
        
        if self.time_step < self.num_steps:
            done = self.obs.squeeze() >= 6
        else:
            done = np.full((self.num_agents, ), True)
        return onehot_obs, rewards, done, action_mask


def main():
    config_file = importlib.import_module('.congestion_maintest', 'config')
    config = config_file.get_config()
    env = MainTestCongestion(config.env)
    obs, types, action_mask = env.reset()
    print(obs, types)
    input()
    actions = np.array([0, 0, 0, 0, 0, 0])
    print(actions)
    input()
    obs, reward, done, action_mask = env.step(actions)
    print(obs, reward, done, env.obs, 'action mask: ', action_mask, action_mask.flatten())
    input()
    actions = np.array([0, 0, 0, 0, 0, 0])
    print(actions)
    input()
    obs, reward, done, _, = env.step(actions)
    print(obs, reward, done, env.obs)
    input()
    actions = np.array([0, 0, 0, 0, 0, 0])
    print(actions)
    input()
    obs, reward, done, _, = env.step(actions)
    print(obs, reward, done, env.obs)
    input()
    actions = np.array([0, 0, 0, 0, 0, 0])
    print(actions)
    input()
    obs, reward, done, _, = env.step(actions)
    print(obs, reward, done, env.obs)
    input()
    actions = np.array([0, 0, 0, 0, 0, 0])
    print(actions)
    input()
    obs, reward, done, _, = env.step(actions)
    print(obs, reward, done, env.obs)
    input()
  


if __name__ == "__main__":
    main()