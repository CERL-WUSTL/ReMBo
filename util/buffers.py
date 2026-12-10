import numpy as np
import jax.numpy as jnp
import collections
import gymnasium as gym
import itertools

from util.myfunctools import get_actions_1hot_batch, get_types_1hot_flat, get_actions_nonflat_1hot_batch, get_types_1hot


class MechReplay(object):

    def __init__(self, obs_space: gym.spaces.Box, num_actions: int,
                 num_agents: int, num_types: int, batch_size: int, 
                 capacity: int, mask_actions: bool = False, obs_2d: bool = False):
        self.obs_space = obs_space
        self.num_actions = num_actions
        self.num_agents = num_agents
        self.num_types = num_types
        self.batch_size = batch_size
        self.capacity = capacity
        self.mask_actions = mask_actions
        self.obs_2d = obs_2d
        if self.mask_actions:
            self.batch = collections.namedtuple('Batch', ['obs', 'actions', 'rewards', 
                                                        'obs_next', 'done', 'actions_1hot', 
                                                        'types_1hot', 'compound_obs', 'compound_obs_next', 'action_mask', 'action_mask_next'])
        else:
            self.batch = collections.namedtuple('Batch', ['obs', 'actions', 'rewards', 
                                                        'obs_next', 'done', 'actions_1hot', 
                                                        'types_1hot', 'compound_obs', 'compound_obs_next'])
        self.reset()
        self.size = 0
        self.insert_index = 0

    def reset(self):
        if self.obs_2d:
            compound_obs_size = self.obs_space.shape[-1] + self.num_types

            self.obs = np.empty((self.capacity, *self.obs_space.shape), dtype=self.obs_space.dtype)
            self.obs_next = np.empty((self.capacity, *self.obs_space.shape), dtype=self.obs_space.dtype)
            self.types_1hot = np.empty((self.capacity, self.num_agents, self.num_types), dtype=np.int32)
            self.compound_obs = np.empty((self.capacity, *(list(self.obs_space.shape[:-1]) + [compound_obs_size])), 
                                        dtype=self.obs_space.dtype)
            self.compound_obs_next = np.empty((self.capacity, *(list(self.obs_space.shape[:-1]) + [compound_obs_size])), 
                                            dtype=self.obs_space.dtype)
            self.actions_1hot = np.empty((self.capacity, self.num_agents, self.num_actions,), dtype=np.int32)

        else:
            compound_obs_size = self.obs_space.shape[-1] + self.num_agents * self.num_types

            self.obs = np.empty((self.capacity, *self.obs_space.shape), dtype=self.obs_space.dtype)
            self.obs_next = np.empty((self.capacity, *self.obs_space.shape), dtype=self.obs_space.dtype)
            self.types_1hot = np.empty((self.capacity, self.num_agents * self.num_types), dtype=np.int32)
            self.compound_obs = np.empty((self.capacity, *(list(self.obs_space.shape[:-1]) + [compound_obs_size])), 
                                        dtype=self.obs_space.dtype)
            self.compound_obs_next = np.empty((self.capacity, *(list(self.obs_space.shape[:-1]) + [compound_obs_size])), 
                                            dtype=self.obs_space.dtype)
            self.actions_1hot = np.empty((self.capacity, self.num_agents * self.num_actions,), dtype=np.int32)
        
        
        self.actions = np.empty((self.capacity, self.num_agents,), dtype=np.int32)
        self.rewards = np.empty((self.capacity, self.num_agents,), dtype=np.float32)  
        self.done = np.empty((self.capacity, self.num_agents,), dtype=np.int32)
        
        
        if self.mask_actions:
            self.action_mask = np.empty((self.capacity, self.num_agents * self.num_actions,), dtype=np.int32)
            self.action_mask_next = np.empty((self.capacity, self.num_agents * self.num_actions,), dtype=np.int32)
        


    def insert(self, obs, actions, rewards, obs_next, done, types, action_mask=None, action_mask_next=None):
        if self.mask_actions:
            assert action_mask is not None
        if len(actions.shape) == 1:
            actions = actions.reshape(1, -1)
        added_size = len(actions)
        if self.obs_2d:
            types_1hot = np.array(get_types_1hot(types, self.num_types))
            actions_1hot = np.array(get_actions_nonflat_1hot_batch(actions, self.num_actions))
        else:
            types_1hot = np.array(get_types_1hot_flat(types, self.num_types))
            actions_1hot = np.array(get_actions_1hot_batch(actions, self.num_actions))

        compound_obs = np.concatenate((obs, types_1hot), axis=-1)
        compound_obs_next = np.concatenate((obs_next, types_1hot), axis=-1)
        self.obs[self.insert_index:self.insert_index+added_size] = np.array(obs)
        self.actions[self.insert_index:self.insert_index+added_size] = np.array(actions)
        self.rewards[self.insert_index:self.insert_index+added_size] = np.array(rewards)
        self.obs_next[self.insert_index:self.insert_index+added_size] = np.array(obs_next)
        self.done[self.insert_index:self.insert_index+added_size] = np.array(done)
        self.actions_1hot[self.insert_index:self.insert_index+added_size] = actions_1hot
        self.types_1hot[self.insert_index:self.insert_index+added_size] = types_1hot
        self.compound_obs[self.insert_index:self.insert_index+added_size] = compound_obs
        self.compound_obs_next[self.insert_index:self.insert_index+added_size] = compound_obs_next
        self.insert_index = (self.insert_index + added_size) % self.capacity
        self.size = min(self.size + added_size, self.capacity)
        if self.mask_actions:
            self.action_mask[self.insert_index:self.insert_index+added_size] = np.array(action_mask)
            self.action_mask_next[self.insert_index:self.insert_index+added_size] = np.array(action_mask_next)

    def sample(self, batch_size: int = None):
        if batch_size is None:
            batch_size = self.batch_size
        batch_size = min(self.size, batch_size)
        idx = np.random.choice(self.size, size=batch_size, replace=False)
        if self.mask_actions:
            return self.batch(jnp.array(self.obs[idx]),
                            jnp.array(self.actions[idx]),
                            jnp.array(self.rewards[idx]),
                            jnp.array(self.obs_next[idx]),
                            jnp.array(self.done[idx]),
                            jnp.array(self.actions_1hot[idx]),
                            jnp.array(self.types_1hot[idx]),
                            jnp.array(self.compound_obs[idx]),
                            jnp.array(self.compound_obs_next[idx]),
                            jnp.array(self.action_mask[idx]), 
                            jnp.array(self.action_mask_next[idx]))
        else:
            return self.batch(jnp.array(self.obs[idx]),
                            jnp.array(self.actions[idx]),
                            jnp.array(self.rewards[idx]),
                            jnp.array(self.obs_next[idx]),
                            jnp.array(self.done[idx]),
                            jnp.array(self.actions_1hot[idx]),
                            jnp.array(self.types_1hot[idx]),
                            jnp.array(self.compound_obs[idx]),
                            jnp.array(self.compound_obs_next[idx]))
        


class EvalBuffer(object):

    def __init__(self, obs_space: gym.spaces.Box, num_actions: int,
                 num_agents: int, num_types: int, batch_size: int, 
                 capacity: int, max_timestep: int, eval_count: int, mask_actions: bool = False, obs_2d: bool = False):
        self.obs_space = obs_space
        self.num_actions = num_actions
        self.num_agents = num_agents
        self.num_types = num_types
        self.batch_size = batch_size
        self.capacity = capacity
        self.max_timestep = max_timestep
        self.eval_count = eval_count
        self.mask_actions = mask_actions
        self.obs_2d = obs_2d
        if self.mask_actions:
            self.batch = collections.namedtuple('Batch', ['obs', 'actions', 'rewards', 
                                                        'obs_next', 'done', 'actions_1hot', 'types',
                                                        'types_1hot', 'compound_obs', 'compound_obs_next', 'nopart_actions', 'ic_actions', 'action_mask', 'action_mask_next', 'success'])
        else:
            self.batch = collections.namedtuple('Batch', ['obs', 'actions', 'rewards', 
                                                        'obs_next', 'done', 'actions_1hot', 'types',
                                                        'types_1hot', 'compound_obs', 'compound_obs_next', 'nopart_actions', 'ic_actions'])
        self.reset()
        self.size = 0
        self.insert_index = 0

    def reset(self):
        i_t = jnp.array(list(itertools.product(range(self.num_agents), range(self.num_types))))
        if self.obs_2d:
            compound_obs_size = self.obs_space.shape[-1] + self.num_types

            self.obs = np.empty((self.capacity, self.eval_count, self.max_timestep, *self.obs_space.shape), dtype=self.obs_space.dtype)
            self.obs_next = np.empty((self.capacity, self.eval_count, self.max_timestep, *self.obs_space.shape), dtype=self.obs_space.dtype)
            self.types = np.empty((self.capacity, self.eval_count, self.max_timestep, self.num_agents,), dtype=np.int32)
            self.types_1hot = np.empty((self.capacity, self.eval_count, self.max_timestep, self.num_agents, self.num_types), dtype=np.int32)
            self.compound_obs = np.empty((self.capacity, self.eval_count, self.max_timestep, *(list(self.obs_space.shape[:-1]) + [compound_obs_size])), 
                                        dtype=self.obs_space.dtype)
            self.compound_obs_next = np.empty((self.capacity, self.eval_count, self.max_timestep, *(list(self.obs_space.shape[:-1]) + [compound_obs_size])), 
                                            dtype=self.obs_space.dtype)
            self.actions_1hot = np.empty((self.capacity, self.eval_count, self.max_timestep, self.num_agents, self.num_actions,), dtype=np.int32)

        else:
            compound_obs_size = self.obs_space.shape[-1] + self.num_agents * self.num_types

            self.obs = np.empty((self.capacity, self.eval_count, self.max_timestep, *self.obs_space.shape), dtype=self.obs_space.dtype)
            self.obs_next = np.empty((self.capacity, self.eval_count, self.max_timestep, *self.obs_space.shape), dtype=self.obs_space.dtype)
            self.types = np.empty((self.capacity, self.eval_count, self.max_timestep, self.num_agents,), dtype=np.int32)
            self.types_1hot = np.empty((self.capacity, self.eval_count, self.max_timestep, self.num_agents * self.num_types), dtype=np.int32)
            self.compound_obs = np.empty((self.capacity, self.eval_count, self.max_timestep, *(list(self.obs_space.shape[:-1]) + [compound_obs_size])), 
                                        dtype=self.obs_space.dtype)
            self.compound_obs_next = np.empty((self.capacity, self.eval_count, self.max_timestep, *(list(self.obs_space.shape[:-1]) + [compound_obs_size])), 
                                            dtype=self.obs_space.dtype)
            self.actions_1hot = np.empty((self.capacity, self.eval_count, self.max_timestep, self.num_agents * self.num_actions,), dtype=np.int32)
        
        
        self.actions = np.empty((self.capacity, self.eval_count, self.max_timestep, self.num_agents,), dtype=np.int32)
        self.nopart_actions = np.empty((self.capacity, self.eval_count, self.max_timestep, self.num_agents, self.num_agents), dtype=np.int32)
        self.ic_actions = np.empty((self.capacity, self.eval_count, self.max_timestep, len(i_t), self.num_agents), dtype=np.int32)
        self.rewards = np.empty((self.capacity, self.eval_count, self.max_timestep, self.num_agents,), dtype=np.float32)  
        self.done = np.empty((self.capacity, self.eval_count, self.max_timestep, self.num_agents,), dtype=np.int32)
        
        
        if self.mask_actions:
            self.action_mask = np.empty((self.capacity, self.eval_count, self.max_timestep, self.num_agents * self.num_actions,), dtype=np.int32)
            self.action_mask_next = np.empty((self.capacity, self.eval_count, self.max_timestep, self.num_agents * self.num_actions,), dtype=np.int32)

        self.len_trajectory = np.empty((self.capacity, self.eval_count), dtype=np.int32)
        self.success = np.empty((self.capacity, self.eval_count), dtype=np.float32)
        


    def insert(self, idx, num_eval, timestep, obs, actions, rewards, obs_next, done, types, nopart_actions, ic_actions, action_mask=None, action_mask_next=None, success=None):
        insert_index = idx % self.capacity
        self.size = min(idx + 1, self.capacity)
        if self.mask_actions:
            assert action_mask is not None

        if len(actions.shape) == 1:
            actions = actions.reshape(1, -1)

        if self.obs_2d:
            types_1hot = np.array(get_types_1hot(types, self.num_types))
            actions_1hot = np.array(get_actions_nonflat_1hot_batch(actions, self.num_actions))
        else:
            types_1hot = np.array(get_types_1hot_flat(types, self.num_types))
            actions_1hot = np.array(get_actions_1hot_batch(actions, self.num_actions))

        compound_obs = np.concatenate((obs, types_1hot), axis=-1)
        compound_obs_next = np.concatenate((obs_next, types_1hot), axis=-1)

        self.obs[idx, num_eval, timestep] = np.array(obs)
        self.actions[insert_index, num_eval, timestep] = np.array(actions)
        self.nopart_actions[insert_index, num_eval, timestep] = np.array(nopart_actions)
        self.ic_actions[insert_index, num_eval, timestep] = np.array(ic_actions)
        self.rewards[insert_index, num_eval, timestep] = np.array(rewards)
        self.obs_next[insert_index, num_eval, timestep] = np.array(obs_next)
        self.done[insert_index, num_eval, timestep] = np.array(done)
        self.actions_1hot[insert_index, num_eval, timestep] = actions_1hot
        self.types[insert_index, num_eval, timestep] = np.array(types)
        self.types_1hot[insert_index, num_eval, timestep] = types_1hot
        self.compound_obs[insert_index, num_eval, timestep] = compound_obs
        self.compound_obs_next[insert_index, num_eval, timestep] = compound_obs_next

        self.len_trajectory[insert_index, num_eval] = timestep + 1
        if success:
            self.success[insert_index, num_eval] = success

       
        if self.mask_actions:
            self.action_mask[insert_index, num_eval, timestep] = np.array(action_mask)
            self.action_mask_next[insert_index, num_eval, timestep] = np.array(action_mask_next)

    def get(self, idx, eval_idx):
        len_trajectory = self.len_trajectory[idx, eval_idx].item()

        if self.mask_actions:
            return self.batch(jnp.array(self.obs[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.actions[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.rewards[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.obs_next[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.done[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.actions_1hot[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.types[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.types_1hot[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.compound_obs[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.compound_obs_next[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.nopart_actions[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.ic_actions[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.action_mask[idx, eval_idx, :len_trajectory]), 
                            jnp.array(self.action_mask_next[idx, eval_idx, :len_trajectory]), 
                            jnp.array(self.success[idx, eval_idx]))
        else:
            return self.batch(jnp.array(self.obs[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.actions[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.rewards[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.obs_next[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.done[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.actions_1hot[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.types[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.types_1hot[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.compound_obs[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.compound_obs_next[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.nopart_actions[idx, eval_idx, :len_trajectory]),
                            jnp.array(self.ic_actions[idx, eval_idx, :len_trajectory]))
