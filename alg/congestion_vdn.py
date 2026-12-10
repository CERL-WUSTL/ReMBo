from typing import Sequence, Tuple, Optional
from copy import deepcopy

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core.frozen_dict import FrozenDict
import flax.linen as nn
import collections
import os
import itertools

from gymnasium.spaces import MultiDiscrete
from functools import partial

from network import cnn_net, common

from network.common import Model
from util.buffers import MechReplay, EvalBuffer
from util.myfunctools import get_actions_1hot_batch, get_actions_nonflat_1hot_batch, get_types_1hot_batch, \
    get_types_1hot_flat, get_types_nonflat_1hot_batch, get_types_1hot

from util.myfunctools import PRNGKey, Params, Shape, Dtype, InfoDict
from util.myfunctools import make_onehot


@partial(jax.jit, static_argnums=(5, 6, 7, 8))
def compute_ic_actions(i, t, obs, types_nonflat_1hot, action_mask, num_agents, num_actions, num_types, mechanism_critic_apply_fn, mechanism_critic_params):
    m_type = deepcopy(types_nonflat_1hot)
    t_1hot = jnp.tile(make_onehot(t, num_types), (m_type.shape[0], 1, 1))
    m_type = jax.lax.dynamic_update_slice_in_dim(m_type, t_1hot, i, axis=-2)
    ic_actions = common.greedy_q_actions(num_agents, num_actions, 
                                    mechanism_critic_apply_fn, mechanism_critic_params, 
                                    obs, m_type, action_mask=action_mask)
    return ic_actions


# @partial(jax.jit, static_argnums=(0, 1))
def get_masked_random_actions(num_actions, num_agents, action_mask):
    rand_actions = []
    # numpy instead of jnp: avoids one device round trip per agent, same np.random draws
    action_mask = np.asarray(action_mask)

    for i in range(num_agents):
        action_opts = np.arange(num_actions)[action_mask[i]]
        if len(action_opts) > 0:
            a = np.random.choice(action_opts, 1)
            rand_actions += [a.item()]
        else:
            a = 0
            rand_actions += [a]
        

    return np.array(rand_actions)


@partial(jax.jit, static_argnums=(13, 14, 16, 17, 18, 24, 25, 26, 27, 28, 29, 30))
def _update_jit(mechanism_critic, mechanism_critic_target,
                ind_critic, ind_critic_target,
                saobj_ir1_critic, saobj_ir1_critic_target,
                mech_saobj_ir1_critic, mech_saobj_ir1_critic_target,
                mech_maobj_ir1_critic, mech_maobj_ir1_critic_target,
                ind_ir2_critic, ind_ir2_critic_target,
                batch, gamma, tau, rng, num_agents, num_actions, num_types,
                main_coef, ir1_coef, ir2_coef, ic1_coef, ic2_coef,
                actor_gumbel_temp, actor_straight_through,
                constraint_gumbel_temp, constraint_straight_through,
                vdn, shared_reward, ic_sample_agents):
    
    new_saobj_ir1_critic, new_mech_saobj_ir1_critic, \
        new_mech_maobj_ir1_critic, \
              ir1_critic_update_info, rng = update_critic_ir1(saobj_ir1_critic, saobj_ir1_critic_target,
                                                              mech_saobj_ir1_critic, mech_saobj_ir1_critic_target,
                                                            mech_maobj_ir1_critic, mech_maobj_ir1_critic_target,
                                                            batch, gamma, rng, num_agents, num_actions, num_types,
                                                            vdn, shared_reward)
    
    
    new_mechanism_critic, new_ind_critic, \
        new_ind_ir2_critic, new_mech_maobj_ir1_critic_target, critic_update_info, rng = update_critics(mechanism_critic, mechanism_critic_target,
                                                             ind_critic, ind_critic_target,
                                                             ind_ir2_critic, ind_ir2_critic_target,
                                                             new_saobj_ir1_critic, new_mech_saobj_ir1_critic,
                                                             new_mech_maobj_ir1_critic,
                                                             batch, gamma, rng, num_agents, num_actions, num_types,
                                                             main_coef, ir1_coef, ir2_coef, ic1_coef, ic2_coef,
                                                             actor_gumbel_temp, actor_straight_through,
                                                             constraint_gumbel_temp, constraint_straight_through,
                                                             vdn, shared_reward, ic_sample_agents)
    
    
    new_mechanism_critic_target = target_update(new_mechanism_critic, mechanism_critic_target, tau)
    new_ind_critic_target = target_update(new_ind_critic, ind_critic_target, tau)
    new_saobj_ir1_critic_target = target_update(new_saobj_ir1_critic, saobj_ir1_critic_target, tau)
    new_mech_saobj_ir1_critic_target = target_update(new_mech_saobj_ir1_critic, mech_saobj_ir1_critic_target, tau)
    new_mech_maobj_ir1_critic_target = target_update(new_mech_maobj_ir1_critic, mech_maobj_ir1_critic_target, tau)
    new_ind_ir2_critic_target = target_update(new_ind_ir2_critic, ind_ir2_critic_target, tau)

    return new_mechanism_critic, new_mechanism_critic_target, \
        new_ind_critic, new_ind_critic_target, \
        new_saobj_ir1_critic, new_saobj_ir1_critic_target, \
        new_mech_saobj_ir1_critic, new_mech_saobj_ir1_critic_target, \
        new_mech_maobj_ir1_critic, new_mech_maobj_ir1_critic_target, \
        new_ind_ir2_critic, new_ind_ir2_critic_target, \
            {**critic_update_info, **ir1_critic_update_info}, rng



class CongestionVDN(object):

    def __init__(self,  obs_space, alg_config, net_config, num_actions, num_agents, num_types, rng, max_steps, num_eval):
        self.alg_name = 'mechanism'
        self.num_actions = num_actions
        self.num_agents = num_agents
        self.num_types = num_types
        self.alg_config = alg_config
        self.net_config = net_config
        self.obs_space = obs_space
        self.num_eval = num_eval

        self.epsilon = self.alg_config.epsilon
        self.epsilon_decay_rate = self.alg_config.epsilon_decay_rate
        self.gamma = self.alg_config.gamma
        self.lr_actor = self.alg_config.lr_actor
        self.lr_critic = self.alg_config.lr_critic
        self.lr_actor_peak = self.alg_config.lr_actor_peak
        self.lr_critic_peak = self.alg_config.lr_critic_peak
        self.lr_warmup_steps = self.alg_config.lr_warmup_steps
        self.lr_decay_steps = self.alg_config.lr_decay_steps
        self.lr_end_value = self.alg_config.lr_end_value
        self.lr_decay = self.alg_config.lr_decay
        self.tau = self.alg_config.tau
        self.main_coef = self.alg_config.main_coef
        self.ir1_coef = self.alg_config.ir1_coef
        self.ir2_coef = self.alg_config.ir2_coef
        self.ic1_coef = self.alg_config.ic1_coef
        self.ic2_coef = self.alg_config.ic2_coef
        self.actor_gumbel_temp = self.alg_config.actor_gumbel_temp
        self.actor_straight_through = self.alg_config.actor_straight_through
        self.constraint_gumbel_temp = self.alg_config.constraint_gumbel_temp
        self.constraint_straight_through = self.alg_config.constraint_straight_through
        self.vdn = self.alg_config.vdn
        self.shared_reward = self.alg_config.shared_reward
        self.ic_sample_agents = self.alg_config.get('ic_sample_agents', 0)

        self.replay_buffer = MechReplay(obs_space, num_actions, num_agents, num_types,
                                        self.alg_config.batch_size,
                                        self.alg_config.buffer_size,
                                        mask_actions=True, obs_2d=True) 
        
        self.eval_buffer = EvalBuffer(obs_space, num_actions, num_agents, num_types,
                                        self.alg_config.batch_size,
                                        self.alg_config.eval_buffer_size, max_steps, num_eval,
                                        mask_actions=True, obs_2d=True) 

        self.rng = rng

        self.update_count = 0

        self.create_networks()


    def create_networks(self):

        rng, mechanism_critic_key, ind_critic_key, ind_ir2_critic_key, \
                 saobj_ir1_critic_key, mech_saobj_ir1_critic_key, mech_maobj_ir1_critic_key = jax.random.split(self.rng, 7)


        mechanism_critic_def = cnn_net.CritictCNNVDN(self.num_agents, self.num_actions,
                                                  self.net_config.n_filters,
                                                self.net_config.kernel,
                                                self.net_config.stride,
                                        self.net_config.n_h1, self.net_config.n_h2,
                                        self.net_config.index)

        ind_critic_def = cnn_net.CritictCNNNAgent(self.num_agents, self.num_actions,
                                                  self.net_config.n_filters,
                                                self.net_config.kernel,
                                                self.net_config.stride,
                                        self.net_config.n_h1, self.net_config.n_h2,
                                            self.net_config.index,
                                            self.net_config.bayes)

        
        saobj_ir1_critic_def = cnn_net.CritictCNN1AgentNoPart(self.num_agents, self.num_actions,
                                                              self.net_config.n_filters,
                                                                self.net_config.kernel,
                                                                self.net_config.stride,
                                                        self.net_config.n_h1, self.net_config.n_h2,
                                            self.net_config.index,
                                            self.net_config.bayes)        
        

        mech_saobj_ir1_critic_def = cnn_net.CritictCNN1AgentNoPartVDN(self.num_agents, self.num_actions,
                                                              self.net_config.n_filters,
                                                                self.net_config.kernel,
                                                                self.net_config.stride,
                                                        self.net_config.n_h1, self.net_config.n_h2,
                                                        self.net_config.index)        

        
        mech_maobj_ir1_critic_def = cnn_net.CritictCNNNAgentNoPartVDN(self.num_agents, self.num_actions,
                                                                      self.num_types,
                                                              self.net_config.n_filters,
                                                            self.net_config.kernel,
                                                            self.net_config.stride,
                                 self.net_config.n_h1, self.net_config.n_h2,
                                            self.net_config.index)

        
        ind_ir2_critic_def = cnn_net.CritictCNNNAgent(self.num_agents, self.num_actions,
                                                      self.net_config.n_filters,
                                                    self.net_config.kernel,
                                                    self.net_config.stride,
                                            self.net_config.n_h1, self.net_config.n_h2,
                                            self.net_config.index,
                                            self.net_config.bayes)
        
        if self.lr_decay:
            
            lr_sched_critic = optax.warmup_cosine_decay_schedule(init_value=self.lr_critic, peak_value=self.lr_critic_peak,
                                                                    warmup_steps=self.lr_warmup_steps,
                                                                    decay_steps=self.lr_decay_steps, end_value=self.lr_end_value)

        else:
            lr_sched_critic = self.lr_critic


        obs = self.obs_space.sample()[np.newaxis]
        obs = jnp.array(obs)

        actions = MultiDiscrete([self.num_actions for i in range(self.num_agents)]).sample()[np.newaxis]
        actions_1hot = get_actions_nonflat_1hot_batch(actions, self.num_actions)
        action_mask = actions_1hot.copy()

        types = MultiDiscrete([self.num_types for i in range(self.num_agents)]).sample()[np.newaxis]
        types_1hot = get_types_nonflat_1hot_batch(types, self.num_types)
        swapped_types_1hot = jnp.swapaxes(get_types_nonflat_1hot_batch(types, self.num_types), 0, 1)


        compound_obs = jnp.array(np.concatenate((obs, types_1hot), axis=-1))

        
        
        mechanism_critic = Model.create(mechanism_critic_def,
                                        inputs=[mechanism_critic_key, obs, types_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        ind_critic = Model.create(ind_critic_def,
                                        inputs=[ind_critic_key, obs, swapped_types_1hot, actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        


        ir1_actions_1hot = jnp.array([actions_1hot for _ in range(self.num_agents)])
        
        saobj_ir1_critic = Model.create(saobj_ir1_critic_def,
                                        inputs=[saobj_ir1_critic_key,  obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1)), ir1_actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        mech_saobj_ir1_critic = Model.create(mech_saobj_ir1_critic_def,
                                        inputs=[mech_saobj_ir1_critic_key,  obs, swapped_types_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        

        mech_maobj_ir1_critic = Model.create(mech_maobj_ir1_critic_def,
                                        inputs=[mech_maobj_ir1_critic_key, obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1))],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        
        ind_ir2_critic = Model.create(ind_ir2_critic_def,
                                        inputs=[ind_ir2_critic_key, obs, swapped_types_1hot, actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        
        mechanism_critic_target = Model.create(mechanism_critic_def,
                                        inputs=[mechanism_critic_key, obs, types_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))


        ind_critic_target = Model.create(ind_critic_def,
                                        inputs=[ind_critic_key, obs, swapped_types_1hot, actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))

        saobj_ir1_critic_target = Model.create(saobj_ir1_critic_def,
                                        inputs=[saobj_ir1_critic_key,  obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1)), ir1_actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        mech_saobj_ir1_critic_target = Model.create(mech_saobj_ir1_critic_def,
                                        inputs=[mech_saobj_ir1_critic_key,  obs, swapped_types_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        mech_maobj_ir1_critic_target = Model.create(mech_maobj_ir1_critic_def,
                                        inputs=[mech_maobj_ir1_critic_key, obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1))],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        ind_ir2_critic_target = Model.create(ind_ir2_critic_def,
                                        inputs=[ind_ir2_critic_key, obs, swapped_types_1hot, actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))

        self.mechanism_critic = mechanism_critic
        self.ind_critic = ind_critic
        self.saobj_ir1_critic = saobj_ir1_critic
        self.mech_saobj_ir1_critic = mech_saobj_ir1_critic
        self.mech_maobj_ir1_critic = mech_maobj_ir1_critic
        self.ind_ir2_critic = ind_ir2_critic

        self.mechanism_critic_target = mechanism_critic_target
        self.ind_critic_target = ind_critic_target
        self.saobj_ir1_critic_target = saobj_ir1_critic_target
        self.mech_saobj_ir1_critic_target = mech_saobj_ir1_critic_target
        self.mech_maobj_ir1_critic_target = mech_maobj_ir1_critic_target
        self.ind_ir2_critic_target = ind_ir2_critic_target
        

        self.rng = rng

    def insert_transition(self, obs, actions, rewards, obs_next, done, types, action_mask, action_mask_next):
        self.replay_buffer.insert(obs, actions, rewards, obs_next, done, types, action_mask, action_mask_next)

    
    def insert_eval_transition(self, idx, num_eval, time_step, obs, actions, rewards, obs_next, done, types, 
                               nopart_actions, ic_actions, action_mask, action_mask_next, success):
        self.eval_buffer.insert(idx, num_eval, time_step, obs, actions, rewards, obs_next, done, types, 
                                nopart_actions, ic_actions, action_mask, action_mask_next, success)
    

    def greedy_policy(self, obs, types, action_mask):
        compound_obs = jnp.array(np.concatenate((obs, get_types_1hot(types, self.num_types)), axis=-1))
        types_1hot = get_types_1hot(types, self.num_types)
        actions = common.greedy_q_actions(self.num_agents, self.num_actions, 
                                  self.mechanism_critic.apply_fn, self.mechanism_critic.params, 
                                  obs, types_1hot, action_mask=action_mask)
        actions = np.array(actions.reshape(-1))
        return actions
    
    def greedy_nopart_policy(self, obs, types, action_mask):
        obs = jnp.expand_dims(obs, axis=0)
        types = jnp.expand_dims(types, axis=0)
        action_mask = jnp.expand_dims(action_mask, axis=0)

        types_nonflat_1hot = get_types_nonflat_1hot_batch(types, self.num_types)

        expand_types = jnp.tile(types_nonflat_1hot, (self.num_agents, 1, 1, 1))
    
        for i in range(self.num_agents):
            expand_types = expand_types.at[i, ..., i, :].set(0)

        single_types = jnp.zeros((self.num_agents, 1, self.num_types))

        for i in range(self.num_agents):
            single_types = single_types.at[i, ..., :].set(types_nonflat_1hot[:, i, :])

        single_action_mask = jnp.zeros((self.num_agents, 1, self.num_actions))

        for i in range(self.num_agents):
            single_action_mask = single_action_mask.at[i, ..., :].set(action_mask[:, i * self.num_actions : (i+1) * self.num_actions])


        expand_action_mask = jnp.tile(action_mask, (self.num_agents, 1, 1))

        nopart_multi_policy = common.greedy_nopart_multi_q_actions(self.num_agents, self.num_actions, 
                                                        self.mech_maobj_ir1_critic.apply_fn, 
                                                        self.mech_maobj_ir1_critic.params, obs, expand_types,
                                                        action_mask=expand_action_mask)
            
        nopart_single_policy = common.greedy_nopart_single_q_actions(self.num_agents, self.num_actions, 
                                                    self.mech_saobj_ir1_critic.apply_fn, 
                                                    self.mech_saobj_ir1_critic.params, obs, single_types,
                                                    action_mask=single_action_mask)

        for i in range(self.num_agents):
            nopart_multi_policy  = nopart_multi_policy.at[i, ..., i].set(nopart_single_policy[i])

        return np.array(nopart_multi_policy.squeeze())
    
    def greedy_ic_policy(self, obs, types, action_mask):
        obs = jnp.expand_dims(obs, axis=0)
        types = jnp.expand_dims(types, axis=0)
        action_mask = jnp.expand_dims(action_mask, axis=0)

        types_nonflat_1hot = get_types_nonflat_1hot_batch(types, self.num_types)
        i_t = jnp.array(list(itertools.product(range(self.num_agents), range(self.num_types))))
        ic_actions = jax.vmap(compute_ic_actions, (0, 0, None, None, None, None, None, None, None, None), 0)(i_t.T[0], i_t.T[1], obs, types_nonflat_1hot, 
                                                                                                       action_mask, self.num_agents, 
                                                            self.num_actions, self.num_types, self.mechanism_critic.apply_fn,
                                                            self.mechanism_critic.params)
        return ic_actions.squeeze()

    def env_policy(self, obs, types, epsilon, action_mask):
        actions = self.greedy_policy(obs, types, action_mask)

        bool_action_mask = jnp.array(action_mask.astype(bool)).reshape(self.num_agents, -1)
        rand_actions = get_masked_random_actions(self.num_actions, self.num_agents, bool_action_mask)
        r = np.random.rand(self.num_agents)

        actions[r < epsilon] = rand_actions[r < epsilon]

        return actions
    
    def compute_loss(self, obs, types, taken_policy, nopart_actions, ic_actions, action_mask):
        if self.alg_config.get('eval_loss_per_step', False) and len(obs.shape) == 3:
            # score one time step at a time to bound memory for large N; every loss is a mean
            # over equal-sized per-step slices, so averaging per-step losses gives the same result
            losses = np.array([self._compute_loss(obs[t:t+1], types[t:t+1], taken_policy[t:t+1],
                                                  nopart_actions[t:t+1], ic_actions[t:t+1], action_mask[t:t+1])
                               for t in range(obs.shape[0])])
            return tuple(losses.mean(axis=0).tolist())

        return self._compute_loss(obs, types, taken_policy, nopart_actions, ic_actions, action_mask)

    def _compute_loss(self, obs, types, taken_policy, nopart_actions, ic_actions, action_mask):
        ir1_loss, ir2_loss, ic1_loss, ic2_loss = compute_loss(obs, types, taken_policy,
                                                              nopart_actions, ic_actions,
                                                              action_mask,
                                                    self.ind_critic, 
                                                    self.ind_ir2_critic,  
                                                    self.saobj_ir1_critic,
                                                    self.num_agents, self.num_actions, self.num_types)

        return np.array(ir1_loss).item(), np.array(ir2_loss).item(), \
            np.array(ic1_loss).item(), np.array(ic2_loss).item()

    def train(self):
        if self.replay_buffer.size < self.alg_config.batch_size:
            return None
        
        batch = self.replay_buffer.sample(self.alg_config.batch_size)

        new_mechanism_critic, new_mechanism_critic_target, \
        new_ind_critic, new_ind_critic_target, \
        new_saobj_ir1_critic, new_saobj_ir1_critic_target, \
        new_mech_saobj_ir1_critic, new_mech_saobj_ir1_critic_target, \
        new_mech_maobj_ir1_critic, new_mech_maobj_ir1_critic_target, \
        new_ind_ir2_critic, new_ind_ir2_critic_target, \
            info, rng = _update_jit(
                                    self.mechanism_critic, self.mechanism_critic_target,
                                    self.ind_critic, self.ind_critic_target,
                                    self.saobj_ir1_critic, self.saobj_ir1_critic_target,
                                    self.mech_saobj_ir1_critic, self.mech_saobj_ir1_critic_target,
                                    self.mech_maobj_ir1_critic, self.mech_maobj_ir1_critic_target,
                                    self.ind_ir2_critic, self.ind_ir2_critic_target,
                                    batch, self.gamma, self.tau, self.rng,
                                    self.num_agents, self.num_actions, self.num_types,
                                    self.main_coef, self.ir1_coef, self.ir2_coef, self.ic1_coef, self.ic2_coef,
                                    self.actor_gumbel_temp, self.actor_straight_through,
                                    self.constraint_gumbel_temp, self.constraint_straight_through,
                                    self.vdn, self.shared_reward, self.ic_sample_agents)


        self.mechanism_critic = new_mechanism_critic
        self.ind_critic = new_ind_critic
        self.saobj_ir1_critic = new_saobj_ir1_critic
        self.mech_saobj_ir1_critic = new_mech_saobj_ir1_critic
        self.mech_maobj_ir1_critic = new_mech_maobj_ir1_critic
        self.ind_ir2_critic = new_ind_ir2_critic
        self.mechanism_critic_target = new_mechanism_critic_target
        self.ind_critic_target = new_ind_critic_target
        self.saobj_ir1_critic_target = new_saobj_ir1_critic_target
        self.mech_saobj_ir1_critic_target = new_mech_saobj_ir1_critic_target
        self.mech_maobj_ir1_critic_target = new_mech_maobj_ir1_critic_target
        self.ind_ir2_critic_target = new_ind_ir2_critic_target
        self.rng = rng

        info['mechanism_critic_loss'].block_until_ready()

        self.update_count += 1

        return info


def update_critic_ir1(saobj_ir1_critic: Model, saobj_ir1_critic_target: Model,
                      mech_saobj_ir1_critic: Model, mech_saobj_ir1_critic_target: Model,
                      mech_maobj_ir1_critic: Model, mech_maobj_ir1_critic_target: Model,
                    batch: collections.namedtuple, 
                    gamma: float, rng: PRNGKey, num_agents: int, num_actions: int, num_types: int,
                    vdn: bool, shared_reward: bool) -> Tuple[Model, InfoDict]:

    rng, key1, key2 = jax.random.split(rng, 3)

    bs, ags, _ = batch.types_1hot.shape

    expand_types = jnp.tile(batch.types_1hot, (num_agents, 1, 1, 1))

    unmasked_expand_types = expand_types.copy()
    
    for i in range(num_agents):
        expand_types = expand_types.at[i, ..., i, :].set(0)
        
    single_types = jnp.swapaxes(batch.types_1hot, 0, 1)

    single_action_mask = jnp.zeros((num_agents, bs, num_actions))

    for i in range(num_agents):
        single_action_mask = single_action_mask.at[i, ..., :].set(batch.action_mask[:, i * num_actions : (i+1) * num_actions])

    single_action_mask_next = jnp.zeros((num_agents, bs, num_actions))

    for i in range(num_agents):
        single_action_mask_next = single_action_mask_next.at[i, ..., :].set(batch.action_mask_next[:, i * num_actions : (i+1) * num_actions])


    mech_saobj_ir1_actions = common.greedy_nopart_single_q_actions(num_agents, num_actions, 
                                                mech_saobj_ir1_critic.apply_fn, 
                                                mech_saobj_ir1_critic.params, batch.obs_next, single_types, 
                                                single_action_mask_next)
    next_single_policy_target = mech_saobj_ir1_actions
    mech_saobj_ir1_actions = jnp.expand_dims(mech_saobj_ir1_actions, axis=-1)

    mech_saobj_ir1_target_out = mech_saobj_ir1_critic_target(batch.obs_next, single_types)

    mech_saobj_ir1_target_out = jnp.take_along_axis(mech_saobj_ir1_target_out, mech_saobj_ir1_actions, axis=-1)

    mech_maobj_ir1_actions = common.greedy_nopart_multi_q_actions(num_agents, num_actions, 
                                                mech_maobj_ir1_critic.apply_fn, 
                                                mech_maobj_ir1_critic.params, batch.obs_next, expand_types, 
                                                batch.action_mask_next)
    next_multi_policy_target = mech_maobj_ir1_actions
    mech_maobj_ir1_actions = jnp.expand_dims(mech_maobj_ir1_actions, axis=-1)

    mech_maobj_ir1_target_out = mech_maobj_ir1_critic_target(batch.obs_next, expand_types).reshape((num_agents, -1, num_agents, num_actions))

    mech_maobj_ir1_target_out = jnp.take_along_axis(mech_maobj_ir1_target_out, mech_maobj_ir1_actions, axis=-1).squeeze(axis=-1)

    expand_rewards = jnp.tile(batch.rewards, (num_agents, 1, 1))

    expand_rewards_sum = expand_rewards.sum(axis=-1, keepdims=True)

    expand_done = jnp.tile(batch.done, (num_agents, 1, 1))

    for i in range(num_agents):
        expand_done = expand_done.at[i, ..., i].set(1)

    expand_done_all = jnp.all(expand_done == 1, axis=-1, keepdims=True).astype(int)

    ith_rewards = jnp.zeros_like(expand_rewards_sum)
    ith_done = jnp.zeros_like(expand_done_all)

    for i in range(num_agents):
        ith_rewards = ith_rewards.at[i, ..., 0].set(batch.rewards[:, i])
        ith_done = ith_done.at[i, ..., 0].set(batch.done[:, i])

    minus_ith_rewards = expand_rewards_sum - ith_rewards


    mech_saobj_critic_td_target = ith_rewards + gamma * (1 - ith_done) * mech_saobj_ir1_target_out

    if vdn:
        mech_maobj_critic_td_target = minus_ith_rewards + gamma * (1 - expand_done_all) * mech_maobj_ir1_target_out.sum(axis=-1, keepdims=True)

    else:
        if shared_reward:
            mech_maobj_critic_td_target = jnp.tile(minus_ith_rewards, (1, 1, num_agents)) + \
                gamma * (1 - jnp.tile(expand_done_all, (1, 1, num_agents))) * mech_maobj_ir1_target_out
        else:
            mech_maobj_critic_td_target = expand_rewards + \
                gamma * (1 - expand_done) * mech_maobj_ir1_target_out


    for i in range(num_agents):
        next_multi_policy_target = next_multi_policy_target.at[i, ..., i].set(next_single_policy_target[i, :])

    next_policy_target_1hot = jax.vmap(get_actions_1hot_batch, (0, None), 0)(next_multi_policy_target, num_actions)
    next_policy_target_1hot = next_policy_target_1hot.reshape(num_agents, bs, num_agents, -1)

    saobj_ir1_target_out = saobj_ir1_critic_target(batch.obs_next, unmasked_expand_types, next_policy_target_1hot)

    saobj_ir1_critic_td_target = ith_rewards + gamma * (1 - ith_done) * saobj_ir1_target_out


    def saobj_ir1_critic_loss_fn(saobj_ir1_critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        saobj_q = saobj_ir1_critic.apply({'params': saobj_ir1_critic_params}, batch.obs, unmasked_expand_types, jnp.tile(batch.actions_1hot, (num_agents, 1, 1, 1)))

        saobj_ir1_critic_loss = ((jax.lax.stop_gradient(saobj_ir1_critic_td_target) - saobj_q)**2).mean()

        return saobj_ir1_critic_loss, {
            'saobj_ir1_critic_loss': saobj_ir1_critic_loss,
            'saobj_ir1_critic_q': saobj_q.mean(),
        }
    

    def mech_saobj_ir1_critic_loss_fn(mech_saobj_ir1_critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:


        mech_saobj_q = mech_saobj_ir1_critic.apply({'params': mech_saobj_ir1_critic_params}, batch.obs, single_types)

        mech_saobj_q = (mech_saobj_q * jnp.swapaxes(batch.actions_1hot, 0, 1)).sum(axis=-1, keepdims=True)

        mech_saobj_critic_loss = ((jax.lax.stop_gradient(mech_saobj_critic_td_target) - mech_saobj_q)**2).mean()

        return mech_saobj_critic_loss, {
            'mech_saobj_critic_loss': mech_saobj_critic_loss,
            'mech_saobj_critic_q': mech_saobj_q.mean(),
        }
    

    def mech_maobj_ir1_critic_loss_fn(mech_maobj_ir1_critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        mech_maobj_q = mech_maobj_ir1_critic.apply({'params': mech_maobj_ir1_critic_params}, batch.obs, expand_types).reshape(num_agents, -1, num_agents, num_actions)

        if vdn:
            mech_maobj_q = (mech_maobj_q * jnp.tile(batch.actions_1hot, (num_agents, 1, 1, 1))).sum(axis=-1).sum(axis=-1, keepdims=True)
        else:

            mech_maobj_q = (mech_maobj_q * jnp.tile(batch.actions_1hot, (num_agents, 1, 1, 1))).sum(axis=-1)

        mech_maobj_ir1_critic_loss = ((jax.lax.stop_gradient(mech_maobj_critic_td_target) - mech_maobj_q)**2).mean()

        return mech_maobj_ir1_critic_loss, {
            'mech_maobj_ir1_critic_loss': mech_maobj_ir1_critic_loss,
            'mech_maobj_ir1_critic_q': mech_maobj_q.mean(),
        }
    
    new_saobj_ir1_critic, new_saobj_ir1_critic_info = saobj_ir1_critic.apply_gradient(saobj_ir1_critic_loss_fn)

    new_mech_saobj_ir1_critic, new_mech_saobj_ir1_critic_info = mech_saobj_ir1_critic.apply_gradient(mech_saobj_ir1_critic_loss_fn)

    new_mech_maobj_ir1_critic, new_mech_maobj_ir1_critic_info = mech_maobj_ir1_critic.apply_gradient(mech_maobj_ir1_critic_loss_fn)

    return new_saobj_ir1_critic, new_mech_saobj_ir1_critic, \
        new_mech_maobj_ir1_critic, \
            {**new_saobj_ir1_critic_info,
             **new_mech_saobj_ir1_critic_info,
             **new_mech_maobj_ir1_critic_info}, rng


def update_critics(mechanism_critic: Model, mechanism_critic_target: Model,
                  ind_critic: Model, ind_critic_target: Model,
                  ind_ir2_critic: Model, ind_ir2_critic_target: Model,
                  saobj_ir1_critic: Model, mech_saobj_ir1_critic: Model,
                  mech_maobj_ir1_critic: Model,
                    batch: collections.namedtuple, 
                    gamma: float, rng: PRNGKey, num_agents: int, num_actions: int,
                    num_types: int, main_coef: float, ir1_coef: float, 
                    ir2_coef: float, ic1_coef: float, ic2_coef: float,
                    actor_gumbel_temp: float, actor_straight_through: bool,
                    constraint_gumbel_temp: float, constraint_straight_through: bool,
                    vdn: bool, shared_reward: bool, ic_sample_agents: int = 0) -> Tuple[Model, InfoDict]: 
    
    rng, _rng, key1, key2, key3, key4 = jax.random.split(rng, 6)

    key_list1 = jax.random.split(_rng, num_agents * num_types)

    rng, _rng = jax.random.split(_rng, 2)

    key_list2 = jax.random.split(_rng, num_agents * num_types)

    bs = batch.obs.shape[0]

    swapped_types_1hot = jnp.swapaxes(batch.types_1hot, 0, 1)

    next_policy = common.greedy_q_actions(num_agents, num_actions, 
                                                mechanism_critic.apply_fn, 
                                                mechanism_critic.params, batch.obs_next, 
                                                batch.types_1hot,
                                                action_mask=batch.action_mask_next)
    next_policy = jnp.expand_dims(next_policy, axis=-1)

    next_policy_1hot = get_actions_nonflat_1hot_batch(next_policy, num_actions)

    mechanism_critic_target_out = mechanism_critic_target(batch.obs_next, batch.types_1hot).reshape(-1, num_agents, num_actions)

    mechanism_critic_target_out = jnp.take_along_axis(mechanism_critic_target_out, next_policy, axis=-1).squeeze(axis=-1)

    if vdn:
        mechanism_critic_td_target = batch.rewards.sum(axis=-1, keepdims=True) + gamma * \
                            (1 - jnp.all(batch.done == 1, axis=-1, keepdims=True).astype(int)
                             ) * mechanism_critic_target_out.sum(axis=-1, keepdims=True)
    else:
        if shared_reward:
            mechanism_critic_td_target = jnp.tile(batch.rewards.sum(axis=-1, keepdims=True), (1, num_agents)) + gamma * \
                                (1 - jnp.tile(jnp.all(batch.done == 1, axis=-1, keepdims=True).astype(int)
                                              , (1, num_agents))) * mechanism_critic_target_out
        else:
            mechanism_critic_td_target = batch.rewards + gamma * \
                                (1 - batch.done) * mechanism_critic_target_out

    ind_critic_target_out = (ind_critic_target(batch.obs_next, swapped_types_1hot, 
                                               next_policy_1hot) * next_policy_1hot).sum(axis=-1)


    ind_critic_td_target = batch.rewards + gamma * \
                        (1 - batch.done) * ind_critic_target_out
    
    
    ind_ir2_critic_next_actions = ind_ir2_critic(batch.obs_next, swapped_types_1hot, next_policy_1hot) * (batch.action_mask.reshape(bs, num_agents, num_actions)) + \
        (1 - batch.action_mask.reshape(bs, num_agents, num_actions)) * 1e-8

    
    ind_ir2_critic_next_actions = jnp.argmax(ind_ir2_critic_next_actions, axis=-1, keepdims=True)

    ind_ir2_critic_target_out = ind_ir2_critic_target(batch.obs_next, swapped_types_1hot, next_policy_1hot)


    ind_ir2_critic_target_out = jnp.take_along_axis(ind_ir2_critic_target_out, ind_ir2_critic_next_actions, axis=-1).squeeze(axis=-1)


    ind_ir2_critic_td_target = batch.rewards + gamma * \
                        (1 - batch.done) * ind_ir2_critic_target_out   


    expand_types = jnp.tile(batch.types_1hot, (num_agents, 1, 1, 1))



    unmasked_expand_types = expand_types.copy()
    
    for i in range(num_agents):
        expand_types = expand_types.at[i, ..., i, :].set(0)

    single_types = jnp.zeros((num_agents, bs, num_types))

    for i in range(num_agents):
        single_types = single_types.at[i, ..., :].set(batch.types_1hot[:, i, :])


    single_action_mask = jnp.zeros((num_agents, bs, num_actions))

    for i in range(num_agents):
        single_action_mask = single_action_mask.at[i, ..., :].set(batch.action_mask[:, i * num_actions : (i+1) * num_actions])


    expand_action_mask = jnp.tile(batch.action_mask, (num_agents, 1, 1))

    
    def mechanism_critic_loss_fn(mechanism_critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        q = mechanism_critic.apply({'params': mechanism_critic_params}, batch.obs, batch.types_1hot).reshape(-1, num_agents, num_actions)


        if vdn:

            q = (q * batch.actions_1hot).sum(axis=-1).sum(axis=-1, keepdims=True)

        else:

            q = (q * batch.actions_1hot).sum(axis=-1)


        mechanism_critic_loss = ((jax.lax.stop_gradient(mechanism_critic_td_target) - q)**2).mean()


        nopart_multi_policy = common.greedy_nopart_multi_q_actions(num_agents, num_actions, 
                                                mech_maobj_ir1_critic.apply_fn, 
                                                mech_maobj_ir1_critic.params, batch.obs, expand_types, expand_action_mask)
        
        
        nopart_single_policy = common.greedy_nopart_single_q_actions(num_agents, num_actions, 
                                                    mech_saobj_ir1_critic.apply_fn, 
                                                    mech_saobj_ir1_critic.params, batch.obs, single_types,
                                                    single_action_mask)
        

        for i in range(num_agents):
            nopart_multi_policy  = nopart_multi_policy.at[i, ..., i].set(nopart_single_policy[i])


        nopart_policy_1hot = jax.vmap(get_actions_nonflat_1hot_batch, (0, None), 0)(nopart_multi_policy, num_actions)

        gumbel_actions = common.sample_q_actions_gumbel(key1, num_agents, num_actions, 
                                                   mechanism_critic.apply_fn, mechanism_critic_params, batch.obs, batch.types_1hot, 
                                                   action_mask=batch.action_mask,
                                                   temperature=constraint_gumbel_temp, 
                                                   hard=constraint_straight_through).reshape(-1, num_agents, num_actions)
        
        soft_gumbel_actions = common.sample_q_actions_gumbel(key2, num_agents, num_actions, 
                                                   mechanism_critic.apply_fn, mechanism_critic_params, batch.obs, batch.types_1hot,
                                                   action_mask=batch.action_mask,
                                                   temperature=actor_gumbel_temp, 
                                                   hard=actor_straight_through).reshape(-1, num_agents, num_actions)
        

        ind_critic_q = (ind_critic(batch.obs, swapped_types_1hot, 
                                               gumbel_actions) * gumbel_actions).sum(axis=-1)
        

        ind_critic_q = jnp.expand_dims(ind_critic_q, -1)

        
        ind_ir2_critic_q = ind_ir2_critic(batch.obs, swapped_types_1hot, 
                                               gumbel_actions)
        

        ir2_loss = (jax.nn.relu(ind_ir2_critic_q - ind_critic_q) * (batch.action_mask.reshape(bs, num_agents, num_actions))).mean()


        nopart_saobj_critic_q = saobj_ir1_critic(batch.obs, unmasked_expand_types, nopart_policy_1hot)
        nopart_saobj_critic_q = jnp.swapaxes(nopart_saobj_critic_q, 0, 1)

        ir1_loss = jax.nn.relu(nopart_saobj_critic_q - ind_critic_q).mean()

        def compute_ind_q_mt(i, t, sub_key):            
            m_type = deepcopy(batch.types_1hot)
            t_1hot = jnp.tile(make_onehot(t, num_types), (m_type.shape[0], 1, 1))
            m_type = jax.lax.dynamic_update_slice_in_dim(m_type, t_1hot, i, axis=-2)
            _compound_obs = jnp.concatenate((batch.obs, m_type), -1)

            ic_gumbel_actions = common.sample_q_actions_gumbel(sub_key, num_agents, num_actions, 
                                                mechanism_critic.apply_fn, mechanism_critic_params, batch.obs, m_type, 
                                                action_mask=batch.action_mask,
                                                temperature=constraint_gumbel_temp, hard=constraint_straight_through)
            
            _ind_q_mt = (ind_critic(batch.obs, swapped_types_1hot, 
                                            ic_gumbel_actions.reshape(-1, num_agents, num_actions)) * ic_gumbel_actions.reshape(-1, num_agents, num_actions)).sum(axis=-1)[:, i]
            return _ind_q_mt
        
        def compute_ind_ir2_q_mt(i, t, sub_key):
            m_type = deepcopy(batch.types_1hot)
            t_1hot = jnp.tile(make_onehot(t, num_types), (m_type.shape[0], 1, 1))
            m_type = jax.lax.dynamic_update_slice_in_dim(m_type, t_1hot, i, axis=-2)
            _compound_obs = jnp.concatenate((batch.obs, m_type), -1)
            ic_gumbel_actions = common.sample_q_actions_gumbel(sub_key, num_agents, num_actions, 
                                                mechanism_critic.apply_fn, mechanism_critic_params, batch.obs, m_type,
                                                action_mask=batch.action_mask,
                                                temperature=constraint_gumbel_temp, hard=constraint_straight_through)
            _ind_ir2_q_mt = ind_ir2_critic(batch.obs, swapped_types_1hot,
                                               ic_gumbel_actions.reshape(-1, num_agents, num_actions))[..., i, :]
            return _ind_ir2_q_mt
        

        if ic_sample_agents:
            # IC terms are means over agents: estimate them from a random subset of agents per update
            # (unbiased), since each (agent, type) pair costs a full pass of the mechanism critic
            ic_agents = jax.random.choice(key3, num_agents, (ic_sample_agents,), replace=False)
        else:
            ic_agents = jnp.arange(num_agents)
        n_ic = ic_agents.shape[0]

        i_t = jnp.stack([jnp.repeat(ic_agents, num_types), jnp.tile(jnp.arange(num_types), n_ic)])

        ic1_q = jax.vmap(compute_ind_q_mt)(i_t[0], i_t[1], key_list1[:n_ic * num_types])


        ic2_q = jax.vmap(compute_ind_ir2_q_mt)(i_t[0], i_t[1], key_list2[:n_ic * num_types]) 

        ic1_q = ic1_q.reshape(n_ic, num_types, *ic1_q.shape[1:])

        ic2_q = ic2_q.reshape(n_ic, num_types, *ic2_q.shape[1:])

        ic1_q = jnp.swapaxes(ic1_q, -1, -2)
        ic1_q = jnp.swapaxes(ic1_q, 1, 0)

        ic2_q = jnp.swapaxes(ic2_q, -2, -3)
        ic2_q = jnp.swapaxes(ic2_q, 1, 0)


        ic_ind_critic_q = ind_critic_q[:, ic_agents]
        ic_action_mask = batch.action_mask.reshape(bs, num_agents, num_actions)[:, ic_agents]

        ic1_loss = jax.nn.relu(ic1_q - ic_ind_critic_q).mean()
        ic2_loss = (jax.nn.relu(ic2_q - jnp.expand_dims(ic_ind_critic_q, axis=-1)) * \
                    jnp.expand_dims(ic_action_mask, axis=-2)).mean()
        

        loss =  main_coef * mechanism_critic_loss + ir1_coef * ir1_loss +  ir2_coef * ir2_loss + ic1_coef * ic1_loss + ic2_coef * ic2_loss

        return loss, {
            'mechanism_critic_loss': mechanism_critic_loss,
            'ir1_constraint_loss1': ir1_loss,
            'ir2_constraint_loss': ir2_loss,
            'ic1_constraint_loss': ic1_loss,
            'ic2_constraint_loss': ic2_loss,
            'compound_loss': loss,
            'mechanism_critic_q': q.mean(),
        }
    

    
    def mech_maobj_ir1_critic_loss_fn(mech_maobj_ir1_critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:

        nopart_multi_policy = common.sample_nopart_multi_q_actions_gumbel(key1, num_agents, num_actions, 
                                                mech_maobj_ir1_critic.apply_fn, 
                                                mech_maobj_ir1_critic_params, batch.obs, expand_types, expand_action_mask,
                                                temperature=constraint_gumbel_temp, hard=constraint_straight_through)
        
        nopart_single_policy = common.sample_nopart_single_q_actions_gumbel(key2, num_agents, num_actions, 
                                                    mech_saobj_ir1_critic.apply_fn, 
                                                    mech_saobj_ir1_critic.params, batch.obs, single_types,
                                                    single_action_mask,
                                                    temperature=constraint_gumbel_temp, hard=constraint_straight_through)
        
        for i in range(num_agents):
            nopart_multi_policy = nopart_multi_policy.at[i, ..., num_actions*i:num_actions*(i+1)].set(nopart_single_policy[i])

        nopart_policy_1hot = nopart_multi_policy.reshape(num_agents, -1, num_agents, num_actions)
        
        main_actions = common.greedy_q_actions(num_agents, num_actions, 
                                            mechanism_critic.apply_fn, mechanism_critic.params, batch.obs,
                                            batch.types_1hot,  
                                            action_mask=batch.action_mask)
        main_actions = get_actions_nonflat_1hot_batch(main_actions, num_actions)

        ind_critic_q = (ind_critic(batch.obs, swapped_types_1hot,
                                               main_actions) * main_actions).sum(axis=-1)

        ind_critic_q = jnp.expand_dims(ind_critic_q, -1)

        nopart_saobj_critic_q = saobj_ir1_critic(batch.obs, unmasked_expand_types, nopart_policy_1hot)
        nopart_saobj_critic_q = jnp.swapaxes(nopart_saobj_critic_q, 0, 1)

        ir1_loss = jax.nn.relu(nopart_saobj_critic_q - ind_critic_q).mean()

        loss = ir1_coef * ir1_loss

        return loss, {
            'ir1_constraint_loss': loss,
        }
    
    def ind_critic_loss_fn(ind_critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        
        q = (ind_critic.apply({'params': ind_critic_params}, batch.obs, swapped_types_1hot, 
                             batch.actions_1hot) * batch.actions_1hot.reshape(-1, num_agents, num_actions)).sum(axis=-1)
        

        ind_critic_loss = ((jax.lax.stop_gradient(ind_critic_td_target) - q)**2).mean()

        return ind_critic_loss, {
            'ind_critic_loss': ind_critic_loss,
            'ind_critic_q': q.mean(),
        }
    

    def ind_ir2_critic_loss_fn(ind_ir2_critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        
        q = (ind_ir2_critic.apply({'params': ind_ir2_critic_params}, batch.obs, swapped_types_1hot, 
                             batch.actions_1hot) * batch.actions_1hot.reshape(-1, num_agents, num_actions)).sum(axis=-1)

        ind_ir2_critic_loss = ((jax.lax.stop_gradient(ind_ir2_critic_td_target) - q)**2).mean()

        return ind_ir2_critic_loss, {
            'ind_ir2_critic_loss': ind_ir2_critic_loss,
            'ind_ir2_critic_q': q.mean(),
        }
        

    new_ind_critic, new_ind_critic_info = ind_critic.apply_gradient(ind_critic_loss_fn)

    new_ind_ir2_critic, new_ind_ir2_critic_info = ind_ir2_critic.apply_gradient(ind_ir2_critic_loss_fn)    
    
    new_mechanism_critic, new_mechanism_critic_info = mechanism_critic.apply_gradient(mechanism_critic_loss_fn)

    new_mech_maobj_ir1_critic, new_mech_maobj_ir1_critic_info = mech_maobj_ir1_critic.apply_gradient(mech_maobj_ir1_critic_loss_fn)

    return new_mechanism_critic, new_ind_critic, \
          new_ind_ir2_critic, new_mech_maobj_ir1_critic, {**new_mechanism_critic_info, **new_ind_critic_info,
                                **new_ind_ir2_critic_info, **new_mech_maobj_ir1_critic_info}, rng


@partial(jax.jit, static_argnums=(9, 10, 11))
def compute_loss(obs, types, taken_policy, 
                 nopart_actions, ic_actions,
                 action_mask,
                       ind_critic: Model, 
                       ind_ir2_critic: Model, 
                       saobj_ir1_critic: Model,
                       num_agents, num_actions, num_types):

    if len(obs.shape) == 2:
        obs = obs.reshape(-1, obs.shape[0], obs.shape[1])
        bs = 1
    else:
        bs, _ = types.shape

    if len(types.shape) == 1:
        types = types.reshape(-1, types.shape[0])

    if len(action_mask.shape) == 1:
        action_mask = action_mask.reshape(-1, action_mask.shape[0])

    if len(taken_policy.shape) == 1:
        taken_policy = taken_policy.reshape(-1, taken_policy.shape[0])

    taken_policy_nonflat_1hot = get_actions_nonflat_1hot_batch(taken_policy, num_actions)

    types_nonflat_1hot = get_types_nonflat_1hot_batch(types, num_types)

    swapped_types_1hot = jnp.swapaxes(types_nonflat_1hot, 0, 1)
    
    expand_types = jnp.tile(types_nonflat_1hot, (num_agents, 1, 1, 1))

    unmasked_expand_types = expand_types.copy()

    for i in range(num_agents):
        expand_types = expand_types.at[i, ..., i, :].set(0)

    single_types = jnp.zeros((num_agents, bs, num_types))

    for i in range(num_agents):
        single_types = single_types.at[i, ..., :].set(types_nonflat_1hot[:, i, :])


    single_action_mask = jnp.zeros((num_agents, bs, num_actions))

    for i in range(num_agents):
        single_action_mask = single_action_mask.at[i, ..., :].set(action_mask[:, i * num_actions : (i+1) * num_actions])


    expand_action_mask = jnp.tile(action_mask, (num_agents, 1, 1))


    nopart_actions = jnp.swapaxes(nopart_actions, 0, 1)
    nopart_policy_nonflat_1hot = jax.vmap(get_actions_nonflat_1hot_batch, (0, None), 0)(nopart_actions, num_actions)

    compound_obs = jnp.concatenate((obs, types_nonflat_1hot), -1)

    ind_critic_q = (ind_critic(obs, swapped_types_1hot, taken_policy_nonflat_1hot) * taken_policy_nonflat_1hot).sum(axis=-1, keepdims=True)

    nopart_saobj_critic_q = saobj_ir1_critic(obs, unmasked_expand_types, nopart_policy_nonflat_1hot)

    nopart_saobj_critic_q = jnp.swapaxes(nopart_saobj_critic_q, 0, 1)

    ir1_loss = jax.nn.relu(nopart_saobj_critic_q - ind_critic_q).max(axis=-2).mean()

    ind_ir2_critic_q = ind_ir2_critic(obs, swapped_types_1hot,
                                               taken_policy_nonflat_1hot)
    
    ir2_loss = (jax.nn.relu(ind_ir2_critic_q - ind_critic_q) * \
                (action_mask.reshape(bs, num_agents, num_actions))).max(axis=-1).max(axis=-1).mean()

    def compute_ind_q_mt(i, t, ic_action):            
        m_type = deepcopy(types_nonflat_1hot)
        t_1hot = jnp.tile(make_onehot(t, num_types), (m_type.shape[0], 1, 1))
        m_type = jax.lax.dynamic_update_slice_in_dim(m_type, t_1hot, i, axis=-2)
        _compound_obs = jnp.concatenate((obs, m_type), -1)
        
        ic_actions_nonflat_1hot = get_actions_nonflat_1hot_batch(ic_action, num_actions)

        
        _ind_q_mt = (ind_critic(obs, swapped_types_1hot,
                                        ic_actions_nonflat_1hot) * ic_actions_nonflat_1hot).sum(axis=-1)[:, i]
        return _ind_q_mt
        
    def compute_ind_ir2_q_mt(i, t, ic_action):
        m_type = deepcopy(types_nonflat_1hot)
        t_1hot = jnp.tile(make_onehot(t, num_types), (m_type.shape[0], 1, 1))
        m_type = jax.lax.dynamic_update_slice_in_dim(m_type, t_1hot, i, axis=-2)
        _compound_obs = jnp.concatenate((obs, m_type), -1)

        ic_actions_nonflat_1hot = get_actions_nonflat_1hot_batch(ic_action, num_actions)

        _ind_ir2_q_mt = ind_ir2_critic(obs, swapped_types_1hot, 
                                            ic_actions_nonflat_1hot)[..., i, :]
        return _ind_ir2_q_mt
    
    ic_actions = jnp.swapaxes(ic_actions, 0, 1)
    i_t = jnp.array(list(itertools.product(range(num_agents), range(num_types))))

    ic1_q = jax.vmap(compute_ind_q_mt)(i_t.T[0], i_t.T[1], ic_actions)
    ic2_q = jax.vmap(compute_ind_ir2_q_mt)(i_t.T[0], i_t.T[1], ic_actions)

    ic1_q = ic1_q.reshape(num_agents, num_types, *ic1_q.shape[1:])
    ic2_q = ic2_q.reshape(num_agents, num_types, *ic2_q.shape[1:])

    ic1_q = jnp.swapaxes(ic1_q, -1, -2)
    ic1_q = jnp.swapaxes(ic1_q, 1, 0)

    ic2_q = jnp.swapaxes(ic2_q, -2, -3)
    ic2_q = jnp.swapaxes(ic2_q, 1, 0)

    ic1_loss = jax.nn.relu(ic1_q - ind_critic_q).max(axis=-1).max(axis=-1).mean()
    ic2_loss = (jax.nn.relu(ic2_q - jnp.expand_dims(ind_critic_q, axis=-1)) * \
                    jnp.expand_dims(action_mask.reshape(bs, num_agents, num_actions), axis=-2)).max(axis=-1).max(axis=-1).max(axis=-1).mean()
    
    return ir1_loss, ir2_loss, ic1_loss, ic2_loss


# @partial(jax.jit, static_argnums=(2))
def target_update(net: Model, target_net: Model, tau: float) -> Model:
    new_target_params = jax.tree.map(
        lambda p, tp: p * tau + tp * (1 - tau), net.params,
        target_net.params)

    return target_net.replace(params=new_target_params)