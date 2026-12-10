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
def compute_ic_actions(i, t, obs, types_nonflat_1hot, action_mask, num_agents, num_actions, num_types, main_actor_apply_fn, main_actor_params):
    m_type = deepcopy(types_nonflat_1hot)
    t_1hot = jnp.tile(make_onehot(t, num_types), (m_type.shape[0], 1, 1))
    m_type = jax.lax.dynamic_update_slice_in_dim(m_type, t_1hot, i, axis=-2)
    ic_actions = common.greedy_actions(num_agents, num_actions, 
                                    main_actor_apply_fn, main_actor_params, 
                                    obs, m_type, action_mask=action_mask)
    return ic_actions



# @partial(jax.jit, static_argnums=(0, 1))
def get_masked_random_actions(num_actions, num_agents, action_mask):
    rand_actions = []    

    for i in range(num_agents):
        action_opts = jnp.array(list(range(num_actions))).at[action_mask[i]].get()
        if len(action_opts) > 0:
            a = np.random.choice(action_opts, 1)
            rand_actions += [a.item()]
        else:
            a = 0
            rand_actions += [a]
        

    return np.array(rand_actions)


@partial(jax.jit, static_argnums=(25, 26, 28, 29, 30, 36, 37, 38, 39, 40, 41, 42, 43))
def _update_jit(main_actor, main_actor_target,
                nopart_single_actor, nopart_single_actor_target,
                nopart_multi_actor, nopart_multi_actor_target,
                main_critic, main_critic_target, 
                main_critic2, main_critic2_target, 
                ind_critic, ind_critic_target, 
                ind_critic2, ind_critic2_target, 
                saobj_ir1_critic, saobj_ir1_critic_target,
                saobj_ir1_critic2, saobj_ir1_critic2_target,
                maobj_ir1_critic, maobj_ir1_critic_target,
                maobj_ir1_critic2, maobj_ir1_critic2_target,
                ind_ir2_critic, ind_ir2_critic_target,
                batch, gamma, tau, rng, num_agents, num_actions, num_types,
                main_coef, ir1_coef, ir2_coef, ic1_coef, ic2_coef, target_policy_noise, target_policy_smoothing,
                actor_gumbel_temp, actor_straight_through, 
                constraint_gumbel_temp, constraint_straight_through, double, shared_reward):
    
    new_saobj_ir1_critic, new_saobj_ir1_critic2,\
        new_maobj_ir1_critic, new_maobj_ir1_critic2, \
              ir1_critic_update_info, rng = update_critic_ir1(saobj_ir1_critic, saobj_ir1_critic_target,
                                                                                                saobj_ir1_critic2, saobj_ir1_critic2_target,
                                                                                                maobj_ir1_critic, maobj_ir1_critic_target,
                                                                                                maobj_ir1_critic2, maobj_ir1_critic2_target,
                                                                                                nopart_single_actor_target, nopart_multi_actor_target,
                                                                                                batch, gamma, rng, num_agents, num_actions, num_types, 
                                                                                                target_policy_noise, target_policy_smoothing, double,
                                                                                                shared_reward)


    new_nopart_single_actor, new_nopart_multi_actor, ir1_actor_update_info, rng = update_actor_ir1(nopart_single_actor, 
                                                                                            nopart_multi_actor,
                                                                                            new_saobj_ir1_critic,
                                                                                            new_maobj_ir1_critic, 
                                                    batch, rng, num_agents, num_actions, num_types, actor_gumbel_temp, actor_straight_through,
                                                    shared_reward)
    
    new_main_critic, new_main_critic2, new_ind_critic, new_ind_critic2, \
        new_ind_ir2_critic, critic_update_info, rng = update_critics(main_critic, main_critic_target, 
                                                                     main_critic2, main_critic2_target, 
                                                             ind_critic, ind_critic_target,
                                                             ind_critic2, ind_critic2_target,
                                                             ind_ir2_critic, ind_ir2_critic_target,
                                    main_actor_target, batch, gamma, rng, num_agents, num_actions, target_policy_noise, target_policy_smoothing, double,
                                    shared_reward)


    new_main_actor, new_nopart_multi_actor, actor_update_info, rng = update_main_actor(main_actor, new_main_critic, new_ind_critic, 
                                                                new_saobj_ir1_critic, new_nopart_multi_actor,
                                                                new_nopart_single_actor, new_ind_ir2_critic,
                                                    batch, rng, num_agents, num_actions, num_types, 
                                                    main_coef, ir1_coef, ir2_coef, ic1_coef, ic2_coef, actor_gumbel_temp, actor_straight_through,
                                                    constraint_gumbel_temp, constraint_straight_through,
                                                    shared_reward)

    new_main_actor_target = target_update(new_main_actor, main_actor_target, tau)
    new_nopart_single_actor_target = target_update(new_nopart_single_actor, nopart_single_actor_target, tau)
    new_nopart_multi_actor_target = target_update(new_nopart_multi_actor, nopart_multi_actor_target, tau)
    new_main_critic_target = target_update(new_main_critic, main_critic_target, tau)
    new_ind_critic_target = target_update(new_ind_critic, ind_critic_target, tau)
    new_saobj_ir1_critic_target = target_update(new_saobj_ir1_critic, saobj_ir1_critic_target, tau)
    new_maobj_ir1_critic_target = target_update(new_maobj_ir1_critic, maobj_ir1_critic_target, tau)
    new_ind_ir2_critic_target = target_update(new_ind_ir2_critic, ind_ir2_critic_target, tau)

    if double:
        new_main_critic2_target = target_update(new_main_critic2, main_critic2_target, tau)
        new_ind_critic2_target = target_update(new_ind_critic2, ind_critic2_target, tau)
        new_saobj_ir1_critic2_target = target_update(new_saobj_ir1_critic2, saobj_ir1_critic2_target, tau)
        new_maobj_ir1_critic2_target = target_update(new_maobj_ir1_critic2, maobj_ir1_critic2_target, tau)
    else:
        new_main_critic2_target = None
        new_ind_critic2_target = None
        new_saobj_ir1_critic2_target = None
        new_maobj_ir1_critic2_target = None


    return new_main_actor, new_main_actor_target, \
        new_nopart_single_actor, new_nopart_single_actor_target, \
        new_nopart_multi_actor, new_nopart_multi_actor_target, \
        new_main_critic, new_main_critic_target, \
        new_main_critic2, new_main_critic2_target, \
        new_ind_critic, new_ind_critic_target, \
        new_ind_critic2, new_ind_critic2_target, \
        new_saobj_ir1_critic, new_saobj_ir1_critic_target, \
        new_saobj_ir1_critic2, new_saobj_ir1_critic2_target, \
        new_maobj_ir1_critic, new_maobj_ir1_critic_target, \
        new_maobj_ir1_critic2, new_maobj_ir1_critic2_target, \
        new_ind_ir2_critic, new_ind_ir2_critic_target, \
            {**actor_update_info, **critic_update_info, **ir1_critic_update_info, **ir1_actor_update_info}, rng


@partial(jax.jit, static_argnums=(25, 26, 28, 29, 30, 31, 32, 33, 34))
def _update_jit_critic(main_actor, main_actor_target,
                nopart_single_actor, nopart_single_actor_target,
                nopart_multi_actor, nopart_multi_actor_target,
                main_critic, main_critic_target, 
                main_critic2, main_critic2_target, 
                ind_critic, ind_critic_target, 
                ind_critic2, ind_critic2_target, 
                saobj_ir1_critic, saobj_ir1_critic_target,
                saobj_ir1_critic2, saobj_ir1_critic2_target,
                maobj_ir1_critic, maobj_ir1_critic_target,
                maobj_ir1_critic2, maobj_ir1_critic2_target,
                ind_ir2_critic, ind_ir2_critic_target,
                batch, gamma, tau, rng, num_agents, num_actions, num_types, 
                target_policy_noise, target_policy_smoothing, double, shared_reward):
    
    new_saobj_ir1_critic, new_saobj_ir1_critic2, \
          new_maobj_ir1_critic, new_maobj_ir1_critic2, \
              ir1_critic_update_info, rng = update_critic_ir1(saobj_ir1_critic, saobj_ir1_critic_target,
                                                              saobj_ir1_critic2, saobj_ir1_critic2_target,
                                                            maobj_ir1_critic, maobj_ir1_critic_target,
                                                            maobj_ir1_critic2, maobj_ir1_critic2_target,
                                                            nopart_single_actor_target, nopart_multi_actor_target,
                                                            batch, gamma, rng, num_agents, num_actions, num_types, 
                                                            target_policy_noise, target_policy_smoothing, double,
                                                            shared_reward)

    
    new_main_critic, new_main_critic2, new_ind_critic, new_ind_critic2, \
        new_ind_ir2_critic, critic_update_info, rng = update_critics(main_critic, main_critic_target, 
                                                                     main_critic2, main_critic2_target, 
                                                             ind_critic, ind_critic_target,
                                                             ind_critic2, ind_critic2_target,
                                                             ind_ir2_critic, ind_ir2_critic_target,
                                    main_actor_target, batch, gamma, rng, num_agents, num_actions, target_policy_noise, target_policy_smoothing, double,
                                    shared_reward)


    new_main_critic_target = target_update(new_main_critic, main_critic_target, tau)
    new_ind_critic_target = target_update(new_ind_critic, ind_critic_target, tau)
    new_saobj_ir1_critic_target = target_update(new_saobj_ir1_critic, saobj_ir1_critic_target, tau)
    new_maobj_ir1_critic_target = target_update(new_maobj_ir1_critic, maobj_ir1_critic_target, tau)
    new_ind_ir2_critic_target = target_update(new_ind_ir2_critic, ind_ir2_critic_target, tau)

    if double:
        new_main_critic2_target = target_update(new_main_critic2, main_critic2_target, tau)
        new_ind_critic2_target = target_update(new_ind_critic2, ind_critic2_target, tau)
        new_saobj_ir1_critic2_target = target_update(new_saobj_ir1_critic2, saobj_ir1_critic2_target, tau)
        new_maobj_ir1_critic2_target = target_update(new_maobj_ir1_critic2, maobj_ir1_critic2_target, tau)
    else:
        new_main_critic2_target = None
        new_ind_critic2_target = None
        new_saobj_ir1_critic2_target = None
        new_maobj_ir1_critic2_target = None


    return main_actor, main_actor_target, \
        nopart_single_actor, nopart_single_actor_target, \
        nopart_multi_actor, nopart_multi_actor_target, \
        new_main_critic, new_main_critic_target, \
        new_main_critic2, new_main_critic2_target, \
        new_ind_critic, new_ind_critic_target, \
        new_ind_critic2, new_ind_critic2_target, \
        new_saobj_ir1_critic, new_saobj_ir1_critic_target, \
        new_saobj_ir1_critic2, new_saobj_ir1_critic2_target, \
        new_maobj_ir1_critic, new_maobj_ir1_critic_target, \
        new_maobj_ir1_critic2, new_maobj_ir1_critic2_target, \
        new_ind_ir2_critic, new_ind_ir2_critic_target, \
            {**critic_update_info, **ir1_critic_update_info}, rng




class CongestionMechanism(object):

    def __init__(self,  obs_space, alg_config, net_config, num_actions, num_agents, num_types, rng, max_steps, num_eval):
        self.alg_name = 'mechanism'
        self.num_actions = num_actions
        self.num_agents = num_agents
        self.num_types = num_types
        self.alg_config = alg_config
        self.net_config = net_config
        self.obs_space = obs_space
        self.num_eval = num_eval
        self.double = net_config.double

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
        self.target_policy_noise = self.alg_config.target_policy_noise
        self.target_policy_smoothing = self.alg_config.target_policy_smoothing
        self.actor_gumbel_temp = self.alg_config.actor_gumbel_temp
        self.actor_straight_through = self.alg_config.actor_straight_through
        self.constraint_gumbel_temp = self.alg_config.constraint_gumbel_temp
        self.constraint_straight_through = self.alg_config.constraint_straight_through
        self.actor_update_period = self.alg_config.actor_update_period
        self.shared_reward = True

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

        rng, main_actor_key, main_critic_key, \
            ind_critic_key, ind_ir2_critic_key, \
            main_critic2_key, \
            ind_critic2_key, \
             nopart_single_actor_key, nopart_multi_actor_key, \
                 saobj_ir1_critic_key, maobj_ir1_critic_key, \
                     saobj_ir1_critic2_key, maobj_ir1_critic2_key = jax.random.split(self.rng, 13)

        main_actor_def = cnn_net.ActorCNN(self.num_agents, self.num_actions, 
                                          self.net_config.n_filters,
                                          self.net_config.kernel,
                                          self.net_config.stride,
                                          self.net_config.n_h1, 
                                          self.net_config.n_h2,
                                          self.net_config.index)
        
        nopart_single_actor_def = cnn_net.ActorCNN1AgentNoPart(self.num_agents, self.num_actions,
                                                               self.net_config.n_filters,
                                                                self.net_config.kernel,
                                                                self.net_config.stride,
                                                        self.net_config.n_h1, self.net_config.n_h2,
                                                        self.net_config.index)
        
        nopart_multi_actor_def = cnn_net.ActorCNNNAgentNoPart(self.num_agents, self.num_actions, self.num_types,
                                                              self.net_config.n_filters,
                                                                self.net_config.kernel,
                                                                self.net_config.stride,
                                                        self.net_config.n_h1, self.net_config.n_h2,
                                                        self.net_config.index)
        
        main_critic_def = cnn_net.CritictCNN(self.num_agents,
                                             self.net_config.n_filters,
                                            self.net_config.kernel,
                                            self.net_config.stride,
                                            self.net_config.n_h1, self.net_config.n_h2,
                                            self.shared_reward)
        
        main_critic2_def = cnn_net.CritictCNN(self.num_agents,
                                            self.net_config.n_filters,
                                            self.net_config.kernel,
                                            self.net_config.stride,
                                            self.net_config.n_h1, self.net_config.n_h2,
                                            self.shared_reward)
        


        ind_critic_def = cnn_net.CritictCNNNAgent(self.num_agents, self.num_actions,
                                                  self.net_config.n_filters,
                                                self.net_config.kernel,
                                                self.net_config.stride,
                                        self.net_config.n_h1, self.net_config.n_h2,
                                            self.net_config.index,
                                            self.net_config.bayes)
        

        ind_critic2_def = cnn_net.CritictCNNNAgent(self.num_agents, self.num_actions,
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
        

        saobj_ir1_critic2_def = cnn_net.CritictCNN1AgentNoPart(self.num_agents, self.num_actions,
                                                              self.net_config.n_filters,
                                                                self.net_config.kernel,
                                                                self.net_config.stride,
                                                        self.net_config.n_h1, self.net_config.n_h2,
                                            self.net_config.index,
                                            self.net_config.bayes)
        

        
        maobj_ir1_critic_def = cnn_net.CritictCNNNAgentNoPart(self.num_agents, self.num_actions,
                                                              self.net_config.n_filters,
                                                            self.net_config.kernel,
                                                            self.net_config.stride,
                                 self.net_config.n_h1, self.net_config.n_h2,
                                            self.net_config.index,
                                            self.shared_reward)
        

        maobj_ir1_critic2_def = cnn_net.CritictCNNNAgentNoPart(self.num_agents, self.num_actions,
                                                              self.net_config.n_filters,
                                                            self.net_config.kernel,
                                                            self.net_config.stride,
                                 self.net_config.n_h1, self.net_config.n_h2,
                                            self.net_config.index,
                                            self.shared_reward)
        


        
        ind_ir2_critic_def = cnn_net.CritictCNNNAgent(self.num_agents, self.num_actions,
                                                      self.net_config.n_filters,
                                                    self.net_config.kernel,
                                                    self.net_config.stride,
                                            self.net_config.n_h1, self.net_config.n_h2,
                                            self.net_config.index,
                                            self.net_config.bayes)

        if self.lr_decay:
            lr_sched_actor = optax.warmup_cosine_decay_schedule(init_value=self.lr_actor, peak_value=self.lr_actor_peak,
                                                                    warmup_steps=self.lr_warmup_steps,
                                                                    decay_steps=self.lr_decay_steps, end_value=self.lr_end_value)
            
            lr_sched_critic = optax.warmup_cosine_decay_schedule(init_value=self.lr_critic, peak_value=self.lr_critic_peak,
                                                                    warmup_steps=self.lr_warmup_steps,
                                                                    decay_steps=self.lr_decay_steps, end_value=self.lr_end_value)

        else:
            lr_sched_actor = self.lr_actor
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

        main_actor = Model.create(main_actor_def,
                                inputs=[main_actor_key, obs, types_1hot],
                                tx=optax.adam(learning_rate=lr_sched_actor))

        nopart_single_actor = Model.create(nopart_single_actor_def,
                                inputs=[nopart_single_actor_key, obs, swapped_types_1hot],
                                tx=optax.adam(learning_rate=lr_sched_actor))
        
        nopart_multi_actor = Model.create(nopart_multi_actor_def,
                                inputs=[nopart_multi_actor_key, obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1))],
                                tx=optax.adam(learning_rate=lr_sched_actor))


        main_critic = Model.create(main_critic_def,
                                        inputs=[main_critic_key, obs, types_1hot, actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        if self.double:
        
            main_critic2 = Model.create(main_critic2_def,
                                            inputs=[main_critic2_key, obs, types_1hot, actions_1hot],
                                            tx=optax.adam(learning_rate=lr_sched_critic))
        else:
            main_critic2 = None


        
        ind_critic = Model.create(ind_critic_def,
                                        inputs=[ind_critic_key, obs, swapped_types_1hot, actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        if self.double:
            ind_critic2 = Model.create(ind_critic2_def,
                                            inputs=[ind_critic2_key,  obs, swapped_types_1hot, actions_1hot],
                                            tx=optax.adam(learning_rate=lr_sched_critic))
        else:
            ind_critic2 = None
        


        ir1_actions_1hot = jnp.array([actions_1hot for _ in range(self.num_agents)])
        
        saobj_ir1_critic = Model.create(saobj_ir1_critic_def,
                                        inputs=[saobj_ir1_critic_key,  obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1)), ir1_actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        if self.double:
        
            saobj_ir1_critic2 = Model.create(saobj_ir1_critic2_def,
                                            inputs=[saobj_ir1_critic2_key,  obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1)), ir1_actions_1hot],
                                            tx=optax.adam(learning_rate=lr_sched_critic))
            
        else:
            saobj_ir1_critic2 = None
        

        maobj_ir1_critic = Model.create(maobj_ir1_critic_def,
                                        inputs=[maobj_ir1_critic_key, obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1)), ir1_actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        if self.double:
        
            maobj_ir1_critic2 = Model.create(maobj_ir1_critic2_def,
                                            inputs=[maobj_ir1_critic2_key, obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1)), ir1_actions_1hot],
                                            tx=optax.adam(learning_rate=lr_sched_critic))
        else:
            maobj_ir1_critic2 = None
        
        
        ind_ir2_critic = Model.create(ind_ir2_critic_def,
                                        inputs=[ind_ir2_critic_key, obs, swapped_types_1hot, actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        main_actor_target = Model.create(main_actor_def,
                                inputs=[main_actor_key, obs, types_1hot],
                                tx=optax.adam(learning_rate=lr_sched_actor))
        
        nopart_single_actor_target = Model.create(nopart_single_actor_def,
                                inputs=[nopart_single_actor_key, obs, swapped_types_1hot],
                                tx=optax.adam(learning_rate=lr_sched_actor))
        
        nopart_multi_actor_target = Model.create(nopart_multi_actor_def,
                                inputs=[nopart_multi_actor_key, obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1))],
                                tx=optax.adam(learning_rate=lr_sched_actor))
        
        main_critic_target = Model.create(main_critic_def,
                                        inputs=[main_critic_key, obs, types_1hot, actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        if self.double:
        
            main_critic2_target = Model.create(main_critic2_def,
                                            inputs=[main_critic2_key, obs, types_1hot, actions_1hot],
                                            tx=optax.adam(learning_rate=lr_sched_critic))
            
        else:

            main_critic2_target = None

        
        ind_critic_target = Model.create(ind_critic_def,
                                        inputs=[ind_critic_key, obs, swapped_types_1hot, actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        

        if self.double:
            ind_critic2_target = Model.create(ind_critic2_def,
                                            inputs=[ind_critic2_key,  obs, swapped_types_1hot, actions_1hot],
                                            tx=optax.adam(learning_rate=lr_sched_critic))
        else:
            ind_critic2_target = None


        saobj_ir1_critic_target = Model.create(saobj_ir1_critic_def,
                                        inputs=[saobj_ir1_critic_key,  obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1)), ir1_actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        if self.double:
        
            saobj_ir1_critic2_target = Model.create(saobj_ir1_critic2_def,
                                            inputs=[saobj_ir1_critic2_key,  obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1)), ir1_actions_1hot],
                                            tx=optax.adam(learning_rate=lr_sched_critic))
        
        else:

            saobj_ir1_critic2_target = None

        
        maobj_ir1_critic_target = Model.create(maobj_ir1_critic_def,
                                        inputs=[maobj_ir1_critic_key, obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1)), ir1_actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))
        
        if self.double:
        
            maobj_ir1_critic2_target = Model.create(maobj_ir1_critic2_def,
                                            inputs=[maobj_ir1_critic2_key, obs, jnp.tile(types_1hot, (self.num_agents, 1, 1, 1)), ir1_actions_1hot],
                                            tx=optax.adam(learning_rate=lr_sched_critic))
            
        else:

            maobj_ir1_critic2_target = None

        
        ind_ir2_critic_target = Model.create(ind_ir2_critic_def,
                                        inputs=[ind_ir2_critic_key, obs, swapped_types_1hot, actions_1hot],
                                        tx=optax.adam(learning_rate=lr_sched_critic))


        self.main_actor = main_actor
        self.nopart_single_actor = nopart_single_actor
        self.nopart_multi_actor = nopart_multi_actor
        self.main_critic = main_critic
        self.main_critic2 = main_critic2
        self.ind_critic = ind_critic
        self.ind_critic2 = ind_critic2
        self.saobj_ir1_critic = saobj_ir1_critic
        self.saobj_ir1_critic2 = saobj_ir1_critic2
        self.maobj_ir1_critic = maobj_ir1_critic
        self.maobj_ir1_critic2 = maobj_ir1_critic2
        self.ind_ir2_critic = ind_ir2_critic

        self.main_actor_target = main_actor_target
        self.nopart_single_actor_target = nopart_single_actor_target
        self.nopart_multi_actor_target = nopart_multi_actor_target
        self.main_critic_target = main_critic_target
        self.main_critic2_target = main_critic2_target
        self.ind_critic_target = ind_critic_target
        self.ind_critic2_target = ind_critic2_target
        self.saobj_ir1_critic_target = saobj_ir1_critic_target
        self.saobj_ir1_critic2_target = saobj_ir1_critic2_target
        self.maobj_ir1_critic_target = maobj_ir1_critic_target
        self.maobj_ir1_critic2_target = maobj_ir1_critic2_target
        self.ind_ir2_critic_target = ind_ir2_critic_target
        

        self.rng = rng

    def insert_transition(self, obs, actions, rewards, obs_next, done, types, action_mask, action_mask_next):
        self.replay_buffer.insert(obs, actions, rewards, obs_next, done, types, action_mask, action_mask_next)

    
    def insert_eval_transition(self, idx, num_eval, time_step, obs, actions, rewards, obs_next, done, 
                               types, nopart_actions, ic_actions, action_mask, action_mask_next, success):
        self.eval_buffer.insert(idx, num_eval, time_step, obs, actions, rewards, obs_next, done, types, 
                                nopart_actions, ic_actions, action_mask, action_mask_next, success)
    

    def greedy_policy(self, obs, types, action_mask):
        compound_obs = jnp.array(np.concatenate((obs, get_types_1hot(types, self.num_types)), axis=-1))
        types_1hot = get_types_1hot(types, self.num_types)
        actions = common.greedy_actions(self.num_agents, self.num_actions, 
                                  self.main_actor.apply_fn, self.main_actor.params, 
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

        nopart_multi_policy = common.greedy_nopart_multi_actions(self.num_agents, self.num_actions, 
                                                        self.nopart_multi_actor.apply_fn, 
                                                        self.nopart_multi_actor.params, obs, expand_types,
                                                        action_mask=expand_action_mask)
            
        nopart_single_policy = common.greedy_nopart_single_actions(self.num_agents, self.num_actions, 
                                                    self.nopart_single_actor.apply_fn, 
                                                    self.nopart_single_actor.params, obs, single_types,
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
                                                            self.num_actions, self.num_types, self.main_actor.apply_fn,
                                                            self.main_actor.params)
        return ic_actions.squeeze()

    def env_policy(self, obs, types, epsilon, action_mask):
        actions = self.greedy_policy(obs, types, action_mask)

        bool_action_mask = jnp.array(action_mask.astype(bool)).reshape(self.num_agents, -1)
        rand_actions = get_masked_random_actions(self.num_actions, self.num_agents, bool_action_mask)
        r = np.random.rand(self.num_agents)

        actions[r < epsilon] = rand_actions[r < epsilon]

        return actions
    
    def compute_loss(self, obs, types, taken_policy, nopart_actions, ic_actions, action_mask):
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

        if self.update_count % self.actor_update_period == 0:
            actor_update = True
        else:
            actor_update = False

        if actor_update:

            new_main_actor, new_main_actor_target, \
            new_nopart_single_actor, new_nopart_single_actor_target, \
            new_nopart_multi_actor, new_nopart_multi_actor_target, \
            new_main_critic, new_main_critic_target, \
            new_main_critic2, new_main_critic2_target, \
            new_ind_critic, new_ind_critic_target, \
            new_ind_critic2, new_ind_critic2_target, \
            new_saobj_ir1_critic, new_saobj_ir1_critic_target, \
            new_saobj_ir1_critic2, new_saobj_ir1_critic2_target, \
            new_maobj_ir1_critic, new_maobj_ir1_critic_target, \
            new_maobj_ir1_critic2, new_maobj_ir1_critic2_target, \
            new_ind_ir2_critic, new_ind_ir2_critic_target, \
                info, rng = _update_jit(self.main_actor, self.main_actor_target,
                                        self.nopart_single_actor, self.nopart_single_actor_target,
                                        self.nopart_multi_actor, self.nopart_multi_actor_target,
                                        self.main_critic, self.main_critic_target,
                                        self.main_critic2, self.main_critic2_target,
                                        self.ind_critic, self.ind_critic_target,
                                        self.ind_critic2, self.ind_critic2_target,
                                        self.saobj_ir1_critic, self.saobj_ir1_critic_target,
                                        self.saobj_ir1_critic2, self.saobj_ir1_critic2_target,
                                        self.maobj_ir1_critic, self.maobj_ir1_critic_target,
                                        self.maobj_ir1_critic2, self.maobj_ir1_critic2_target,
                                        self.ind_ir2_critic, self.ind_ir2_critic_target,
                                        batch, self.gamma, self.tau, self.rng,
                                        self.num_agents, self.num_actions, self.num_types,
                                        self.main_coef, self.ir1_coef, self.ir2_coef, self.ic1_coef, self.ic2_coef,
                                        self.target_policy_noise, self.target_policy_smoothing,
                                        self.actor_gumbel_temp, self.actor_straight_through, 
                                        self.constraint_gumbel_temp, self.constraint_straight_through, self.double,
                                        self.shared_reward)
            
        else:
            new_main_actor, new_main_actor_target, \
            new_nopart_single_actor, new_nopart_single_actor_target, \
            new_nopart_multi_actor, new_nopart_multi_actor_target, \
            new_main_critic, new_main_critic_target, \
            new_main_critic2, new_main_critic2_target, \
            new_ind_critic, new_ind_critic_target, \
            new_ind_critic2, new_ind_critic2_target, \
            new_saobj_ir1_critic, new_saobj_ir1_critic_target, \
            new_saobj_ir1_critic2, new_saobj_ir1_critic2_target, \
            new_maobj_ir1_critic, new_maobj_ir1_critic_target, \
            new_maobj_ir1_critic2, new_maobj_ir1_critic2_target, \
            new_ind_ir2_critic, new_ind_ir2_critic_target, \
                info, rng = _update_jit_critic(self.main_actor, self.main_actor_target,
                                        self.nopart_single_actor, self.nopart_single_actor_target,
                                        self.nopart_multi_actor, self.nopart_multi_actor_target,
                                        self.main_critic, self.main_critic_target,
                                        self.main_critic2, self.main_critic2_target,
                                        self.ind_critic, self.ind_critic_target,
                                        self.ind_critic2, self.ind_critic2_target,
                                        self.saobj_ir1_critic, self.saobj_ir1_critic_target,
                                        self.saobj_ir1_critic2, self.saobj_ir1_critic2_target,
                                        self.maobj_ir1_critic, self.maobj_ir1_critic_target,
                                        self.maobj_ir1_critic2, self.maobj_ir1_critic2_target,
                                        self.ind_ir2_critic, self.ind_ir2_critic_target,
                                        batch, self.gamma, self.tau, self.rng,
                                        self.num_agents, self.num_actions, self.num_types,
                                        self.target_policy_noise, self.target_policy_smoothing, self.double,
                                        self.shared_reward)

        self.main_actor = new_main_actor
        self.nopart_single_actor = new_nopart_single_actor
        self.nopart_multi_actor = new_nopart_multi_actor
        self.main_critic = new_main_critic
        self.main_critic2 = new_main_critic2
        self.ind_critic = new_ind_critic
        self.ind_critic2 = new_ind_critic2
        self.saobj_ir1_critic = new_saobj_ir1_critic
        self.saobj_ir1_critic2 = new_saobj_ir1_critic2
        self.maobj_ir1_critic = new_maobj_ir1_critic
        self.maobj_ir1_critic2 = new_maobj_ir1_critic2
        self.ind_ir2_critic = new_ind_ir2_critic
        self.main_actor_target = new_main_actor_target
        self.nopart_single_actor_target = new_nopart_single_actor_target
        self.nopart_multi_actor_target = new_nopart_multi_actor_target
        self.main_critic_target = new_main_critic_target
        self.main_critic2_target = new_main_critic2_target
        self.ind_critic_target = new_ind_critic_target
        self.ind_critic2_target = new_ind_critic2_target
        self.saobj_ir1_critic_target = new_saobj_ir1_critic_target
        self.saobj_ir1_critic2_target = new_saobj_ir1_critic2_target
        self.maobj_ir1_critic_target = new_maobj_ir1_critic_target
        self.maobj_ir1_critic2_target = new_maobj_ir1_critic2_target
        self.ind_ir2_critic_target = new_ind_ir2_critic_target
        self.rng = rng

        info['main_critic_loss'].block_until_ready()

        self.update_count += 1

        return info


def update_critic_ir1(saobj_ir1_critic: Model, saobj_ir1_critic_target: Model,
                      saobj_ir1_critic2: Model, saobj_ir1_critic2_target: Model,
                      maobj_ir1_critic: Model, maobj_ir1_critic_target: Model,
                      maobj_ir1_critic2: Model, maobj_ir1_critic2_target: Model,
                    nopart_single_actor_target: Model, nopart_multi_actor_target: Model, batch: collections.namedtuple, 
                    gamma: float, rng: PRNGKey, num_agents: int, num_actions: int, num_types: int, 
                    target_policy_noise: float, target_policy_smoothing: bool, double: bool, 
                    shared_reward: bool) -> Tuple[Model, InfoDict]:
    rng, key1, key2 = jax.random.split(rng, 3)

    bs, ags, _ = batch.types_1hot.shape

    expand_types = jnp.tile(batch.types_1hot, (num_agents, 1, 1, 1))

    unmasked_expand_types = expand_types.copy()
    
    for i in range(num_agents):
        expand_types = expand_types.at[i, ..., i, :].set(0)

    single_types = jnp.zeros((num_agents, bs, num_types))

    for i in range(num_agents):
        single_types = single_types.at[i, ..., :].set(batch.types_1hot[:, i, :])

    single_action_mask_next = jnp.zeros((num_agents, bs, num_actions))

    for i in range(num_agents):
        single_action_mask_next = single_action_mask_next.at[i, ..., :].set(batch.action_mask_next[:, i * num_actions : (i+1) * num_actions])


    if target_policy_smoothing:
        next_single_policy_target = common.sample_nopart_single_actions(key1, num_agents, num_actions, 
                                                    nopart_single_actor_target.apply_fn, 
                                                    nopart_single_actor_target.params, batch.obs_next, single_types, 
                                                    action_mask=single_action_mask_next)

        next_multi_policy_target = common.sample_nopart_multi_actions(key2, num_agents, num_actions, 
                                                    nopart_multi_actor_target.apply_fn, 
                                                    nopart_multi_actor_target.params, batch.obs_next, expand_types, 
                                                    action_mask=batch.action_mask_next)
        
    else:
        next_single_policy_target = common.greedy_nopart_single_actions(num_agents, num_actions, 
                                                    nopart_single_actor_target.apply_fn, 
                                                    nopart_single_actor_target.params, batch.obs_next, single_types, 
                                                    target_policy_noise, single_action_mask_next)

        next_multi_policy_target = common.greedy_nopart_multi_actions(num_agents, num_actions, 
                                                    nopart_multi_actor_target.apply_fn, 
                                                    nopart_multi_actor_target.params, batch.obs_next, expand_types, 
                                                    target_policy_noise, batch.action_mask_next)

    for i in range(num_agents):
        next_multi_policy_target = next_multi_policy_target.at[i, ..., i].set(next_single_policy_target[i, :])

    next_policy_target_1hot = jax.vmap(get_actions_1hot_batch, (0, None), 0)(next_multi_policy_target, num_actions)
    next_policy_target_1hot = next_policy_target_1hot.reshape(num_agents, bs, num_agents, -1)

    if double:
        saobj_critic_target1 = saobj_ir1_critic_target(batch.obs_next, unmasked_expand_types, next_policy_target_1hot)
        saobj_critic_target2 = saobj_ir1_critic2_target(batch.obs_next, unmasked_expand_types, next_policy_target_1hot)

        saobj_critic_target = jnp.minimum(saobj_critic_target1, saobj_critic_target2)
    else:
        saobj_critic_target = saobj_ir1_critic_target(batch.obs_next, unmasked_expand_types, next_policy_target_1hot)

    if double:
        maobj_critic_target1 = maobj_ir1_critic_target(batch.obs_next, unmasked_expand_types, next_policy_target_1hot)
        maobj_critic_target2 = maobj_ir1_critic2_target(batch.obs_next, unmasked_expand_types, next_policy_target_1hot)

        maobj_critic_target = jnp.minimum(maobj_critic_target1, maobj_critic_target2)
    else:
        maobj_critic_target = maobj_ir1_critic_target(batch.obs_next, unmasked_expand_types, next_policy_target_1hot)

    expand_rewards = jnp.tile(batch.rewards, (num_agents, 1, 1))
    expand_rewards_sum = expand_rewards.sum(axis=-1, keepdims=True)

    expand_done = jnp.tile(batch.done, (num_agents, 1, 1))

    for i in range(num_agents):
        expand_done = expand_done.at[i, ..., i].set(1)

    expand_done_all = jnp.all(expand_done == True, axis=-1, keepdims=True).astype(int)

    ith_rewards = jnp.zeros_like(expand_rewards_sum)
    ith_done = jnp.zeros_like(expand_done_all)

    for i in range(num_agents):
        ith_rewards = ith_rewards.at[i, ..., 0].set(batch.rewards[:, i])
        ith_done = ith_done.at[i, ..., 0].set(batch.done[:, i])

    ith_rewards = jnp.array(ith_rewards)

    minus_ith_rewards = expand_rewards_sum - ith_rewards

    saobj_critic_td_target = ith_rewards + gamma * (1 - ith_done) * saobj_critic_target

    if shared_reward:
        maobj_critic_td_target = minus_ith_rewards + gamma * (1 - expand_done_all) * maobj_critic_target
    else:
        maobj_critic_td_target = expand_rewards + gamma * (1 - expand_done) * maobj_critic_target

    def saobj_ir1_critic_loss_fn(saobj_ir1_critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        saobj_q = saobj_ir1_critic.apply({'params': saobj_ir1_critic_params}, batch.obs, unmasked_expand_types, jnp.tile(batch.actions_1hot, (num_agents, 1, 1, 1)))
        saobj_ir1_critic_loss = ((jax.lax.stop_gradient(saobj_critic_td_target) - saobj_q)**2).mean()

        return saobj_ir1_critic_loss, {
            'saobj_ir1_critic_loss': saobj_ir1_critic_loss,
            'saobj_ir1_critic_q': saobj_q.mean(),
        }
    
    def saobj_ir1_critic2_loss_fn(saobj_ir1_critic2_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        saobj_q = saobj_ir1_critic2.apply({'params': saobj_ir1_critic2_params}, batch.obs, unmasked_expand_types, jnp.tile(batch.actions_1hot, (num_agents, 1, 1, 1)))
        saobj_ir1_critic2_loss = ((jax.lax.stop_gradient(saobj_critic_td_target) - saobj_q)**2).mean()

        return saobj_ir1_critic2_loss, {
            'saobj_ir1_critic2_loss': saobj_ir1_critic2_loss,
            'saobj_ir1_critic2_q': saobj_q.mean(),
        }
    
    def maobj_ir1_critic_loss_fn(maobj_ir1_critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        maobj_q = maobj_ir1_critic.apply({'params': maobj_ir1_critic_params}, batch.obs, unmasked_expand_types, jnp.tile(batch.actions_1hot, (num_agents, 1, 1, 1)))
        maobj_ir1_critic_loss = ((jax.lax.stop_gradient(maobj_critic_td_target) - maobj_q)**2).mean()
        return maobj_ir1_critic_loss, {
            'maobj_ir1_critic_loss': maobj_ir1_critic_loss,
            'maobj_ir1_critic_q': maobj_q.mean(),
        }
    
    def maobj_ir1_critic2_loss_fn(maobj_ir1_critic2_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        maobj_q = maobj_ir1_critic2.apply({'params': maobj_ir1_critic2_params}, batch.obs, unmasked_expand_types, jnp.tile(batch.actions_1hot, (num_agents, 1, 1, 1)))
        maobj_ir1_critic2_loss = ((jax.lax.stop_gradient(maobj_critic_td_target) - maobj_q)**2).mean()
        return maobj_ir1_critic2_loss, {
            'maobj_ir1_critic2_loss': maobj_ir1_critic2_loss,
            'maobj_ir1_critic2_q': maobj_q.mean(),
        }
    
    new_saobj_ir1_critic, new_saobj_ir1_critic_info = saobj_ir1_critic.apply_gradient(saobj_ir1_critic_loss_fn)
    if double:
        new_saobj_ir1_critic2, new_saobj_ir1_critic2_info = saobj_ir1_critic2.apply_gradient(saobj_ir1_critic2_loss_fn)
    else:
        new_saobj_ir1_critic2, new_saobj_ir1_critic2_info = None, {}
    new_maobj_ir1_critic, new_maobj_ir1_critic_info = maobj_ir1_critic.apply_gradient(maobj_ir1_critic_loss_fn)
    if double:
        new_maobj_ir1_critic2, new_maobj_ir1_critic2_info = maobj_ir1_critic2.apply_gradient(maobj_ir1_critic2_loss_fn)
    else:
        new_maobj_ir1_critic2, new_maobj_ir1_critic2_info = None, {}
    return new_saobj_ir1_critic, new_saobj_ir1_critic2, \
        new_maobj_ir1_critic, new_maobj_ir1_critic2, \
            {**new_saobj_ir1_critic_info, **new_saobj_ir1_critic2_info, 
             **new_maobj_ir1_critic_info, **new_maobj_ir1_critic2_info}, rng


def update_critics(main_critic: Model, main_critic_target: Model,
                   main_critic2: Model, main_critic2_target: Model,
                  ind_critic: Model, ind_critic_target: Model,
                  ind_critic2: Model, ind_critic2_target: Model,
                  ind_ir2_critic: Model, ind_ir2_critic_target: Model,
                    main_actor_target: Model, batch: collections.namedtuple, 
                    gamma: float, rng: PRNGKey, num_agents: int, num_actions: int, 
                    target_policy_noise: float, target_policy_smoothing: bool, double: bool,
                    shared_reward: bool) -> Tuple[Model, InfoDict]: 
    
    bs = batch.obs.shape[0]

    swapped_types_1hot = jnp.swapaxes(batch.types_1hot, 0, 1)


    if target_policy_smoothing:
        rng, key = jax.random.split(rng, 2)
        next_policy_target = common.sample_actions(key, num_agents, num_actions, 
                                                    main_actor_target.apply_fn, 
                                                    main_actor_target.params, batch.obs_next, batch.types_1hot,
                                                    action_mask=batch.action_mask_next)
    else:
        next_policy_target = common.greedy_actions(num_agents, num_actions, 
                                                    main_actor_target.apply_fn, 
                                                    main_actor_target.params, batch.obs_next, 
                                                    batch.types_1hot,
                                                    target_policy_noise,
                                                    action_mask=batch.action_mask_next)

    next_policy_target_1hot = get_actions_nonflat_1hot_batch(next_policy_target, num_actions)

    if double:
        critic_target1 = main_critic_target(batch.obs_next, batch.types_1hot, next_policy_target_1hot)
        critic_target2 = main_critic2_target(batch.obs_next, batch.types_1hot, next_policy_target_1hot)

        critic_target = jnp.minimum(critic_target1, critic_target2)
    else:
        critic_target = main_critic_target(batch.obs_next, batch.types_1hot, next_policy_target_1hot)

    if shared_reward:
        main_critic_td_target = batch.rewards.sum(axis=-1, keepdims=True) + gamma * \
                            (1 - jnp.all(batch.done == True, axis=-1, keepdims=True).astype(int)) * critic_target
    else:
        main_critic_td_target = batch.rewards + gamma * \
                            (1 - batch.done) * critic_target
    
    if double:
        ind_critic1_target_out = (ind_critic_target(batch.obs_next, swapped_types_1hot, 
                                                next_policy_target_1hot) * next_policy_target_1hot.reshape(-1, num_agents, num_actions)).sum(axis=-1)
        
        ind_critic2_target_out = (ind_critic2_target(batch.obs_next, swapped_types_1hot, 
                                                next_policy_target_1hot) * next_policy_target_1hot.reshape(-1, num_agents, num_actions)).sum(axis=-1)
        
        ind_critic_target_out = jnp.minimum(ind_critic1_target_out, ind_critic2_target_out)

    else:
        ind_critic_target_out = (ind_critic_target(batch.obs_next, swapped_types_1hot, 
                                                next_policy_target_1hot) * next_policy_target_1hot.reshape(-1, num_agents, num_actions)).sum(axis=-1)
        

    ind_critic_td_target = batch.rewards + gamma * \
                        (1 - batch.done) * ind_critic_target_out
    
    
    if double:
        ind_ir2_critic_out = ind_ir2_critic(batch.obs_next, swapped_types_1hot, next_policy_target_1hot) * (batch.action_mask_next.reshape(bs, num_agents, num_actions)) + \
            (1 - batch.action_mask_next.reshape(bs, num_agents, num_actions)) * 1e-8
        ind_ir2_critic_actions = jnp.argmax(ind_ir2_critic_out, axis=-1, keepdims=True)
        ind_ir2_critic_target_out = ind_ir2_critic_target(batch.obs_next, swapped_types_1hot, next_policy_target_1hot)
        ind_ir2_critic_target_out = jnp.take_along_axis(ind_ir2_critic_target_out, ind_ir2_critic_actions, axis=-1).squeeze(axis=-1)
    else:
        ind_ir2_critic_out = ind_ir2_critic_target(batch.obs_next, swapped_types_1hot, next_policy_target_1hot) * (batch.action_mask_next.reshape(bs, num_agents, num_actions)) + \
            (1 - batch.action_mask_next.reshape(bs, num_agents, num_actions)) * 1e-8
        ind_ir2_critic_actions = jnp.argmax(ind_ir2_critic_out, axis=-1, keepdims=True)
        ind_ir2_critic_target_out = ind_ir2_critic_target(batch.obs_next, swapped_types_1hot, next_policy_target_1hot)
        ind_ir2_critic_target_out = jnp.take_along_axis(ind_ir2_critic_target_out, ind_ir2_critic_actions, axis=-1).squeeze(axis=-1)

    ind_ir2_critic_td_target = batch.rewards + gamma * \
                        (1 - batch.done) * ind_ir2_critic_target_out   
    
    def main_critic_loss_fn(main_critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        q = main_critic.apply({'params': main_critic_params}, batch.obs, batch.types_1hot, batch.actions_1hot)
        main_critic_loss = ((jax.lax.stop_gradient(main_critic_td_target) - q)**2).mean()

        return main_critic_loss, {
            'main_critic_loss': main_critic_loss,
            'main_critic_q': q.mean(),
        }
    
    def main_critic2_loss_fn(main_critic2_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        q = main_critic2.apply({'params': main_critic2_params}, batch.obs, batch.types_1hot, batch.actions_1hot)
        main_critic2_loss = ((jax.lax.stop_gradient(main_critic_td_target) - q)**2).mean()

        return main_critic2_loss, {
            'main_critic2_loss': main_critic2_loss,
            'main_critic2_q': q.mean(),
        }
    
    def ind_critic_loss_fn(ind_critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        
        q = (ind_critic.apply({'params': ind_critic_params}, batch.obs, swapped_types_1hot, 
                             batch.actions_1hot) * batch.actions_1hot.reshape(-1, num_agents, num_actions)).sum(axis=-1)

        ind_critic_loss = ((jax.lax.stop_gradient(ind_critic_td_target) - q)**2).mean()

        return ind_critic_loss, {
            'ind_critic_loss': ind_critic_loss,
            'ind_critic_q': q.mean(),
        }
    
    def ind_critic2_loss_fn(ind_critic2_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        
        q = (ind_critic2.apply({'params': ind_critic2_params}, batch.obs, swapped_types_1hot, 
                             batch.actions_1hot) * batch.actions_1hot.reshape(-1, num_agents, num_actions)).sum(axis=-1)

        ind_critic2_loss = ((jax.lax.stop_gradient(ind_critic_td_target) - q)**2).mean()

        return ind_critic2_loss, {
            'ind_critic2_loss': ind_critic2_loss,
            'ind_critic2_q': q.mean(),
        }
    

    def ind_ir2_critic_loss_fn(ind_ir2_critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        
        q = (ind_ir2_critic.apply({'params': ind_ir2_critic_params}, batch.obs, swapped_types_1hot, 
                             batch.actions_1hot) * batch.actions_1hot.reshape(-1, num_agents, num_actions)).sum(axis=-1)

        ind_ir2_critic_loss = ((jax.lax.stop_gradient(ind_ir2_critic_td_target) - q)**2).mean()

        return ind_ir2_critic_loss, {
            'ind_ir2_critic_loss': ind_ir2_critic_loss,
            'ind_ir2_critic_q': q.mean(),
        }
    
    new_main_critic, new_main_critic_info = main_critic.apply_gradient(main_critic_loss_fn)
    if double:
        new_main_critic2, new_main_critic2_info = main_critic2.apply_gradient(main_critic2_loss_fn)
    else:
        new_main_critic2, new_main_critic2_info = None, {}
    new_ind_critic, new_ind_critic_info = ind_critic.apply_gradient(ind_critic_loss_fn)    
    if double:
        new_ind_critic2, new_ind_critic2_info = ind_critic2.apply_gradient(ind_critic2_loss_fn)
    else:
        new_ind_critic2, new_ind_critic2_info = None, {}
    new_ind_ir2_critic, new_ind_ir2_critic_info = ind_ir2_critic.apply_gradient(ind_ir2_critic_loss_fn)    
    return new_main_critic, new_main_critic2, new_ind_critic, new_ind_critic2, \
          new_ind_ir2_critic, {**new_main_critic_info, **new_main_critic2_info,
                                **new_ind_critic_info, **new_ind_critic2_info,
                                  **new_ind_ir2_critic_info}, rng


def update_actor_ir1(nopart_single_actor: Model, nopart_multi_actor: Model, 
                     saobj_ir1_critic: Model, maobj_ir1_critic: Model, 
                 batch: collections.namedtuple, rng: PRNGKey,
                 num_agents: int, num_actions: int, num_types: int,
                 gumbel_temp: float, straight_through: bool,
                 shared_reward: bool) -> Tuple[Model, InfoDict]:
    
    rng, single_key1, single_key2, multi_key1, multi_key2 = jax.random.split(rng, 5)
    bs, ags, _ = batch.types_1hot.shape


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

    def nopart_single_actor_loss_fn(nopart_single_actor_params: Params) -> Tuple[jnp.ndarray, InfoDict]:

        single_gumbel_actions = common.sample_nopart_single_actions_gumbel(single_key1, num_agents, num_actions, 
                                                   nopart_single_actor.apply_fn, nopart_single_actor_params, batch.obs, single_types,
                                                   single_action_mask,
                                                   temperature=gumbel_temp, hard=straight_through)
        
        multi_gumbel_actions = common.sample_nopart_multi_actions_gumbel(multi_key1, num_agents, num_actions, 
                                                   nopart_multi_actor.apply_fn, nopart_multi_actor.params, batch.obs, expand_types, 
                                                   expand_action_mask,
                                                   temperature=gumbel_temp, hard=straight_through)
        
        gumbel_actions = multi_gumbel_actions


        for i in range(num_agents):
            gumbel_actions = gumbel_actions.at[i, ..., num_actions*i:num_actions*(i+1)].set(single_gumbel_actions[i])
        
        q = saobj_ir1_critic(batch.obs, unmasked_expand_types, gumbel_actions.reshape(num_agents, bs, num_agents, num_actions))

        nopart_single_actor_loss = -q.mean()

        return nopart_single_actor_loss, {
            'nopart_single_actor_loss': nopart_single_actor_loss
        }
    
    def nopart_multi_actor_loss_fn(nopart_multi_actor_params: Params) -> Tuple[jnp.ndarray, InfoDict]:

        single_gumbel_actions = common.sample_nopart_single_actions_gumbel(single_key2, num_agents, num_actions, 
                                                   nopart_single_actor.apply_fn, nopart_single_actor.params, batch.obs, single_types, 
                                                   single_action_mask,
                                                   temperature=gumbel_temp, hard=straight_through)
        
        multi_gumbel_actions = common.sample_nopart_multi_actions_gumbel(multi_key2, num_agents, num_actions, 
                                                   nopart_multi_actor.apply_fn, nopart_multi_actor_params, batch.obs, expand_types, 
                                                   expand_action_mask,
                                                   temperature=gumbel_temp, hard=straight_through)
        
        gumbel_actions = multi_gumbel_actions


        for i in range(num_agents):\
            gumbel_actions = gumbel_actions.at[i, ..., num_actions*i:num_actions*(i+1)].set(single_gumbel_actions[i])
        
        q = maobj_ir1_critic(batch.obs, unmasked_expand_types, gumbel_actions.reshape(num_agents, bs, num_agents, num_actions))

        if shared_reward:
            nopart_multi_actor_loss = -q.mean()
        else:
            mask = jnp.ones((num_agents, bs, num_agents))
            for i in range(num_agents):
                mask = mask.at[i, :, i].set(0)
            nopart_multi_actor_loss = -(q * mask).mean()

        return nopart_multi_actor_loss, {
            'nopart_multi_actor_loss': nopart_multi_actor_loss
        }
    
    new_nopart_single_actor, new_nopart_single_actor_info = nopart_single_actor.apply_gradient(nopart_single_actor_loss_fn)
    new_nopart_multi_actor, new_nopart_multi_actor_info = nopart_multi_actor.apply_gradient(nopart_multi_actor_loss_fn)
    return new_nopart_single_actor, new_nopart_multi_actor, {**new_nopart_single_actor_info, **new_nopart_multi_actor_info}, rng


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

        ic_actions_nonflat_1hot = get_actions_nonflat_1hot_batch(ic_action, num_actions)

        
        _ind_q_mt = (ind_critic(obs, swapped_types_1hot,
                                        ic_actions_nonflat_1hot) * ic_actions_nonflat_1hot).sum(axis=-1)[:, i]
        return _ind_q_mt
        
    def compute_ind_ir2_q_mt(i, t, ic_action):
        m_type = deepcopy(types_nonflat_1hot)
        t_1hot = jnp.tile(make_onehot(t, num_types), (m_type.shape[0], 1, 1))
        m_type = jax.lax.dynamic_update_slice_in_dim(m_type, t_1hot, i, axis=-2)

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



def update_main_actor(main_actor: Model, main_critic: Model, ind_critic: Model, 
                       saobj_ir1_critic: Model, nopart_multi_actor: Model,
                       nopart_single_actor: Model,
                       ind_ir2_critic: Model,
                 batch: collections.namedtuple, rng: PRNGKey,
                 num_agents: int, num_actions: int, num_types: int,
                 main_coef: float, ir1_coef: float, ir2_coef: float, ic1_coef: float, ic2_coef: float, 
                 actor_gumbel_temp: float, actor_straight_through: bool,
                 constraint_gumbel_temp: float, constraint_straight_through: bool,
                 shared_reward: bool) -> Tuple[Model, InfoDict]:
    rng, _rng, key1, key2, key3, key4 = jax.random.split(rng, 6)

    key_list1 = jax.random.split(_rng, num_agents * num_types)

    rng, _rng = jax.random.split(_rng, 2)

    key_list2 = jax.random.split(_rng, num_agents * num_types)

    bs, ags, _ = batch.types_1hot.shape

    swapped_types_1hot = jnp.swapaxes(batch.types_1hot, 0, 1)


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

    
    def main_actor_loss_fn(main_actor_params: Params) -> Tuple[jnp.ndarray, InfoDict]:

        nopart_multi_policy = common.greedy_nopart_multi_actions(num_agents, num_actions, 
                                                nopart_multi_actor.apply_fn, 
                                                nopart_multi_actor.params, batch.obs, expand_types, action_mask=expand_action_mask)
        
        nopart_single_policy = common.greedy_nopart_single_actions(num_agents, num_actions, 
                                                    nopart_single_actor.apply_fn, 
                                                    nopart_single_actor.params, batch.obs, single_types,
                                                    action_mask=single_action_mask)

        for i in range(num_agents):
            nopart_multi_policy  = nopart_multi_policy.at[i, ..., i].set(nopart_single_policy[i])


        nopart_policy_1hot = jax.vmap(get_actions_nonflat_1hot_batch, (0, None), 0)(nopart_multi_policy, num_actions)

        gumbel_actions = common.sample_actions_gumbel(key3, num_agents, num_actions, 
                                                   main_actor.apply_fn, main_actor_params, batch.obs, batch.types_1hot, 
                                                   action_mask=batch.action_mask,
                                                   temperature=constraint_gumbel_temp, hard=constraint_straight_through)
        
        soft_gumbel_actions = common.sample_actions_gumbel(key4, num_agents, num_actions, 
                                                   main_actor.apply_fn, main_actor_params, batch.obs, batch.types_1hot,
                                                   action_mask=batch.action_mask,
                                                   temperature=actor_gumbel_temp, hard=actor_straight_through)

        
        q_main = main_critic(batch.obs, batch.types_1hot, soft_gumbel_actions.reshape(-1, num_agents, num_actions))

        ind_critic_q = (ind_critic(batch.obs, swapped_types_1hot, 
                                               gumbel_actions.reshape(-1, num_agents, num_actions)) * gumbel_actions.reshape(-1, num_agents, num_actions)).sum(axis=-1)

        ind_critic_q = jnp.expand_dims(ind_critic_q, -1)
        
        ind_ir2_critic_q = ind_ir2_critic(batch.obs, swapped_types_1hot, 
                                               gumbel_actions.reshape(-1, num_agents, num_actions))

        main_actor_loss = -q_main.mean()

        ir2_loss = (jax.nn.relu(ind_ir2_critic_q - ind_critic_q) * (batch.action_mask.reshape(bs, num_agents, num_actions))).mean()

        nopart_saobj_critic_q = saobj_ir1_critic(batch.obs, unmasked_expand_types, nopart_policy_1hot)
        nopart_saobj_critic_q = jnp.swapaxes(nopart_saobj_critic_q, 0, 1)

        ir1_loss = jax.nn.relu(nopart_saobj_critic_q - ind_critic_q).mean()

        def compute_ind_q_mt(i, t, sub_key):            
            m_type = deepcopy(batch.types_1hot)
            t_1hot = jnp.tile(make_onehot(t, num_types), (m_type.shape[0], 1, 1))
            m_type = jax.lax.dynamic_update_slice_in_dim(m_type, t_1hot, i, axis=-2)
            _compound_obs = jnp.concatenate((batch.obs, m_type), -1)

            ic_gumbel_actions = common.sample_actions_gumbel(sub_key, num_agents, num_actions, 
                                                main_actor.apply_fn, main_actor_params, batch.obs, m_type, 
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
            ic_gumbel_actions = common.sample_actions_gumbel(sub_key, num_agents, num_actions, 
                                                main_actor.apply_fn, main_actor_params, batch.obs, m_type,
                                                action_mask=batch.action_mask,
                                                temperature=constraint_gumbel_temp, hard=constraint_straight_through)
            _ind_ir2_q_mt = ind_ir2_critic(batch.obs, swapped_types_1hot,
                                               ic_gumbel_actions.reshape(-1, num_agents, num_actions))[..., i, :]
            return _ind_ir2_q_mt
        
        i_t = jnp.array(list(itertools.product(range(num_agents), range(num_types))))

        ic1_q = jax.vmap(compute_ind_q_mt)(i_t.T[0], i_t.T[1], key_list1)

        ic2_q = jax.vmap(compute_ind_ir2_q_mt)(i_t.T[0], i_t.T[1], key_list2) 

        ic1_q = ic1_q.reshape(num_agents, num_types, *ic1_q.shape[1:])

        ic2_q = ic2_q.reshape(num_agents, num_types, *ic2_q.shape[1:])

        ic1_q = jnp.swapaxes(ic1_q, -1, -2)
        ic1_q = jnp.swapaxes(ic1_q, 1, 0)

        ic2_q = jnp.swapaxes(ic2_q, -2, -3)
        ic2_q = jnp.swapaxes(ic2_q, 1, 0)

        ic1_loss = jax.nn.relu(ic1_q - ind_critic_q).mean()
        ic2_loss = (jax.nn.relu(ic2_q - jnp.expand_dims(ind_critic_q, axis=-1)) * \
                    jnp.expand_dims(batch.action_mask.reshape(bs, num_agents, num_actions), axis=-2)).mean()

        loss =  main_coef * main_actor_loss + ir1_coef * ir1_loss +  ir2_coef * ir2_loss + ic1_coef * ic1_loss + ic2_coef * ic2_loss

        return loss, {
            'main_actor_loss': main_actor_loss,
            'ir1_constraint_loss1': ir1_loss,
            'ir2_constraint_loss': ir2_loss,
            'ic1_constraint_loss': ic1_loss,
            'ic2_constraint_loss': ic2_loss,
            'compound_loss': loss,
        }


    def nopart_actor_loss_fn(nopart_multi_actor_params: Params) -> Tuple[jnp.ndarray, InfoDict]:

        

        nopart_multi_policy = common.sample_nopart_multi_actions_gumbel(key1, num_agents, num_actions, 
                                                nopart_multi_actor.apply_fn, 
                                                nopart_multi_actor_params, batch.obs, expand_types, expand_action_mask,
                                                temperature=constraint_gumbel_temp, hard=constraint_straight_through)
        
        nopart_single_policy = common.sample_nopart_single_actions_gumbel(key2, num_agents, num_actions, 
                                                    nopart_single_actor.apply_fn, 
                                                    nopart_single_actor.params, batch.obs, single_types,
                                                    single_action_mask,
                                                    temperature=constraint_gumbel_temp, hard=constraint_straight_through)
        
        for i in range(num_agents):
            nopart_multi_policy = nopart_multi_policy.at[i, ..., num_actions*i:num_actions*(i+1)].set(nopart_single_policy[i])

        nopart_policy_1hot = nopart_multi_policy.reshape(num_agents, -1, num_agents, num_actions)

        main_actions = common.greedy_actions(num_agents, num_actions, 
                                            main_actor.apply_fn, main_actor.params, batch.obs,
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

    
    new_main_actor, new_main_actor_info = main_actor.apply_gradient(main_actor_loss_fn)
    new_nopart_multi_actor, new_nopart_multi_actor_info = nopart_multi_actor.apply_gradient(nopart_actor_loss_fn)
    return new_main_actor, new_nopart_multi_actor, {**new_main_actor_info, **new_nopart_multi_actor_info}, rng


# @partial(jax.jit, static_argnums=(2))
def target_update(net: Model, target_net: Model, tau: float) -> Model:
    new_target_params = jax.tree.map(
        lambda p, tp: p * tau + tp * (1 - tau), net.params,
        target_net.params)

    return target_net.replace(params=new_target_params)