import json
import os
import random
import sys
import importlib
import time
from copy import deepcopy

import numpy as np
import jax
import jax.numpy as jnp
# import orbax.checkpoint
import shutil

from flax.core.frozen_dict import FrozenDict
# from flax.training import checkpoints, orbax_utils
from flax.training import checkpoints
from eval.matrix_eval import test_mech_matrix as evaluate
from eval.matrix_eval import compute_eval_mech_matrix
from util.loggers import LossLogger, MeanMatrixEvalLogger


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    rng = jax.random.PRNGKey(seed)
    return rng


def train(config):

    dir_name = config.main.dir_name
    exp_name = config.main.exp_name
    root_dir_name = config.main.root_dir_name
    log_path = os.path.join(root_dir_name, exp_name, dir_name)
    model_name = config.main.model_name
    save_period = config.main.save_period

    if not os.path.exists(log_path):
        os.makedirs(log_path)

    with open(os.path.join(log_path, 'config.json'), 'w') as f:
        json.dump(config.to_json(), f, indent=4, sort_keys=True)

    loss_logger = LossLogger(log_path)

    eval_logger = MeanMatrixEvalLogger(log_path)

    rng = set_seed(config.main.seed)

    ckpt_dir = log_path+'/checkpoints'

    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)

    if config.env.name == '2p2t':
        env_module = importlib.import_module('.two_player_two_type', 'env.matrix')
        env = env_module.TwoPlayerTwoTypeGame(config.env)
        eval_env = env_module.TwoPlayerTwoTypeGame(config.env)
    else:
        raise NotImplementedError    

    if config.main.mech_type == 'td3':
        from alg.mechanism import Mechanism as Mech
    elif config.main.mech_type == 'vdn':
        from alg.vdn import VDNMechanism as Mech

    num_steps = config.exp.num_steps
    period = config.exp.period
    num_eval = config.exp.num_eval



    mech = Mech(env.observation_space, config.alg, config.net,
                    env.num_actions, env.num_agents, env.num_types, rng=rng, max_steps=env.num_steps, num_eval=num_eval)
    
     

    total_step = 0
    step_train = 0
    idx_episode = 0
    eval_idx = 0
    epsilon = config.alg.epsilon
    while total_step < num_steps:

        obs, types = env.reset()
        done = np.array([False for i in range(env.num_agents)])
        t = 0
        episode_rewards = np.zeros((env.num_agents, ))

        while (done == False).any() and total_step < num_steps:

            # print("Episode: ", idx_episode, "Step: ", total_step, "Time: ", t)

            actions = mech.env_policy(obs, types, epsilon)

            obs_next, rewards, done, _ = env.step(actions)

            

            mech.insert_transition(obs, actions, rewards, obs_next, done, types)

            info = mech.train()

            if info:
                loss_logger.log(step_train, **info)

            step_train += 1
            episode_rewards += rewards

            obs = obs_next
            t += 1

            if total_step % period == 0:

                type_list, agent_rewards, total_rewards, bf_ir1_loss, bf_ir2_loss, \
                    bf_ic1_loss, bf_ic2_loss = evaluate(eval_idx, eval_env, mech, bf=True)
                eval_logger.bf_log(bf_ir1_loss, bf_ir2_loss, bf_ic1_loss, bf_ic2_loss)
                compute_eval_mech_matrix(mech, eval_logger)
                eval_logger.save()
                eval_logger.reset_no_bf()
                eval_idx += 1

                print("Agent rewards: ", agent_rewards)
                print("Total rewards: ", total_rewards)
                print("Total step: ", total_step, t)
                print("Episode rewards: ", episode_rewards)
                print("BF IR1 loss: ", bf_ir1_loss)
                print("BF IC2 loss: ", bf_ic2_loss)
                print("*"*50)

            total_step += 1

        epsilon *= config.alg.epsilon_decay_rate

        idx_episode += 1

    loss_logger.save()


    compute_eval_mech_matrix(mech, eval_logger)
    eval_logger.save()
    


def train_critics(config, mech, env):

    dir_name = config.main.dir_name
    exp_name = config.main.exp_name
    root_dir_name = config.main.root_dir_name


    num_steps = config.exp.num_steps
    period = config.exp.period
    num_eval = config.exp.num_eval

    mech.reset_critics(reset_buffers=True)

    total_step = 0
    step_train = 0
    idx_episode = 0
    eval_idx = 0
    epsilon = config.alg.epsilon
    while total_step < num_steps:

        obs, types = env.reset()
        done = np.array([False for i in range(env.num_agents)])
        t = 0
        episode_rewards = np.zeros((env.num_agents, ))

        while (done == False).any() and total_step < num_steps:

            actions = mech.env_policy(obs, types, epsilon)

            obs_next, rewards, done, _ = env.step(actions)

            mech.insert_transition(obs, actions, rewards, obs_next, done, types)

            info = mech.train_critics()

            step_train += 1
            episode_rewards += rewards

            obs = obs_next
            t += 1
            
            total_step += 1

        epsilon *= config.alg.epsilon_decay_rate

        idx_episode += 1

    return mech




if __name__ == '__main__':

    config_file = importlib.import_module('.' + sys.argv[1], 'config')
    config = config_file.get_config()
    train(config)
