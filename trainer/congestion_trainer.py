import json
import os
import random
import sys
import importlib
import time

import numpy as np
import jax
import jax.numpy as jnp
import orbax.checkpoint
import shutil

from flax.core.frozen_dict import FrozenDict
# from flax.training import checkpoints, orbax_utils
from flax.training import checkpoints
from eval.congestion_eval import test_mech_congestion as evaluate
from eval.congestion_eval import compute_eval_mech_congestion
from util.loggers import LossLogger, CongestionEvalLogger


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
    num_eval = config.exp.num_eval

    if not os.path.exists(log_path):
        os.makedirs(log_path)

    with open(os.path.join(log_path, 'config.json'), 'w') as f:
        json.dump(config.to_json(), f, indent=4, sort_keys=True)

    loss_logger = LossLogger(log_path)
    eval_logger = CongestionEvalLogger(log_path)
    incremental_eval = config.exp.get('incremental_eval', False)
    if incremental_eval:
        running_eval_logger = CongestionEvalLogger(log_path, suffix='_running')

    rng = set_seed(config.main.seed)

    ckpt_dir = log_path+'/checkpoints'

    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)

    if config.env.name == 'congestion_maintest0':
        env_module = importlib.import_module('.main_test0', 'env.congestion')
        env = env_module.MainTestCongestion(config.env)
        eval_env = env_module.MainTestCongestion(config.env)

    elif config.env.name == 'congestion_main0':
        env_module = importlib.import_module('.main0', 'env.congestion')
        env = env_module.MainTestCongestion(config.env)
        eval_env = env_module.MainTestCongestion(config.env)

    elif config.env.name == 'small_lane':
        env_module = importlib.import_module('.small_lane', 'env.congestion')
        env = env_module.MainTestCongestion(config.env)
        eval_env = env_module.MainTestCongestion(config.env)

    else:
        raise NotImplementedError


    if config.main.mech_type == 'td3':
        from alg.congestion_mechanism import CongestionMechanism as Mech
    elif config.main.mech_type == 'vdn':
        from alg.congestion_vdn import CongestionVDN as Mech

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
    eval_count = 0
    while total_step < num_steps:
        obs, types, action_mask = env.reset()
        done = np.array([False for i in range(env.num_agents)])
        t = 0
        episode_rewards = np.zeros((env.num_agents, ))
        while (done == False).any() and total_step < num_steps:

            actions = mech.env_policy(obs, types, 0.15 + epsilon, action_mask)

            obs_next, rewards, done, action_mask_next = env.step(actions)

            mech.insert_transition(obs, actions, rewards, obs_next, done, types, action_mask, action_mask_next)

            info = mech.train()

            if info:
                loss_logger.log(step_train, **info)

            step_train += 1
            episode_rewards += rewards

            obs = obs_next
            action_mask = action_mask_next
            t += 1

            if total_step % period == 0:
                
                eval_agent_rewards, eval_total_rewards = evaluate(eval_idx, eval_env, mech)
                if incremental_eval:
                    # only score the newest eval round and append, instead of re-scoring the whole history
                    compute_eval_mech_congestion(mech, running_eval_logger, start=mech.eval_buffer.size - 1)
                    running_eval_logger.save()
                    loss_logger.save()
                else:
                    compute_eval_mech_congestion(mech, eval_logger)
                    eval_logger.save()
                    eval_logger.reset()
                eval_idx += 1
                print("*"*50)
                print("Agent rewards: ", eval_agent_rewards)
                print("Total rewards: ", eval_total_rewards)
                print("Total step: ", total_step)
                print("Episode rewards: ", episode_rewards)
                print("eval count: ", eval_count)
                print("*"*50)
                eval_count += 1

                
            total_step += 1

        epsilon *= config.alg.epsilon_decay_rate

        print("episode rewards: ", total_step, episode_rewards.sum(), env.types, env.success, epsilon)
        
        idx_episode += 1

    loss_logger.save()
    compute_eval_mech_congestion(mech, eval_logger)
    eval_logger.save()


if __name__ == '__main__':

    print("&" * 50)
    print(jax.default_backend())
    config_file = importlib.import_module('.' + sys.argv[1], 'config')
    config = config_file.get_config()
    start = time.time()
    train(config)
    end = time.time()
    print('Elapsed time: ', end - start)
