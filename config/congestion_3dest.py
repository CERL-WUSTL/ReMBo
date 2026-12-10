"""3-destination congestion game, 10 agents (all start at s; type = destination). Paper Fig. 4, top.

Same as lane_15.py except for the fields set below.
"""
from config.lane_15 import get_config as get_base_config


def get_config():

    config = get_base_config()

    config.env.name = 'congestion_main0'
    config.env.num_agents = 10
    config.env.agent_per_step = 3
    config.env.cost_exp = 1

    # epsilon-greedy: 0.15 + 0.65 * decay^episode, i.e. 0.8 -> 0.15
    config.alg.epsilon = 0.65
    config.alg.lr_critic = 1e-3
    config.alg.lr_critic_peak = 3e-3
    config.alg.batch_size = 32
    config.alg.eval_buffer_size = 201
    config.alg.alpha = {'ma_td3': 20., 'vdn': 100., 'dqn_t': 100.}
    config.alg.ir1_coef = 100.
    config.alg.ic2_coef = 100.

    config.main.exp_name = 'congestion_3dest'

    return config
