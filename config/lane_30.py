"""Lane-changing game, 30 agents with 10 entering per step. Paper Fig. 3, bottom."""
from config.lane_15 import get_config as get_base_config


def get_config():

    config = get_base_config()

    config.env.num_agents = 30
    config.env.agent_per_step = 10
    config.main.exp_name = 'lane_30'

    return config
