"""Lane-changing scaling run: 50 agents with 10 entering per step (ReMBo-VDN, extended version, appendix)."""
from config.lane_30 import get_config as get_base_config


def get_config():

    config = get_base_config()

    config.env.num_agents = 50
    config.env.agent_per_step = 10
    # score each evaluation round as it happens (eval_info_running.json); the final re-scoring of all
    # rounds with the final critics into eval_info.json still runs at the end of training
    config.exp.incremental_eval = True
    config.main.exp_name = 'lane_50'

    return config
