"""Lane-changing scaling run: 100 agents with 20 entering per step (ReMBo-VDN, extended version, appendix)."""
from config.lane_50 import get_config as get_base_config


def get_config():

    config = get_base_config()

    config.env.num_agents = 100
    config.env.agent_per_step = 20

    # The IC/IR training losses are means over agents, while the VDN welfare loss sums over agents, so the
    # incentive weights are scaled with n to keep the 30-agent per-agent weight: 50 * 100 / 30.
    config.alg.alpha = {'ma_td3': 50. * 100 / 30, 'vdn': 50. * 100 / 30, 'dqn_t': 50. * 100 / 30}
    config.alg.ir1_coef = 50. * 100 / 30
    config.alg.ic2_coef = 50. * 100 / 30
    # Estimate the IC term on 10 agents sampled uniformly per update (unbiased for the mean over agents).
    # Evaluation still scores every agent.
    config.alg.ic_sample_agents = 10
    config.alg.batch_size = 5
    # score evaluation episodes one time step at a time to bound memory (same result)
    config.alg.eval_loss_per_step = True

    config.exp.num_steps = 60000
    config.exp.period = 1000
    config.exp.num_eval = 10
    config.main.exp_name = 'lane_100'

    return config
