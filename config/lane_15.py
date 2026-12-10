"""Lane-changing game, 15 agents with 5 entering per step. Paper Fig. 3, top."""
from ml_collections import ConfigDict


def get_config():

    config = ConfigDict()
    config.exp_type = 'congestion'

    config.exp = ConfigDict()
    config.exp.num_steps = 50000
    config.exp.period = 500
    config.exp.num_eval = 40

    config.env = ConfigDict()
    config.env.name = 'small_lane'
    config.env.num_agents = 15
    config.env.agent_per_step = 5
    config.env.edge_list = None
    config.env.weight_list = None
    config.env.cost_coef = 1
    config.env.cost_exp = 2
    config.env.max_steps = 80
    config.env.single_source = False

    config.alg = ConfigDict()
    config.alg.name = 'mech'
    # exploration is epsilon-greedy with epsilon = 0.15 + config.alg.epsilon * decay^episode, i.e. 0.95 -> 0.15
    config.alg.epsilon = 0.8
    config.alg.epsilon_decay_rate = 0.999
    config.alg.gamma = 0.99
    config.alg.lr_actor = 1e-4
    config.alg.lr_actor_peak = 3e-4
    config.alg.lr_critic = 5e-4
    config.alg.lr_critic_peak = 1e-3
    config.alg.lr_warmup_steps = 20000
    config.alg.lr_decay_steps = 30000
    config.alg.lr_end_value = 5e-5
    config.alg.lr_decay = False
    config.alg.tau = 0.01
    config.alg.batch_size = 16
    config.alg.buffer_size = 1000000
    config.alg.eval_buffer_size = 101
    # ReMBo loss weights (paper Eq. 5 with alpha_0 = 1): ir1 = IR (opt out), ic2 = IC (misreport + deviate).
    # train_multiprocess.py sets ir1_coef = ic2_coef = alpha[--alg], or 0 with --baseline.
    config.alg.alpha = {'ma_td3': 50., 'vdn': 50., 'dqn_t': 50.}
    config.alg.main_coef = 1.
    config.alg.ir1_coef = 50.
    config.alg.ir2_coef = 0.
    config.alg.ic1_coef = 0.
    config.alg.ic2_coef = 50.
    config.alg.target_policy_noise = 0.1
    config.alg.target_policy_smoothing = False
    config.alg.actor_gumbel_temp = 1.
    config.alg.actor_straight_through = False
    config.alg.constraint_gumbel_temp = 1.
    config.alg.constraint_straight_through = True
    config.alg.actor_update_period = 5
    config.alg.vdn = True
    config.alg.shared_reward = True

    config.main = ConfigDict()
    config.main.root_dir_name = 'logs'
    config.main.dir_name = ''
    config.main.exp_name = 'lane_15'
    config.main.max_to_keep = 40
    config.main.model_name = 'model.ckpt'
    config.main.save_period = 300
    config.main.save_keep = 10
    config.main.print_period = 10
    config.main.seed = 12340
    config.main.summarize = False
    config.main.report_decay = 0.02
    config.main.mech_type = 'vdn'

    config.net = ConfigDict()
    config.net.num_heads = 8
    config.net.embed_dim = 64
    config.net.qkv_features = 64
    config.net.out_features = 64
    config.net.K = 3
    config.net.kernel = (3, 3)
    config.net.n_filters = 6
    config.net.n_h1 = 64
    config.net.n_h2 = 64
    config.net.stride = (1, 1)
    config.net.index = True
    config.net.bayes = True
    config.net.double = True

    return config
