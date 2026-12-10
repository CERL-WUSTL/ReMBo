"""Bayesian Chicken (repeated 2-player matrix game; types: risk-averse / risk-taking). Paper Fig. 2, top."""
from ml_collections import ConfigDict


def get_config():

    config = ConfigDict()
    config.exp_type = 'matrix'

    config.exp = ConfigDict()
    config.exp.num_steps = 20000
    config.exp.period = 100
    config.exp.num_eval = 20

    config.env = ConfigDict()
    config.env.name = '2p2t'
    config.env.num_steps = 10
    config.env.history = 0
    config.env.num_actions = 2
    # payoff_dict_i['<type_0> <type_1>'][a_0][a_1] is player i's payoff; type 0 = risk-averse, 1 = risk-taking;
    # action 0 = Chicken, 1 = Dare (paper Table 1)
    config.env.payoff_dict_0 = {'0 0': [[2., 1.], [3., 0.]], '0 1': [[2., 1.], [3., 0.]],
                                '1 0': [[1., 0.], [3., 1.]], '1 1': [[1., 0.], [3., 1.]]}
    config.env.payoff_dict_1 = {'0 0': [[2., 3.], [1., 0.]], '0 1': [[1., 3.], [0., 1.]],
                                '1 0': [[2., 3.], [1., 0.]], '1 1': [[1., 3.], [0., 1.]]}

    config.alg = ConfigDict()
    config.alg.name = 'mech'
    config.alg.epsilon = 0.8
    config.alg.epsilon_decay_rate = 0.999
    config.alg.gamma = 0.99
    config.alg.lr_actor = 3e-4
    config.alg.lr_actor_peak = 3e-4
    config.alg.lr_critic = 3e-3
    config.alg.lr_critic_peak = 3e-4
    config.alg.lr_warmup_steps = 5000
    config.alg.lr_decay_steps = 15000
    config.alg.lr_end_value = 5e-5
    config.alg.lr_decay = False
    config.alg.tau = 0.01
    config.alg.batch_size = 32
    config.alg.buffer_size = 20000
    config.alg.eval_buffer_size = 201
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
    config.main.exp_name = 'chicken'
    config.main.max_to_keep = 40
    config.main.model_name = 'model.ckpt'
    config.main.save_period = 30
    config.main.save_keep = 10
    config.main.print_period = 10
    config.main.seed = 12340
    config.main.summarize = False
    config.main.report_decay = 0.02
    config.main.mech_type = 'vdn'

    config.net = ConfigDict()
    config.net.n_h1 = 64
    config.net.n_h2 = 64
    config.net.bayes = True

    return config
