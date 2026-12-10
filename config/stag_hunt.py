"""Bayesian Stag Hunt (repeated 2-player matrix game; types: prefers stag / prefers rabbit). Paper Fig. 2, bottom.

Same as chicken.py except for the payoffs, learning rates and checkpoint period.
"""
from config.chicken import get_config as get_base_config


def get_config():

    config = get_base_config()

    # type 0 = prefers stag, 1 = prefers rabbit; action 0 = Stag, 1 = Rabbit (paper Table 2)
    config.env.payoff_dict_0 = {'0 0': [[3., 0.], [1., 1.]], '0 1': [[3., 0.], [1., 1.]],
                                '1 0': [[2., 0.], [3., 3.]], '1 1': [[2., 0.], [3., 3.]]}
    config.env.payoff_dict_1 = {'0 0': [[3., 1.], [0., 1.]], '0 1': [[2., 3.], [0., 3.]],
                                '1 0': [[3., 1.], [0., 1.]], '1 1': [[2., 3.], [0., 3.]]}

    config.alg.lr_actor = 1e-4
    config.alg.lr_critic = 1e-3
    config.alg.lr_critic_peak = 3e-3

    config.main.save_period = 2000
    config.main.exp_name = 'stag_hunt'

    return config
