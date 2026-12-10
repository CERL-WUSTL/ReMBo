"""Train ReMBo or a baseline on one domain, one process per seed.

Examples:
    python trainer/train_multiprocess.py --config lane_30 --alg vdn              # ReMBo-VDN, 5 seeds
    python trainer/train_multiprocess.py --config lane_30 --alg vdn --baseline   # VDN baseline (alpha_1 = alpha_2 = 0)

Logs go to logs/<config>/<method>_<seed index>/ (config.json, eval_info.json, ...).
"""
import argparse
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from multiprocessing import Process
from copy import deepcopy

CONFIGS = ['chicken', 'stag_hunt', 'lane_15', 'lane_30', 'congestion_3dest', 'congestion_intersection',
           'lane_50', 'lane_100']

# Base algorithms of the paper. DQN-T runs the VDN code path without value decomposition:
# per-agent Q-networks trained on the shared team reward.
ALGS = {
    'ma_td3': dict(mech_type='td3', vdn=False),
    'vdn': dict(mech_type='vdn', vdn=True),
    'dqn_t': dict(mech_type='vdn', vdn=False),
}
METHOD_NAMES = {'ma_td3': 'MA-TD3', 'vdn': 'VDN', 'dqn_t': 'DQN-T'}


def make_config(config_name, alg, baseline):
    config = importlib.import_module('.' + config_name, 'config').get_config()
    config.main.mech_type = ALGS[alg]['mech_type']
    config.alg.vdn = ALGS[alg]['vdn']
    config.alg.shared_reward = True
    # A baseline is the same run with the incentive terms switched off.
    coef = 0. if baseline else float(config.alg.alpha[alg])
    config.alg.ir1_coef = coef  # alpha_2: IR (opt out)
    config.alg.ic2_coef = coef  # alpha_1: IC (misreport and deviate)
    config.main.exp_name = config_name
    config.main.dir_name = ('' if baseline else 'rembo_') + alg
    return config


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, choices=CONFIGS, required=True)
    parser.add_argument('--alg', type=str, choices=list(ALGS), default='vdn')
    parser.add_argument('--baseline', action='store_true',
                        help='train the base algorithm without the IC/IR terms')
    parser.add_argument('--gpus', type=str, default='0')
    parser.add_argument('--seed_base', type=int, default=12340)
    parser.add_argument('--n_seeds', type=int, default=5)
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = "False"

    config = make_config(args.config, args.alg, args.baseline)

    if config.exp_type == 'matrix':
        import matrix_trainer as trainer
    else:
        import congestion_trainer as trainer

    print(('' if args.baseline else 'ReMBo-') + METHOD_NAMES[args.alg], 'on', args.config,
          '| seeds', args.seed_base, 'to', args.seed_base + args.n_seeds - 1)

    processes = []
    dir_name_base = config.main.dir_name
    for idx_run in range(args.n_seeds):
        config_copy = deepcopy(config)
        config_copy.main.seed = args.seed_base + idx_run
        config_copy.main.dir_name = dir_name_base + '_{:d}'.format(idx_run)
        p = Process(target=trainer.train, args=(config_copy,))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()
