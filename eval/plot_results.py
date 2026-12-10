"""Plot welfare, IC violation and IR violation for every method trained on one config.

Usage:
    python eval/plot_results.py --config lane_30            # reads logs/lane_30/<method>_<seed>/eval_info.json
    python eval/plot_results.py --config chicken --out chicken.png

Curves follow the paper: each seed is smoothed with an exponential moving average (alpha = 0.25),
then the median over seeds is drawn with the 25-75% band. Dashed lines are the base algorithms,
solid lines their ReMBo versions.

IC is `ic2_loss` and IR is `ir1_loss` (critic estimates: max over agents, misreports and actions,
averaged over the visited states and evaluation episodes). In the matrix games the exact violations,
computed by enumerating the payoff matrices, are in `bf_ic2_loss` and `bf_ir1_loss`; the paper's main
matrix results use these (pass --estimated to plot the critic estimates instead).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

METHODS = [('ma_td3', 'MA-TD3', 0), ('vdn', 'VDN', 3), ('dqn_t', 'DQN-T', 2)]
SMOOTH_ALPHA = 0.25


def load(run_dir, n_seeds, key):
    curves, steps = [], None
    for i in range(n_seeds):
        path = os.path.join(run_dir + '_{:d}'.format(i), 'eval_info.json')
        if not os.path.exists(path):
            continue
        with open(path) as f:
            d = json.load(f)
        curves.append(pd.Series(d[key], dtype=float).ewm(alpha=SMOOTH_ALPHA).mean().to_numpy())
        period = 1
        cfg_path = os.path.join(run_dir + '_{:d}'.format(i), 'config.json')
        if os.path.exists(cfg_path):  # eval_step counts evaluations; one evaluation every exp.period steps
            with open(cfg_path) as f:
                cfg = json.load(f)
            cfg = json.loads(cfg) if isinstance(cfg, str) else cfg
            period = cfg['exp']['period']
        run_steps = [s * period for s in d['eval_step']]
        steps = run_steps if steps is None or len(run_steps) < len(steps) else steps
    if not curves:
        return None, None
    n = min(len(c) for c in curves)
    return np.asarray(steps[:n]), np.stack([c[:n] for c in curves])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--log_dir', type=str, default='logs')
    parser.add_argument('--n_seeds', type=int, default=5)
    parser.add_argument('--estimated', action='store_true',
                        help='matrix games: plot critic estimates instead of exact violations')
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()

    matrix = args.config in ('chicken', 'stag_hunt')
    prefix = 'bf_' if matrix and not args.estimated else ''
    panels = [('total_rewards', 'Welfare'), (prefix + 'ic2_loss', 'IC violation'), (prefix + 'ir1_loss', 'IR violation')]
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    plt.rcParams.update({'font.size': 15, 'lines.linewidth': 2})
    fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(25, 5))
    for alg, name, c in METHODS:
        for rembo in (False, True):
            run_dir = os.path.join(args.log_dir, args.config, ('rembo_' if rembo else '') + alg)
            for ax, (key, title) in zip(axs, panels):
                steps, y = load(run_dir, args.n_seeds, key)
                if y is None:
                    continue
                ax.plot(steps, np.quantile(y, 0.5, axis=0), color=colors[c % len(colors)],
                        linestyle='solid' if rembo else 'dashed', label=('ReMBo-' if rembo else '') + name)
                ax.fill_between(steps, np.quantile(y, 0.25, axis=0), np.quantile(y, 0.75, axis=0),
                                color=colors[c % len(colors)], alpha=.1)
    for ax, (key, title) in zip(axs, panels):
        ax.set_title(title)
        ax.set_xlabel('Training steps')
    axs[0].legend()
    plt.tight_layout()
    out = args.out or '{}.png'.format(args.config)
    plt.savefig(out)
    print('saved', out)
