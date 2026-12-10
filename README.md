# ReMBo: Learning Recommender Mechanisms for Bayesian Stochastic Games

Code for the AAAI-27 paper

> Bengisu Guresti, Chongjie Zhang, Yevgeniy Vorobeychik. *Learning Recommender Mechanisms for Bayesian Stochastic Games.* AAAI 2027. Extended version with appendix: [arXiv:2505.22979](https://arxiv.org/abs/2505.22979).

ReMBo learns a recommender mechanism that maps reported type profiles to recommended actions. It maximises welfare and penalises two incentive violations that are estimated with learned critics:

- **IC (incentive compatibility):** an agent gains by misreporting its type and then deviating from the recommendation.
- **IR (individual rationality):** an agent gains by opting out and best-responding while the others punish it.

The mechanism can be trained on top of three multi-agent RL algorithms: **MA-TD3**, **VDN** and **DQN-T** (independent DQN trained on the team reward). Each baseline is the same algorithm without the IC and IR terms.

## Installation

```bash
git clone https://github.com/CERL-WUSTL/ReMBo.git
cd ReMBo
pip install -r requirements.txt
pip install -e .
```

The experiments were run with JAX 0.4.25 on NVIDIA GPUs. For GPU training, install the CUDA build of `jaxlib` that matches your system ([JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html)). The matrix games also run on CPU.

## Running the experiments

One command trains one method on one game, with 5 seeds (12340–12344) running in parallel processes:

```bash
python trainer/train_multiprocess.py --config <config> --alg <alg> [--baseline] [--gpus 0]
```

- `--alg`: `ma_td3`, `vdn` or `dqn_t`.
- `--baseline`: train the base algorithm without the IC and IR terms (α₁ = α₂ = 0). Without this flag the ReMBo version is trained.
- `--n_seeds`, `--seed_base`: number of seeds and the first seed.

| Game | `--config` | Agents | Training steps | α (MA-TD3 / VDN / DQN-T) |
|---|---|---|---|---|
| Chicken (matrix game with types) | `chicken` | 2 | 20k | 50 / 50 / 50 |
| Stag Hunt (matrix game with types) | `stag_hunt` | 2 | 20k | 50 / 50 / 50 |
| Lane changing, 15 agents, 5 enter per step | `lane_15` | 15 | 50k | 50 / 50 / 50 |
| Lane changing, 30 agents, 10 enter per step | `lane_30` | 30 | 50k | 50 / 50 / 50 |
| Congestion, 3 destinations | `congestion_3dest` | 10 | 50k | 20 / 100 / 100 |
| Congestion, intersection | `congestion_intersection` | 10 | 50k | 20 / 100 / 100 |
| Lane changing, 50 agents (scaling, extended version) | `lane_50` | 50 | 50k | – / 50 / – |
| Lane changing, 100 agents (scaling, extended version) | `lane_100` | 100 | 60k | – / 166.7 / – |

The scaling experiments were run with VDN only (`--alg vdn`). In `lane_100` the IC term of each update is computed for 10 randomly sampled agents to save memory. Evaluation always covers all agents.

For example, to reproduce every curve of the 30-agent lane-changing game:

```bash
for alg in ma_td3 vdn dqn_t; do
  python trainer/train_multiprocess.py --config lane_30 --alg $alg --baseline
  python trainer/train_multiprocess.py --config lane_30 --alg $alg
done
```

All hyperparameters are in `config/`. The configs reproduce the settings of the runs reported in the paper.

## Outputs and plots

Each run writes to `logs/<config>/<method>_<seed index>/`, where `<method>` is the algorithm name with a `rembo_` prefix for the ReMBo versions (for example `logs/lane_30/rembo_vdn_0/`). The folder contains:

- `config.json`: the full configuration of the run.
- `eval_info.json`: evaluation curves. `total_rewards` is the welfare, `ic2_loss` the IC violation, `ir1_loss` the IR violation and, in the sequential games, `success` the fraction of agents that reach their destination. In the matrix games, `bf_ic2_loss` and `bf_ir1_loss` are the exact violations computed by enumerating the payoff matrices.
- `loss_info.json`: training losses.

To plot welfare, IC and IR for all methods trained on one game (median over seeds with the 25–75% band, as in the paper):

```bash
python eval/plot_results.py --config lane_30
```

## How violations are measured

- **Training:** the IC and IR terms are averaged over agents, misreported types and actions.
- **Evaluation:** the critics are evaluated at every state visited in the evaluation episodes. At each state the violation is the maximum over agents, misreported types and actions. This is then averaged over the states of an episode and over evaluation episodes.
- **Exploration:** ε-greedy with ε = ε₀ · 0.999^episode in the matrix games and ε = 0.15 + ε₀ · 0.999^episode in the sequential games, where ε₀ is `alg.epsilon` in the config.

## Repository structure

```
alg/          ReMBo on MA-TD3 (mechanism.py, congestion_mechanism.py) and on VDN / DQN-T (vdn.py, congestion_vdn.py)
config/       one config per game
env/          matrix games with types (env/matrix) and sequential games (env/congestion)
eval/         evaluation of mechanisms and plotting
network/      MLP and CNN networks
trainer/      training loops and the multi-seed launcher
util/         replay buffers and loggers
```

## Citation

```bibtex
@inproceedings{guresti2027rembo,
  title     = {Learning Recommender Mechanisms for Bayesian Stochastic Games},
  author    = {Guresti, Bengisu and Zhang, Chongjie and Vorobeychik, Yevgeniy},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT, see [LICENSE](LICENSE).
