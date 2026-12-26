# JaxARC Baselines

PPO and PQN agents for [JaxARC](https://github.com/aadimator/JaxARC), with the
configs, task splits and hyperparameter search used in the paper. Training runs on a fork of
[Stoix](https://github.com/EdanToledo/Stoix), included as a submodule. The fork adds
PPO with a network shared by the policy and the value function
(`ff_ppo_shared_torso.py`, adapted from Stoix's `ff_ppo.py`), and its PQN bootstraps
from the final observation when an episode is truncated.

## Setup

```bash
git clone --recurse-submodules https://github.com/aadimator/jaxarc-baselines.git
cd jaxarc-baselines
pixi install
pixi run python -m jaxarc_baselines.splits
```

The last command downloads MiniARC, ConceptARC and ARC-AGI-1 into `data/` and
rebuilds the task splits in `configs/env/jaxarc/subsets/`. The splits are already
in the repository, so it should leave them unchanged. `pixi run test` runs the tests.

## Training

`configs/experiment/` has the tuned settings of each benchmark: `ppo_miniarc`,
`ppo_conceptarc`, `ppo_arc10`, `ppo_arc15`, `pqn_miniarc` and `pqn_arc10`.

```bash
pixi run python run_experiment.py experiment=ppo_miniarc arch.seed=1001 \
  logger.base_exp_path=results/ppo_miniarc/seed1001
```

A run trains on the training tasks and evaluates on the test tasks. It uses every
visible GPU; the paper's agents were each trained on one H100. Per-task scores go to
`held_out/` in the run's folder, along with the success rate in training
(`train_success`). The paper's final scores use seeds 1001-1020. On a SLURM cluster,
`scripts/slurm_array.sh` runs one line of a file per array task:

```bash
for seed in $(seq 1001 1020); do
  echo "experiment=ppo_miniarc arch.seed=$seed logger.base_exp_path=results/ppo_miniarc/seed$seed"
done > runs.txt
sbatch --array=1-20 scripts/slurm_array.sh runs.txt
```

This prints the mean exact match over the seeds and its 95% bootstrap interval:

```bash
pixi run python -m jaxarc_baselines.scores results/ppo_miniarc/*
```

Without `experiment=`, a run uses PPO with its default hyperparameters on MiniARC.
The other runs in the paper change these settings:

| Runs | Arguments |
| --- | --- |
| Target hidden | `experiment=ppo_miniarc` or `experiment=pqn_miniarc`, with `env.observation_wrappers.answer_grid=false` |
| Target hidden, training tasks | as above, with `env.eval_scenario=Mini-split_train arch.num_eval_episodes=2848` |
| Greedy evaluation | `experiment=ppo_miniarc arch.evaluation_greedy=true`, seeds 1001-1005 |
| Default PPO | `system.lr=1e-3`, seeds 1001-1010 |
| Default PQN | `system=q_learning/ff_pqn network=arc_spatial_pqn env.eval_scenario=Mini-split_val`, seeds 101-105 |
| Canvas size | `experiment=ppo_miniarc dataset.max_grid_height=N dataset.max_grid_width=N arch.total_num_envs=512 arch.total_timesteps=4e8`, N = 5, 10, 15, 20, 30 |
| Fills outside the grid masked | as above for N = 10 to 30, with `network.actor_network.action_head.mask_out_of_grid_fills=true` |

At 10x10, `experiment=ppo_miniarc` with only the canvas changed gives the longer
unmasked run. The masking comparison with default hyperparameters leaves out
`experiment=`, uses N = 30 and `env.eval_scenario=Mini-split_val`, and seeds 1-5.

The network and reward comparisons use the validation tasks
(`env.eval_scenario=Mini-split_val`) and `system.lr=1e-3`:

| Runs | Arguments |
| --- | --- |
| Standard network | `system=ppo/ff_ppo network=arc_deep_cnn system.actor_lr=1e-3 system.critic_lr=1e-3` in place of `system.lr` |
| No LayerNorm | `network.torso.norm=none` |
| Default starting values | `network.actor_network.action_head.submit_bias=0 network.critic_network.critic_head.bias_init=0` |
| Sparse reward | `reward.similarity_weight=0` |

The standard network is compared with the spatial one without LayerNorm and with
default starting values, also at learning rate 3e-4, for 200M steps (`arch.total_timesteps=2e8
arch.num_evaluation=20`, seeds 1-3). The others train for 800M steps
(`arch.num_evaluation=80`, seeds 1-8). The ConceptARC comparison of LayerNorm uses

```text
dataset=concept_arc env.scenario.name=Concept-split_train
env.scenario.task_name=concept_split_train env.eval_scenario=Concept-split_val
arch.total_num_envs=512 arch.num_eval_episodes=3072 arch.num_evaluation=25
arch.total_timesteps=5e7 system.lr_schedule_timesteps=1e8
```

with the default learning rate and seeds 1-5.

## Hyperparameter search

`configs/tuning.yaml` has the search spaces. Each stage writes a list of runs, one
per line, for the same script:

```bash
pixi run python -m jaxarc_baselines.tuning stage1 ppo_miniarc
sbatch --array=1-96 scripts/slurm_array.sh results/tuning/ppo_miniarc/stage1.txt
pixi run python -m jaxarc_baselines.tuning stage2 ppo_miniarc
sbatch --array=1-20 scripts/slurm_array.sh results/tuning/ppo_miniarc/stage2.txt
pixi run python -m jaxarc_baselines.tuning select ppo_miniarc
```

Each array has to finish before the next command. Set the partition and account for
your cluster on the `sbatch` line.

## License

MIT. The Stoix submodule has its own licence, Apache 2.0. Code adapted from Stoix or
ARCLE (also Apache 2.0) is marked where it appears.
