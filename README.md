# JaxARC Baselines

Baselines for [JaxARC](https://github.com/aadimator/JaxARC). Training runs on a fork of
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

## License

MIT. The Stoix submodule has its own licence, Apache 2.0.
