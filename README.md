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
```

## License

MIT. The Stoix submodule has its own licence, Apache 2.0.
