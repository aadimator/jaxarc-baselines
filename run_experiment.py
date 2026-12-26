"""Train an agent on JaxARC with Stoix.

python run_experiment.py experiment=ppo_miniarc arch.seed=1001
"""

from __future__ import annotations

import importlib

import hydra
from jaxarc.registration.subset_loader import load_all_subsets_for_dataset
from omegaconf import DictConfig, OmegaConf
from stoix.utils import logger as stoix_logger

from jaxarc_baselines.held_out import JaxARCLogger

# Stoix systems create their logger themselves, so ours has to be in place before
# a system is imported.
stoix_logger.StoixLogger = JaxARCLogger

SYSTEMS = {
    "ff_ppo": "stoix.systems.ppo.anakin.ff_ppo",
    "ff_ppo_shared_torso": "stoix.systems.ppo.anakin.ff_ppo_shared_torso",
    "ff_pqn": "stoix.systems.q_learning.ff_pqn",
}


@hydra.main(config_path="configs", config_name="config", version_base="1.2")
def main(config: DictConfig) -> float:
    OmegaConf.set_struct(config, False)
    for dataset in ("Mini", "Concept", "AGI1"):
        load_all_subsets_for_dataset(dataset)
    system = importlib.import_module(SYSTEMS[config.system.system_name])
    return system.run_experiment(config)


if __name__ == "__main__":
    main()
