"""Every config composes, and its environment and network agree on the actions."""

from __future__ import annotations

from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import pytest
from hydra import compose, initialize_config_dir
from jaxarc.registration.subset_loader import load_all_subsets_for_dataset
from jaxarc.stoix_adapter import make_jaxarc_env

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = sorted(
    path.stem for path in (ROOT / "configs" / "experiment").glob("*.yaml")
)


@pytest.fixture(scope="module", autouse=True)
def subsets():
    for dataset in ("Mini", "Concept", "AGI1"):
        load_all_subsets_for_dataset(dataset)


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_network_matches_the_environment(experiment):
    with initialize_config_dir(str(ROOT / "configs"), version_base="1.2"):
        config = compose("config", overrides=[f"experiment={experiment}"])
    env, eval_env = make_jaxarc_env(config)
    num_actions = int(env.action_space().num_values)
    height, width = config.dataset.max_grid_height, config.dataset.max_grid_width

    # Ten fills and Resize at every cell, then Submit.
    assert num_actions == 11 * height * width + 1
    # Working grid, target, input and five demonstration pairs.
    assert env.observation_space().shape == (height, width, 13)
    assert eval_env.observation_space().shape == (height, width, 13)

    head = hydra.utils.instantiate(
        config.network.actor_network.action_head, action_dim=num_actions
    )
    torso = hydra.utils.instantiate(config.network.torso)
    observation = jnp.zeros((1, height, width, 13))

    def action_scores(key):
        features, _ = torso.init_with_output(key, observation)
        distribution, _ = head.init_with_output(key, features)
        logits = getattr(distribution, "logits", None)
        return distribution.preferences if logits is None else logits

    assert jax.eval_shape(action_scores, jax.random.PRNGKey(0)).shape == (
        1,
        num_actions,
    )
