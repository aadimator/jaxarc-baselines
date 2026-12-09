"""The shared-torso PPO variant: one torso, a policy and a value head, one optimizer."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import optax
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from jaxarc import JaxArcConfig
from jaxarc.registration import available_task_ids
from jaxarc.registration.subset_loader import load_all_subsets_for_dataset
from jaxarc_baselines.shared_ppo import (
    learner_setup,
    make_network_apply,
    schedule_updates,
    shared_ppo_loss,
)
from jaxarc_baselines.spatial_network import (
    SpatialPolicyHead,
    SpatialTorso,
    SpatialValueHead,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_OPS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 33, 34]


def compose_config(*overrides):
    with initialize_config_dir(
        str(ROOT / "experiments" / "configs"), version_base="1.2"
    ):
        config = compose(
            "default_ppo_jaxarc",
            overrides=[
                "system=ppo/ff_ppo_shared",
                "network=arc_spatial_shared",
                *overrides,
            ],
        )
    OmegaConf.set_struct(config, False)
    return config


def test_shared_system_config_has_one_learning_rate():
    system = compose_config().system

    assert system.system_name == "ff_ppo_shared"
    assert "lr" in system and "actor_lr" not in system and "critic_lr" not in system
    assert system.vf_coef == 0.5


def fixed_batch(network, params, size=5, batch=64):
    from stoix.systems.ppo.ppo_types import PPOTransition

    keys = jax.random.split(jax.random.PRNGKey(1), 4)
    obs = jax.random.randint(keys[0], (batch, size, size, 12), -1, 10).astype(
        jnp.float32
    )
    policy, value = network.apply(params, obs)
    action = policy.sample(seed=keys[1])
    zeros = jnp.zeros((batch,))
    transition = PPOTransition(
        done=zeros,
        truncated=zeros,
        action=action,
        value=value,
        reward=zeros,
        bootstrap_value=zeros,
        log_prob=policy.log_prob(action),
        obs=obs,
        info={},
    )
    advantages = jax.random.normal(keys[2], (batch,))
    targets = jax.random.normal(keys[3], (batch,))
    return transition, advantages, targets


def test_loss_decreases_on_a_fixed_batch():
    from stoix.networks.base import FeedForwardActorCritic

    network = FeedForwardActorCritic(
        torso=SpatialTorso(channels=16, num_blocks=2),
        action_head=SpatialPolicyHead(action_dim=276, allowed_operations=RAW_OPS),
        critic_head=SpatialValueHead(),
    )
    system = compose_config().system
    obs = jnp.zeros((1, 5, 5, 12))
    params = network.init(jax.random.PRNGKey(0), obs)
    batch = fixed_batch(network, params)
    loss = jax.jit(lambda p: shared_ppo_loss(p, network.apply, *batch, system))
    optimiser = optax.adam(1e-3)
    opt_state = optimiser.init(params)

    first, info = loss(params)
    for _ in range(30):
        grads, _ = jax.grad(lambda p: loss(p), has_aux=True)(params)
        updates, opt_state = optimiser.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
    last, _ = loss(params)

    assert set(info) >= {"actor_loss", "value_loss", "entropy", "total_loss"}
    assert float(last) < float(first)


def test_total_loss_is_policy_plus_weighted_value_minus_weighted_entropy():
    from stoix.networks.base import FeedForwardActorCritic

    network = FeedForwardActorCritic(
        torso=SpatialTorso(channels=8, num_blocks=1),
        action_head=SpatialPolicyHead(action_dim=276, allowed_operations=RAW_OPS),
        critic_head=SpatialValueHead(),
    )
    system = compose_config("system.vf_coef=0.25", "system.ent_coef=0.1").system
    params = network.init(jax.random.PRNGKey(0), jnp.zeros((1, 5, 5, 12)))

    total, info = shared_ppo_loss(
        params, network.apply, *fixed_batch(network, params), system
    )

    expected = info["actor_loss"] + 0.25 * info["value_loss"] - 0.1 * info["entropy"]
    assert float(total) == pytest.approx(float(expected), rel=1e-5)


def test_learner_runs_a_few_updates_on_cpu():
    from stoix.utils import make_env as environments
    from stoix.utils.total_timestep_checker import check_total_timesteps

    if not available_task_ids("Mini", config=JaxArcConfig()):
        pytest.skip("No Mini tasks available")
    load_all_subsets_for_dataset("Mini")
    config = compose_config(
        "env.scenario.name=Mini-all",
        "arch.total_num_envs=4",
        "arch.total_timesteps=64",
        "arch.num_evaluation=1",
        "system.rollout_length=4",
        "system.epochs=2",
        "system.num_minibatches=2",
        "network.torso.channels=8",
        "network.torso.num_blocks=1",
    )
    config.num_devices = len(jax.devices())
    config = check_total_timesteps(config)
    env, _ = environments.make(config=config)

    learn, _, state = learner_setup(
        env, jax.random.split(jax.random.PRNGKey(0), 2), config
    )
    output = learn(state)
    jax.block_until_ready(output)

    before, after = jax.tree.leaves(state.params), jax.tree.leaves(
        output.learner_state.params
    )
    assert any(not jnp.allclose(a, b) for a, b in zip(before, after))
    for name in ("actor_loss", "value_loss", "entropy", "total_loss"):
        assert jnp.isfinite(output.train_metrics[name]).all(), name
    # Collapse diagnostics (strategy-v4 §12). The default raw ops have no Copy input.
    assert "copy_input_prob" not in output.train_metrics
    for name in ("max_action_prob", "submit_prob", "resize_prob"):
        values = output.train_metrics[name]
        assert ((values >= 0) & (values <= 1)).all(), name


def test_run_experiment_registers_the_shared_system():
    import ast
    import importlib

    tree = ast.parse((ROOT / "run_experiment.py").read_text())
    runners = next(
        ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") == "RUNNER_MODULES"
    )

    assert callable(importlib.import_module(runners["ff_ppo_shared"]).run_experiment)


def schedule_config(total, horizon=None):
    config = compose_config(
        f"arch.total_timesteps={total}", "arch.total_num_envs=8", "arch.num_evaluation=2"
    )
    config.num_devices = 1
    if horizon is not None:
        config.system.lr_schedule_timesteps = horizon
    from stoix.utils.total_timestep_checker import check_total_timesteps

    return check_total_timesteps(config)


def test_lr_schedule_spans_the_run_by_default():
    config = schedule_config(total=8 * 128 * 20)

    assert config.system.lr_schedule_timesteps is None
    assert schedule_updates(config) == config.arch.num_updates == 20


def test_lr_schedule_horizon_can_outlast_the_run():
    # Stage 1 of the tuning protocol: the final budget's schedule, stopped halfway.
    config = schedule_config(total=8 * 128 * 20, horizon=8 * 128 * 40)

    assert config.arch.num_updates == 20
    assert schedule_updates(config) == 40


def test_lr_schedule_horizon_shorter_than_the_run_is_rejected():
    config = schedule_config(total=8 * 128 * 20, horizon=8 * 128 * 10)

    with pytest.raises(ValueError, match="lr_schedule_timesteps"):
        schedule_updates(config)


def test_learner_lr_follows_the_horizon():
    from jaxarc_baselines.shared_ppo import make_lr

    config = schedule_config(total=8 * 128 * 20, horizon=8 * 128 * 40)
    config.system.lr = 1e-3
    lr = make_lr(config)
    per_update = config.system.epochs * config.system.num_minibatches

    # Halfway through the run is a quarter of the way through the schedule.
    assert lr(10 * per_update) == pytest.approx(1e-3 * (1 - 10 / 40))
    assert lr(20 * per_update) == pytest.approx(5e-4)


def test_loss_logs_the_named_action_probabilities_and_the_max_probability():
    from stoix.networks.base import FeedForwardActorCritic

    network = FeedForwardActorCritic(
        torso=SpatialTorso(channels=8, num_blocks=1),
        action_head=SpatialPolicyHead(
            action_dim=276, allowed_operations=RAW_OPS, submit_bias=2.0
        ),
        critic_head=SpatialValueHead(),
    )
    system = compose_config().system
    params = network.init(jax.random.PRNGKey(0), jnp.zeros((1, 5, 5, 12)))
    batch = fixed_batch(network, params)

    _, info = shared_ppo_loss(
        params,
        network.apply,
        *batch,
        system,
        named_actions={"submit": (275, 276), "resize": (250, 275)},
    )
    probs = jax.nn.softmax(network.apply(params, batch[0].obs)[0].logits)

    assert float(info["submit_prob"]) == pytest.approx(float(probs[:, 275].mean()), rel=1e-5)
    assert float(info["resize_prob"]) == pytest.approx(
        float(probs[:, 250:275].sum(axis=-1).mean()), rel=1e-5
    )
    assert float(info["max_action_prob"]) == pytest.approx(
        float(probs.max(axis=-1).mean()), rel=1e-5
    )


def test_named_action_metrics_leave_the_loss_unchanged():
    from stoix.networks.base import FeedForwardActorCritic

    network = FeedForwardActorCritic(
        torso=SpatialTorso(channels=8, num_blocks=1),
        action_head=SpatialPolicyHead(action_dim=276, allowed_operations=RAW_OPS),
        critic_head=SpatialValueHead(),
    )
    system = compose_config().system
    params = network.init(jax.random.PRNGKey(0), jnp.zeros((1, 5, 5, 12)))
    batch = fixed_batch(network, params)

    plain, _ = shared_ppo_loss(params, network.apply, *batch, system)
    named, _ = shared_ppo_loss(
        params, network.apply, *batch, system, named_actions={"submit": (275, 276)}
    )

    assert float(plain) == float(named)


def test_make_network_apply_masks_out_of_grid_fills_from_channel_zero():
    from stoix.networks.base import FeedForwardActorCritic
    from jaxarc_baselines.spatial_network import action_ranges

    unmasked_net = FeedForwardActorCritic(
        torso=SpatialTorso(channels=8, num_blocks=1),
        action_head=SpatialPolicyHead(
            action_dim=9901, allowed_operations=RAW_OPS, mask_out_of_grid_fills=False
        ),
        critic_head=SpatialValueHead(),
    )
    assert make_network_apply(unmasked_net) == unmasked_net.apply

    masked_net = FeedForwardActorCritic(
        torso=SpatialTorso(channels=8, num_blocks=1),
        action_head=SpatialPolicyHead(
            action_dim=9901, allowed_operations=RAW_OPS, mask_out_of_grid_fills=True
        ),
        critic_head=SpatialValueHead(),
    )
    obs = jnp.full((2, 30, 30, 12), -1.0, dtype=jnp.float32).at[:, :5, :5, 0].set(3.0)
    params = masked_net.init(
        jax.random.PRNGKey(0), obs, actor_head_kwargs={"active_grid": obs[..., 0] >= 0}
    )
    apply_fn = make_network_apply(masked_net)
    policy, value = apply_fn(params, obs)
    assert value.shape == (2,)
    probs = jax.nn.softmax(policy.logits, axis=-1)
    ranges = action_ranges(RAW_OPS, 9901)
    flat_active = (obs[..., 0] >= 0).reshape(2, 900)
    for colour in range(10):
        start, stop = ranges[f"fill_{colour}"]
        assert float(jnp.max(probs[:, start:stop][~flat_active])) == 0.0
        assert float(jnp.min(probs[:, start:stop][flat_active])) > 0.0
    r_start, r_stop = ranges["resize"]
    s_start, s_stop = ranges["submit"]
    assert float(jnp.min(probs[:, r_start:r_stop])) > 0.0
    assert float(jnp.min(probs[:, s_start:s_stop])) > 0.0

    # Loss and gradient with masked apply_fn stay finite.
    from stoix.systems.ppo.ppo_types import PPOTransition

    action = policy.sample(seed=jax.random.PRNGKey(1))
    zeros = jnp.zeros((2,))
    transition = PPOTransition(
        done=zeros,
        truncated=zeros,
        action=action,
        value=value,
        reward=zeros,
        bootstrap_value=zeros,
        log_prob=policy.log_prob(action),
        obs=obs,
        info={},
    )
    system = compose_config().system
    (_, _), grads = jax.value_and_grad(shared_ppo_loss, has_aux=True)(
        params, apply_fn, transition, jnp.array([1.0, -1.0]), jnp.zeros((2,)), system
    )
    assert all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves(grads))


def test_learner_runs_updates_with_mask_out_of_grid_fills_enabled():
    from stoix.utils import make_env as environments
    from stoix.utils.total_timestep_checker import check_total_timesteps

    if not available_task_ids("Mini", config=JaxArcConfig()):
        pytest.skip("No Mini tasks available")
    load_all_subsets_for_dataset("Mini")

    norm_cfg = compose_config(
        "env.scenario.name=Mini-all",
        "system.normalize_observations=true",
        "network.actor_network.action_head.mask_out_of_grid_fills=true",
    )
    norm_cfg.num_devices = len(jax.devices())
    norm_cfg = check_total_timesteps(norm_cfg)
    env, _ = environments.make(config=norm_cfg)
    with pytest.raises(ValueError, match="normalize_observations"):
        learner_setup(env, jax.random.split(jax.random.PRNGKey(0), 2), norm_cfg)

    config = compose_config(
        "env.scenario.name=Mini-all",
        "dataset.max_grid_height=30",
        "dataset.max_grid_width=30",
        "arch.total_num_envs=4",
        "arch.total_timesteps=64",
        "arch.num_evaluation=1",
        "system.rollout_length=4",
        "system.epochs=2",
        "system.num_minibatches=2",
        "network.torso.channels=8",
        "network.torso.num_blocks=1",
        "network.actor_network.action_head.mask_out_of_grid_fills=true",
    )
    config.num_devices = len(jax.devices())
    config = check_total_timesteps(config)
    env, _ = environments.make(config=config)

    learn, _, state = learner_setup(
        env, jax.random.split(jax.random.PRNGKey(0), 2), config
    )
    output = learn(state)
    jax.block_until_ready(output)

    before, after = jax.tree.leaves(state.params), jax.tree.leaves(
        output.learner_state.params
    )
    assert any(not jnp.allclose(a, b) for a, b in zip(before, after))
    for name in ("actor_loss", "value_loss", "entropy", "total_loss"):
        assert jnp.isfinite(output.train_metrics[name]).all(), name
