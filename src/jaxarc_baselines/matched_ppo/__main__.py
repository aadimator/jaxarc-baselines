"""Time PPO training with the same agent on JaxARC or on ARCLE.

python -m jaxarc_baselines.matched_ppo configs/matched_ppo/miniarc.yaml --backend jaxarc --out miniarc.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState

from .backends import ARCLEBackend, BatchState, JaxArcBackend, make_backend
from .config import PRECISIONS, BenchmarkConfig, load_config
from .policy import PolicyAction, PolicyModel, make_model, select_action
from .ppo import LossMetrics, RolloutBatch, create_train_state, make_rollout_update
from .tasks import load_task_bundle

Collector = Callable[
    [Any, BatchState, jax.Array],
    tuple[BatchState, jax.Array, RolloutBatch],
]


def _stack_rollout(items: list[RolloutBatch]) -> RolloutBatch:
    return jax.tree_util.tree_map(lambda *values: jnp.stack(values), *items)


def _make_jaxarc_collector(
    backend: JaxArcBackend,
    model: PolicyModel,
    rollout_length: int,
) -> Collector:
    """Compile environment rollout and inference together."""

    @jax.jit
    def collect(
        params: Any,
        initial_state: BatchState,
        initial_key: jax.Array,
    ) -> tuple[BatchState, jax.Array, RolloutBatch]:
        def step(carry, _unused):
            state, key = carry
            key, action_key, reset_key = jax.random.split(key, 3)
            action = select_action(
                model,
                params,
                state.observation,
                state.valid_rows,
                state.valid_cols,
                action_key,
            )
            reset_keys = jax.random.split(reset_key, state.observation.shape[0])
            transition = backend.step(
                state,
                action.operation,
                action.row,
                action.col,
                reset_keys,
            )
            record = RolloutBatch(
                observation=state.observation,
                valid_rows=state.valid_rows,
                valid_cols=state.valid_cols,
                variant_index=state.variant_index,
                operation=action.operation,
                row=action.row,
                col=action.col,
                old_log_probability=action.log_probability,
                old_value=action.value,
                reward=transition.reward,
                done=transition.done,
                success=transition.success,
                terminal_similarity=transition.terminal_similarity,
            )
            return (transition.state, key), record

        (final_state, final_key), rollout = jax.lax.scan(
            step,
            (initial_state, initial_key),
            xs=None,
            length=rollout_length,
        )
        return final_state, final_key, rollout

    return collect


def _make_arcle_collector(
    backend: ARCLEBackend,
    model: PolicyModel,
    rollout_length: int,
) -> Collector:
    """Run ARCLE transitions on host while keeping policy inference jitted."""

    @jax.jit
    def choose(
        params: Any,
        state: BatchState,
        key: jax.Array,
    ) -> PolicyAction:
        return select_action(
            model,
            params,
            state.observation,
            state.valid_rows,
            state.valid_cols,
            key,
        )

    def collect(
        params: Any,
        initial_state: BatchState,
        initial_key: jax.Array,
    ) -> tuple[BatchState, jax.Array, RolloutBatch]:
        state = initial_state
        key = initial_key
        records: list[RolloutBatch] = []
        for _ in range(rollout_length):
            key, action_key, reset_key = jax.random.split(key, 3)
            action = choose(params, state, action_key)
            transition = backend.step(
                state,
                action.operation,
                action.row,
                action.col,
                jax.random.split(reset_key, state.observation.shape[0]),
            )
            records.append(
                RolloutBatch(
                    observation=state.observation,
                    valid_rows=state.valid_rows,
                    valid_cols=state.valid_cols,
                    variant_index=state.variant_index,
                    operation=action.operation,
                    row=action.row,
                    col=action.col,
                    old_log_probability=action.log_probability,
                    old_value=action.value,
                    reward=transition.reward,
                    done=transition.done,
                    success=transition.success,
                    terminal_similarity=transition.terminal_similarity,
                )
            )
            state = transition.state
        return state, key, _stack_rollout(records)

    return collect


def _make_collector(
    backend: JaxArcBackend | ARCLEBackend,
    model: PolicyModel,
    rollout_length: int,
) -> Collector:
    if isinstance(backend, JaxArcBackend):
        return _make_jaxarc_collector(
            backend,
            model,
            rollout_length,
        )
    return _make_arcle_collector(
        backend,
        model,
        rollout_length,
    )


def _make_value_function(model: PolicyModel):
    @jax.jit
    def value(params: Any, observation: jax.Array) -> jax.Array:
        return model.apply(params, observation).value

    return value


def _loss_metrics_dict(metrics: LossMetrics) -> dict[str, float]:
    return {
        field: float(np.asarray(getattr(metrics, field)))
        for field in LossMetrics._fields
    }


def _make_training_step(
    backend: JaxArcBackend | ARCLEBackend,
    model: PolicyModel,
    config: BenchmarkConfig,
) -> Callable[
    [TrainState, BatchState, jax.Array],
    tuple[
        TrainState,
        BatchState,
        jax.Array,
        RolloutBatch,
        LossMetrics,
    ],
]:
    """Build one complete rollout-plus-PPO update.

    JaxARC compiles this whole function. ARCLE must return to Python for
    environment transitions, then calls the same compiled PPO update.
    """
    collector = _make_collector(
        backend,
        model,
        config.rollout_length,
    )
    value_function = _make_value_function(model)
    update_rollout = make_rollout_update(model, config)

    def step(
        train_state: TrainState,
        state: BatchState,
        key: jax.Array,
    ) -> tuple[
        TrainState,
        BatchState,
        jax.Array,
        RolloutBatch,
        LossMetrics,
    ]:
        state, key, rollout = collector(train_state.params, state, key)
        last_value = value_function(train_state.params, state.observation)
        train_state, key, metrics = update_rollout(
            train_state,
            rollout,
            last_value,
            key,
        )
        return train_state, state, key, rollout, metrics

    return jax.jit(step) if isinstance(backend, JaxArcBackend) else step


def _rollout_statistics(rollout: RolloutBatch) -> dict[str, float | int]:
    rewards = np.asarray(jax.device_get(rollout.reward))
    dones = np.asarray(jax.device_get(rollout.done), dtype=np.bool_)
    successes = np.asarray(jax.device_get(rollout.success), dtype=np.bool_)
    similarities = np.asarray(jax.device_get(rollout.terminal_similarity))
    completed = int(dones.sum())
    exact = int(successes.sum())
    terminal_values = similarities[dones]
    return {
        "mean_step_reward": float(rewards.mean()),
        "completed_episodes": completed,
        "exact_successes": exact,
        "exact_success_rate": exact / completed if completed else 0.0,
        "mean_terminal_similarity": (
            float(terminal_values.mean()) if completed else 0.0
        ),
    }


def train(config: BenchmarkConfig, backend_name: str, seed: int) -> dict[str, Any]:
    """Train once and return the training speed after compilation."""
    backend = make_backend(backend_name, config, load_task_bundle(config))
    model = make_model(config.policy_architecture, config.grid_size, config.precision)
    initialization_key, training_key = jax.random.split(jax.random.PRNGKey(seed))
    initial_train_state = create_train_state(model, config, initialization_key)
    training_step = _make_training_step(backend, model, config)

    # One update to compile, then start over.
    compile_started = time.perf_counter()
    warm_train_state, warm_state, *_ = training_step(
        initial_train_state, backend.reset(seed), training_key
    )
    jax.block_until_ready((warm_train_state.step, warm_state.observation))
    compile_seconds = time.perf_counter() - compile_started

    state = backend.reset(seed)
    train_state, key = initial_train_state, training_key
    started = time.perf_counter()
    for update in range(1, config.num_updates + 1):
        train_state, state, key, rollout, loss_metrics = training_step(
            train_state, state, key
        )
        if (
            update == 1
            or update % config.log_interval_updates == 0
            or update == config.num_updates
        ):
            timesteps = update * config.steps_per_update
            record = {
                "timesteps": timesteps,
                "steps_per_second": timesteps / (time.perf_counter() - started),
                **_rollout_statistics(rollout),
                **_loss_metrics_dict(loss_metrics),
            }
            print(json.dumps(record), flush=True)
    jax.block_until_ready(train_state.step)
    seconds = time.perf_counter() - started
    return {
        "backend": backend_name,
        "seed": seed,
        "grid_size": config.grid_size,
        "policy": config.policy_architecture,
        "precision": config.precision,
        "num_envs": config.num_envs,
        "timesteps": config.actual_timesteps,
        "compile_seconds": compile_seconds,
        "train_seconds": seconds,
        "steps_per_second": config.actual_timesteps / seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--backend", choices=("jaxarc", "arcle"), required=True)
    parser.add_argument("--precision", choices=PRECISIONS, default="float32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result = train(load_config(args.config, args.precision), args.backend, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
