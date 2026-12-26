"""Configuration for the matched PPO benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

PRECISIONS = ("float32", "bfloat16")


@dataclass(frozen=True)
class RewardConfig:
    """Reward shared by the JaxARC and ARCLE backends."""

    step_penalty: float = -0.005
    similarity_weight: float = 1.0
    success_bonus: float = 10.0
    failed_submit_penalty: float = -1.0


@dataclass(frozen=True)
class BenchmarkConfig:
    """Complete matched PPO run configuration."""

    dataset: str
    task_ids: tuple[str, ...]
    grid_size: int
    context_pairs: int
    max_episode_steps: int
    policy_architecture: str
    num_envs: int
    rollout_length: int
    total_timesteps: int
    learning_rate: float
    gamma: float
    gae_lambda: float
    clip_epsilon: float
    value_coefficient: float
    entropy_coefficient: float
    max_grad_norm: float
    epochs: int
    num_minibatches: int
    log_interval_updates: int
    reward: RewardConfig = field(default_factory=RewardConfig)
    precision: str = "float32"  # compute dtype of the shared policy

    @property
    def observation_channels(self) -> int:
        """Working, answer, input, then five input-output context pairs."""
        return 3 + 2 * self.context_pairs

    @property
    def steps_per_update(self) -> int:
        return self.num_envs * self.rollout_length

    @property
    def num_updates(self) -> int:
        return self.total_timesteps // self.steps_per_update

    @property
    def actual_timesteps(self) -> int:
        return self.num_updates * self.steps_per_update

    @property
    def minibatch_size(self) -> int:
        return self.steps_per_update // self.num_minibatches

    def validate(self) -> None:
        """Reject configurations that would invalidate or break the benchmark."""
        if not self.task_ids:
            raise ValueError("task_ids must not be empty")
        if self.grid_size < 1:
            raise ValueError("grid_size must be positive")
        if self.policy_architecture not in {"factorized", "spatial"}:
            raise ValueError("policy_architecture must be 'factorized' or 'spatial'")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        if self.observation_channels != 13:
            raise ValueError(
                "The matched PPO benchmark requires 13 channels. Set context_pairs to 5."
            )
        if self.num_envs < 1 or self.rollout_length < 1:
            raise ValueError("num_envs and rollout_length must be positive")
        if self.num_updates < 1:
            raise ValueError("total_timesteps is smaller than one rollout")
        batch_size = self.steps_per_update
        if batch_size % self.num_minibatches:
            raise ValueError(
                "num_envs * rollout_length must be divisible by num_minibatches"
            )


def load_config(path: Path, precision: str = "float32") -> BenchmarkConfig:
    """Load a YAML benchmark configuration."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["task_ids"] = tuple(raw["task_ids"])
    config = BenchmarkConfig(
        reward=RewardConfig(**raw.pop("reward")), precision=precision, **raw
    )
    config.validate()
    return config
