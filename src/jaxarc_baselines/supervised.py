"""Supervised reference over JaxARC observations (strategy-v4 §18b #5).

Trains the exact shared SpatialTorso on answer-hidden observations using
per-cell cross-entropy over target cell colours and target grid mask, then
scores predictions with ``jaxarc.wrappers.eval_metrics.score_grid``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from hydra import compose, initialize_config_dir
from jaxarc.configs import JaxArcConfig
from jaxarc.registration import get_subset_task_ids
from jaxarc.registration.subset_loader import load_all_subsets_for_dataset
from jaxarc.stoix_adapter import make_jaxarc_env
from jaxarc.wrappers.eval_metrics import score_grid
from omegaconf import OmegaConf

from jaxarc_baselines import ablation
from jaxarc_baselines.spatial_network import (
    DTYPES,
    NORMS,
    NUM_COLOURS,
    PADDING_CATEGORY,
    SpatialTorso,
    colour_categories,
    global_pool,
)

REPO = Path(__file__).resolve().parents[2]


def default_spatial_torso() -> SpatialTorso:
    """The exact SpatialTorso configuration used in the PPO baselines."""
    return SpatialTorso(
        channels=64,
        num_blocks=2,
        global_every=1,
        colour_input="embed",
        embed_dim=8,
        dtype="bfloat16",
        norm="layer",
    )


def _grid_heads(features: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Predict per-cell colour logits and binary mask logits in float32."""
    features = features.astype(jnp.float32)
    colour_logits = nn.Conv(
        NUM_COLOURS, (1, 1), dtype=jnp.float32, name="colour_logits"
    )(features)
    mask_logits = nn.Conv(
        1, (1, 1), dtype=jnp.float32, name="mask_logits"
    )(features).squeeze(-1)
    return colour_logits, mask_logits


class SpatialGridPredictor(nn.Module):
    """Predicts per-cell ARC colours (0-9) and active-grid mask in float32."""

    torso: SpatialTorso = default_spatial_torso()

    @nn.compact
    def __call__(self, observation: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _grid_heads(self.torso(observation))


class SharedColourEmbedding(nn.Module):
    """One shared (11, embed_dim) colour table applied to any grid via one-hot matmul."""

    embed_dim: int
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, grid: jax.Array) -> jax.Array:
        categories = PADDING_CATEGORY + 1
        table = self.param(
            "embedding",
            nn.initializers.variance_scaling(1.0, "fan_in", "normal", out_axis=0),
            (categories, self.embed_dim),
        ).astype(self.dtype)
        one_hot = jax.nn.one_hot(colour_categories(grid), categories, dtype=self.dtype)
        return jnp.einsum("...k,ke->...e", one_hot, table)


class _SpatialBlockStack(nn.Module):
    """Residual 3x3 conv stack with pre-norm and global pool-and-broadcast."""

    channels: int
    num_blocks: int
    dtype: jnp.dtype
    norm: str

    @nn.compact
    def __call__(
        self, x: jax.Array, extra_context: jax.Array | None = None
    ) -> jax.Array:
        norm = (
            (lambda: nn.LayerNorm(dtype=self.dtype))
            if self.norm == "layer"
            else (lambda: lambda v: v)
        )
        conv = lambda: nn.Conv(self.channels, (3, 3), dtype=self.dtype)
        h = conv()(x)
        if extra_context is not None:
            h = h + extra_context
        for _ in range(self.num_blocks):
            y = conv()(nn.relu(norm()(h)))
            h = h + conv()(nn.relu(y))
            ctx = nn.Dense(self.channels, dtype=self.dtype)(global_pool(h))
            h = h + ctx[..., None, None, :]
        return nn.relu(norm()(h))


class PairEncoderGridPredictor(nn.Module):
    """Permutation-invariant pair encoder: shared per-pair conv + masked mean-pool."""

    channels: int = 64
    num_pair_blocks: int = 2
    num_query_blocks: int = 2
    embed_dim: int = 8
    dtype: str = "bfloat16"
    norm: str = "layer"

    @nn.compact
    def __call__(self, observation: jax.Array) -> tuple[jax.Array, jax.Array]:
        if self.dtype not in DTYPES:
            raise ValueError(
                f"Unknown dtype {self.dtype!r}; use one of {sorted(DTYPES)}"
            )
        if self.norm not in NORMS:
            raise ValueError(f"Unknown norm {self.norm!r}; use one of {list(NORMS)}")
        n_channels = observation.shape[-1]
        if n_channels < 4 or (n_channels - 2) % 2 != 0:
            raise ValueError(
                f"Expected observation with >=4 and even context channels, got {n_channels}"
            )
        dtype = DTYPES[self.dtype]
        num_slots = (n_channels - 2) // 2

        query = observation[..., 1]
        demos = observation[..., 2:].reshape(observation.shape[:-1] + (num_slots, 2))
        demos = jnp.moveaxis(demos, -2, -4)

        embed = SharedColourEmbedding(
            self.embed_dim, dtype=dtype, name="shared_colour_embedding"
        )
        query_emb = embed(query)
        pair_in = jnp.concatenate([embed(demos[..., 0]), embed(demos[..., 1])], axis=-1)
        pair_feat = _SpatialBlockStack(
            self.channels, self.num_pair_blocks, dtype, self.norm, name="pair_encoder"
        )(pair_in)

        pair_valid = jnp.any(demos[..., 0] >= 0, axis=(-2, -1))
        w = pair_valid.astype(dtype)[..., None, None, None]
        denom = jnp.maximum(jnp.sum(w, axis=-4), jnp.asarray(1.0, dtype=dtype))
        rule_map = jnp.sum(pair_feat * w, axis=-4) / denom
        rule_vec = nn.Dense(self.channels, dtype=dtype, name="rule_proj")(
            global_pool(rule_map)
        )

        query_in = jnp.concatenate([query_emb, rule_map], axis=-1)
        features = _SpatialBlockStack(
            self.channels, self.num_query_blocks, dtype, self.norm, name="query_decoder"
        )(query_in, extra_context=rule_vec[..., None, None, :])
        return _grid_heads(features)


@dataclass(frozen=True)
class SplitData:
    """Static dataset split of answer-hidden observations and target grids."""

    scenario: str
    episode_mode: int
    obs: np.ndarray
    target_grid: np.ndarray
    target_mask: np.ndarray
    task_idx: np.ndarray
    pair_idx: np.ndarray
    task_ids: tuple[str, ...]
    num_tasks: int


def extract_split_examples(
    scenario: str,
    episode_mode: int,
    *,
    drop_last_demo: bool = False,
    dataset: str = "mini_arc",
) -> SplitData:
    """Extract exact answer-hidden observations and targets via ``make_jaxarc_env``.

    In ``episode_mode=0`` (training pairs), ``ContextualObservationWrapper`` uses
    leave-one-out over each task's demo pairs. In ``episode_mode=1`` (held-out
    test pairs of a split), ``drop_last_demo=False`` keeps all ``k`` demos and
    ``drop_last_demo=True`` drops the last demo (``k - 1``) to match training
    context-slot occupancy.
    """
    if episode_mode not in (0, 1):
        raise ValueError(f"episode_mode must be 0 or 1, got {episode_mode}")
    if drop_last_demo and episode_mode == 0:
        raise ValueError("drop_last_demo is only valid when episode_mode=1")

    dataset_key, selector = (
        scenario.split("-", 1) if "-" in scenario else (scenario, "all")
    )
    load_all_subsets_for_dataset(dataset_key)

    overrides = [
        f"dataset={dataset}",
        f"env.scenario.name={scenario}",
        f"+env.eval_scenario={scenario}",
        f"+env.eval_episode_mode={episode_mode}",
        "env.observation_wrappers.answer_grid=false",
        "env.observation_wrappers.input_grid=true",
        "env.observation_wrappers.contextual=true",
    ]
    local_mini = REPO / "data" / "MiniARC"
    if dataset == "mini_arc" and local_mini.exists():
        overrides.append(f"dataset.dataset_path={local_mini}")

    with initialize_config_dir(str(REPO / "experiments" / "configs"), version_base="1.2"):
        config = compose("default_ppo_jaxarc", overrides=overrides)
    OmegaConf.set_struct(config, False)

    train_env, eval_env = make_jaxarc_env(config)
    env = train_env if episode_mode == 0 else eval_env
    params = env.unwrapped.params
    task_idx, pair_idx = params.all_pairs()

    if drop_last_demo:
        params = eqx.tree_at(
            lambda p: p.buffer.num_train_pairs,
            params,
            jnp.maximum(params.buffer.num_train_pairs - 1, 0),
        )

    keys = jax.random.split(jax.random.PRNGKey(0), int(task_idx.shape[0]))
    _, timesteps = jax.vmap(
        lambda k, t, p: env.reset(k, params.with_pair(t, p))
    )(keys, task_idx, pair_idx)

    if episode_mode == 0:
        target_grid = params.buffer.output_grids_examples[task_idx, pair_idx]
        target_mask = params.buffer.output_masks_examples[task_idx, pair_idx]
    else:
        target_grid = params.buffer.true_test_output_grids[task_idx, pair_idx]
        target_mask = params.buffer.true_test_output_masks[task_idx, pair_idx]

    raw_task_idx = np.asarray(task_idx, dtype=np.int32)
    unique_tasks, dense_task_idx = np.unique(raw_task_idx, return_inverse=True)
    all_ids = tuple(
        get_subset_task_ids(
            dataset_key, selector=selector, config=JaxArcConfig.from_hydra(config)
        )
    )
    task_ids = tuple(all_ids[int(t)] for t in unique_tasks)
    return SplitData(
        scenario=scenario,
        episode_mode=episode_mode,
        obs=np.asarray(timesteps.observation, dtype=np.float32),
        target_grid=np.asarray(target_grid, dtype=np.int32),
        target_mask=np.asarray(target_mask, dtype=bool),
        task_idx=dense_task_idx.astype(np.int32),
        pair_idx=np.asarray(pair_idx, dtype=np.int32),
        task_ids=task_ids,
        num_tasks=len(task_ids),
    )


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters for supervised training."""

    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 200
    eval_every: int = 10
    max_grad_norm: float = 1.0


@dataclass(frozen=True)
class SplitEval:
    """Aggregated evaluation metrics over one dataset split."""

    exact: float
    cell_accuracy: float
    loss: float
    cell_loss: float
    mask_loss: float
    per_task_exact: np.ndarray
    per_task_cell_accuracy: np.ndarray


def grid_cross_entropy_loss(
    colour_logits: jax.Array,
    mask_logits: jax.Array,
    target_grid: jax.Array,
    target_mask: jax.Array,
    sample_mask: jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Cross-entropy on target mask and active target cell colours.

    ``sample_mask`` (shape ``(batch,)``) optionally masks padded examples in a
    minibatch so every real example contributes equally.
    """
    if sample_mask is None:
        valid_cells = jnp.ones_like(target_mask, dtype=jnp.bool_)
    else:
        valid_cells = jnp.broadcast_to(
            sample_mask.astype(jnp.bool_)[:, None, None], target_mask.shape
        )

    valid_f = valid_cells.astype(jnp.float32)
    mask_bce = optax.sigmoid_binary_cross_entropy(
        mask_logits, target_mask.astype(jnp.float32)
    )
    mask_loss = jnp.sum(jnp.where(valid_cells, mask_bce, 0.0)) / jnp.maximum(
        jnp.sum(valid_f), 1.0
    )

    active = target_mask & valid_cells
    safe_targets = jnp.where(active, jnp.clip(target_grid, 0, NUM_COLOURS - 1), 0)
    cell_ce = optax.softmax_cross_entropy_with_integer_labels(
        colour_logits, safe_targets
    )
    cell_loss = jnp.sum(jnp.where(active, cell_ce, 0.0)) / jnp.maximum(
        jnp.sum(active.astype(jnp.float32)), 1.0
    )

    total_loss = cell_loss + mask_loss
    return total_loss, {
        "loss": total_loss,
        "cell_loss": cell_loss,
        "mask_loss": mask_loss,
    }


def predict_grids(
    colour_logits: jax.Array, mask_logits: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Decode predicted ``(grid, mask)`` arrays compatible with ``score_grid``."""
    pred_mask = mask_logits > 0.0
    pred_colours = jnp.argmax(colour_logits, axis=-1).astype(jnp.int32)
    pred_grid = jnp.where(pred_mask, pred_colours, -1)
    return pred_grid, pred_mask


@lru_cache(maxsize=16)
def _make_eval_fn(model: nn.Module) -> Callable[..., tuple[Any, ...]]:
    @jax.jit
    def _eval(
        params: Any, obs: jax.Array, target_grid: jax.Array, target_mask: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        colour_logits, mask_logits = model.apply(params, obs)
        _, info = grid_cross_entropy_loss(
            colour_logits, mask_logits, target_grid, target_mask
        )
        pred_grid, pred_mask = predict_grids(colour_logits, mask_logits)
        exact, cell_acc = jax.vmap(score_grid)(
            pred_grid, pred_mask, target_grid, target_mask
        )
        return (
            exact,
            cell_acc,
            info["loss"],
            info["cell_loss"],
            info["mask_loss"],
        )

    return _eval


def evaluate_split(model: nn.Module, params: Any, split: SplitData) -> SplitEval:
    """Score ``params`` on every pair of ``split`` using ``score_grid``."""
    eval_fn = _make_eval_fn(model)
    exact, cell_acc, loss, cell_loss, mask_loss = eval_fn(
        params,
        jnp.asarray(split.obs, dtype=jnp.float32),
        jnp.asarray(split.target_grid, dtype=jnp.int32),
        jnp.asarray(split.target_mask, dtype=bool),
    )
    exact_np = np.asarray(exact, dtype=np.float64)
    cell_np = np.asarray(cell_acc, dtype=np.float64)
    counts = np.bincount(split.task_idx, minlength=split.num_tasks)
    if np.any(counts == 0):
        raise ValueError(f"Split {split.scenario!r} has tasks with zero pairs")
    per_task_exact = (
        np.bincount(split.task_idx, weights=exact_np, minlength=split.num_tasks) / counts
    )
    per_task_cell = (
        np.bincount(split.task_idx, weights=cell_np, minlength=split.num_tasks) / counts
    )
    return SplitEval(
        exact=float(per_task_exact.mean()),
        cell_accuracy=float(per_task_cell.mean()),
        loss=float(loss),
        cell_loss=float(cell_loss),
        mask_loss=float(mask_loss),
        per_task_exact=per_task_exact,
        per_task_cell_accuracy=per_task_cell,
    )


def _make_optimizer(
    max_grad_norm: float, lr: float = 1e-3, weight_decay: float = 0.0
) -> optax.GradientTransformation:
    return optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.inject_hyperparams(optax.adamw)(
            learning_rate=jnp.asarray(lr, dtype=jnp.float32),
            weight_decay=jnp.asarray(weight_decay, dtype=jnp.float32),
            eps=1e-5,
        ),
    )


@lru_cache(maxsize=64)
def _make_epoch_runner(
    model: nn.Module,
    max_grad_norm: float,
    batch_size: int,
    n_examples: int,
) -> Callable[..., tuple[Any, Any, jax.Array]]:
    tx = _make_optimizer(max_grad_norm)
    n_batches = (n_examples + batch_size - 1) // batch_size
    padded_size = n_batches * batch_size
    pad_len = padded_size - n_examples

    @jax.jit
    def _run_epochs(
        params: Any,
        opt_state: Any,
        epoch_keys: jax.Array,
        obs: jax.Array,
        target_grid: jax.Array,
        target_mask: jax.Array,
    ) -> tuple[Any, Any, jax.Array]:
        def _epoch(
            carry: tuple[Any, Any], key: jax.Array
        ) -> tuple[tuple[Any, Any], jax.Array]:
            p, st = carry
            perm = jax.random.permutation(key, n_examples)
            if pad_len > 0:
                idx = jnp.concatenate([perm, jnp.zeros((pad_len,), dtype=jnp.int32)])
                valid = jnp.concatenate(
                    [jnp.ones((n_examples,), dtype=bool), jnp.zeros((pad_len,), dtype=bool)]
                )
            else:
                idx = perm
                valid = jnp.ones((n_examples,), dtype=bool)

            batch_idx = idx.reshape(n_batches, batch_size)
            batch_valid = valid.reshape(n_batches, batch_size)

            def _batch_step(
                inner_carry: tuple[Any, Any], batch: tuple[jax.Array, jax.Array]
            ) -> tuple[tuple[Any, Any], tuple[jax.Array, jax.Array]]:
                bp, bst = inner_carry
                b_idx, b_valid = batch
                b_obs = obs[b_idx]
                b_grid = target_grid[b_idx]
                b_mask = target_mask[b_idx]

                def _loss_fn(weights: Any) -> jax.Array:
                    cl, ml = model.apply(weights, b_obs)
                    loss, _ = grid_cross_entropy_loss(
                        cl, ml, b_grid, b_mask, sample_mask=b_valid
                    )
                    return loss

                loss_val, grads = jax.value_and_grad(_loss_fn)(bp)
                updates, new_bst = tx.update(grads, bst, bp)
                new_bp = optax.apply_updates(bp, updates)
                weight = b_valid.astype(jnp.float32).sum()
                return (new_bp, new_bst), (loss_val * weight, weight)

            (p, st), (weighted_losses, weights) = jax.lax.scan(
                _batch_step, (p, st), (batch_idx, batch_valid)
            )
            mean_loss = weighted_losses.sum() / jnp.maximum(weights.sum(), 1.0)
            return (p, st), mean_loss

        (params, opt_state), epoch_losses = jax.lax.scan(
            _epoch, (params, opt_state), epoch_keys
        )
        return params, opt_state, epoch_losses[-1]

    return _run_epochs


def train_seed(
    model: nn.Module,
    train_data: SplitData,
    config: TrainConfig,
    seed: int,
    eval_splits: Mapping[str, SplitData] | None = None,
) -> tuple[Any, list[dict[str, Any]]]:
    """Train one seed for ``config.epochs``, evaluating every ``config.eval_every`` epochs."""
    if config.epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {config.epochs}")
    if config.eval_every < 1:
        raise ValueError(f"eval_every must be >= 1, got {config.eval_every}")

    key = jax.random.PRNGKey(seed)
    init_key, train_key = jax.random.split(key)
    obs_arr = jnp.asarray(train_data.obs, dtype=jnp.float32)
    grid_arr = jnp.asarray(train_data.target_grid, dtype=jnp.int32)
    mask_arr = jnp.asarray(train_data.target_mask, dtype=bool)

    params = model.init(init_key, obs_arr[:1])
    opt_state = _make_optimizer(
        config.max_grad_norm, config.lr, config.weight_decay
    ).init(params)
    runner = _make_epoch_runner(
        model,
        config.max_grad_norm,
        config.batch_size,
        int(obs_arr.shape[0]),
    )

    checkpoints = list(range(config.eval_every, config.epochs + 1, config.eval_every))
    if not checkpoints or checkpoints[-1] != config.epochs:
        checkpoints.append(config.epochs)

    epoch_keys = jax.random.split(train_key, config.epochs)
    history: list[dict[str, Any]] = []
    start_epoch = 0
    for end_epoch in checkpoints:
        params, opt_state, train_loss = runner(
            params,
            opt_state,
            epoch_keys[start_epoch:end_epoch],
            obs_arr,
            grid_arr,
            mask_arr,
        )
        evals = {
            name: evaluate_split(model, params, split)
            for name, split in (eval_splits or {}).items()
        }
        history.append(
            {
                "epoch": end_epoch,
                "train_loss": float(train_loss),
                "evals": evals,
            }
        )
        start_epoch = end_epoch
    return params, history


def bootstrap_mean_ci(
    scores: np.ndarray, reps: int = 4000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Mean and two-level bootstrap percentile CI over a ``(seeds, tasks)`` matrix."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D (seeds, tasks) array, got shape {arr.shape}")
    rng = np.random.default_rng(seed)
    n_seeds, n_tasks = arr.shape
    boots = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        s_idx = rng.integers(0, n_seeds, size=n_seeds)
        t_idx = rng.integers(0, n_tasks, size=n_tasks)
        boots[i] = arr[s_idx][:, t_idx].mean()
    lo, hi = np.quantile(boots, [alpha / 2, 1.0 - alpha / 2])
    return float(arr.mean()), float(lo), float(hi)


def select_config(
    model: nn.Module,
    train_data: SplitData,
    dev_data: SplitData,
    configs: Sequence[TrainConfig],
    dev_seeds: Sequence[int],
) -> tuple[TrainConfig, list[dict[str, Any]]]:
    """Select ``(config, epoch)`` on ``dev_data`` by dev exact, cell accuracy, and dev loss."""
    if not configs:
        raise ValueError("configs must be non-empty")
    if not dev_seeds:
        raise ValueError("dev_seeds must be non-empty")

    leaderboard: list[dict[str, Any]] = []
    for idx, cfg in enumerate(configs):
        by_epoch: dict[int, list[tuple[float, SplitEval]]] = {}
        for seed in dev_seeds:
            _, history = train_seed(model, train_data, cfg, seed, eval_splits={"dev": dev_data})
            for entry in history:
                by_epoch.setdefault(entry["epoch"], []).append(
                    (entry["train_loss"], entry["evals"]["dev"])
                )
        for epoch, items in sorted(by_epoch.items()):
            train_losses = [tl for tl, _ in items]
            evals = [ev for _, ev in items]
            leaderboard.append(
                {
                    "config_idx": idx,
                    "config": asdict(cfg),
                    "epoch": epoch,
                    "dev_exact": float(np.mean([e.exact for e in evals])),
                    "dev_cell": float(np.mean([e.cell_accuracy for e in evals])),
                    "dev_loss": float(np.mean([e.loss for e in evals])),
                    "train_loss": float(np.mean(train_losses)),
                }
            )

    leaderboard.sort(
        key=lambda r: (
            round(r["dev_exact"], 12),
            round(r["dev_cell"], 12),
            -r["dev_loss"],
            -r["epoch"],
            -r["config_idx"],
        ),
        reverse=True,
    )
    best = leaderboard[0]
    selected = replace(configs[best["config_idx"]], epochs=best["epoch"])
    return selected, leaderboard


def evaluate_seeds(
    model: nn.Module,
    train_data: SplitData,
    config: TrainConfig,
    seeds: Sequence[int],
    eval_splits: Mapping[str, SplitData],
    *,
    bootstrap_reps: int = 4000,
    bootstrap_seed: int = 0,
) -> dict[str, Any]:
    """Train ``seeds`` with ``config`` and score each split with two-level bootstrap CIs."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    eval_cfg = replace(config, eval_every=config.epochs)
    collected: dict[str, list[SplitEval]] = {name: [] for name in eval_splits}
    train_losses: list[float] = []

    for seed in seeds:
        _, history = train_seed(model, train_data, eval_cfg, seed, eval_splits=eval_splits)
        final = history[-1]
        train_losses.append(final["train_loss"])
        for name in eval_splits:
            collected[name].append(final["evals"][name])

    report: dict[str, Any] = {
        "config": asdict(config),
        "seeds": list(seeds),
        "train_loss_mean": float(np.mean(train_losses)),
    }
    for name, evals in collected.items():
        exact_mat = np.stack([ev.per_task_exact for ev in evals])
        cell_mat = np.stack([ev.per_task_cell_accuracy for ev in evals])
        exact_mean, exact_lo, exact_hi = bootstrap_mean_ci(
            exact_mat, reps=bootstrap_reps, seed=bootstrap_seed
        )
        cell_mean, cell_lo, cell_hi = bootstrap_mean_ci(
            cell_mat, reps=bootstrap_reps, seed=bootstrap_seed
        )
        iqm_val = ablation.iqm(exact_mat)
        iqm_lo, iqm_hi = (
            ablation.bootstrap_ci(exact_mat, reps=bootstrap_reps, seed=bootstrap_seed)
            if exact_mat.shape[0] > 1
            else (iqm_val, iqm_val)
        )
        report[name] = {
            "exact_mean": exact_mean,
            "exact_ci": [exact_lo, exact_hi],
            "iqm": iqm_val,
            "iqm_ci": [iqm_lo, iqm_hi],
            "cell_mean": cell_mean,
            "cell_ci": [cell_lo, cell_hi],
            "loss_mean": float(np.mean([ev.loss for ev in evals])),
            "per_seed_exact": [float(v) for v in exact_mat.mean(axis=1)],
            "per_seed_cell": [float(v) for v in cell_mat.mean(axis=1)],
            "per_task_mean_exact": [float(v) for v in exact_mat.mean(axis=0)],
            "scores_shape": list(exact_mat.shape),
        }
    return report
