"""Tests for the supervised SpatialTorso reference on MiniARC (strategy-v4 §18b #5)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxarc.wrappers.eval_metrics import score_grid

from jaxarc_baselines.spatial_network import SpatialTorso
from jaxarc_baselines.supervised import (
    PairEncoderGridPredictor,
    SpatialGridPredictor,
    SplitData,
    TrainConfig,
    bootstrap_mean_ci,
    evaluate_seeds,
    evaluate_split,
    extract_split_examples,
    grid_cross_entropy_loss,
    predict_grids,
    select_config,
    train_seed,
)


def test_predictor_matches_exact_spatial_torso_and_outputs_float32_logits():
    predictor = SpatialGridPredictor()
    assert predictor.torso == SpatialTorso(
        channels=64,
        num_blocks=2,
        global_every=1,
        colour_input="embed",
        embed_dim=8,
        dtype="bfloat16",
        norm="layer",
    )

    obs = jax.random.randint(jax.random.PRNGKey(0), (4, 5, 5, 12), -1, 10).astype(
        jnp.float32
    )
    params = predictor.init(jax.random.PRNGKey(1), obs)
    colour_logits, mask_logits = predictor.apply(params, obs)

    assert colour_logits.shape == (4, 5, 5, 10)
    assert mask_logits.shape == (4, 5, 5)
    assert colour_logits.dtype == jnp.float32
    assert mask_logits.dtype == jnp.float32


def test_loss_ignores_masked_padding_and_predict_grids_scores_exact():
    target_grid = jnp.full((2, 5, 5), -1, dtype=jnp.int32)
    target_mask = jnp.zeros((2, 5, 5), dtype=bool)
    target_mask = target_mask.at[:, :3, :4].set(True)
    target_grid = target_grid.at[:, :3, :4].set(7)

    # Construct logits that predict colour 7 inside [:3, :4] and mask True only there.
    colour_logits = jnp.zeros((2, 5, 5, 10), dtype=jnp.float32)
    colour_logits = colour_logits.at[:, :3, :4, 7].set(20.0)
    mask_logits = jnp.where(target_mask, 20.0, -20.0)

    loss, info = grid_cross_entropy_loss(colour_logits, mask_logits, target_grid, target_mask)
    assert np.isfinite(float(loss))
    assert float(loss) < 1e-4
    assert float(info["cell_loss"]) < 1e-4
    assert float(info["mask_loss"]) < 1e-4

    pred_grid, pred_mask = predict_grids(colour_logits, mask_logits)
    assert pred_grid.dtype == jnp.int32
    assert pred_mask.dtype == jnp.bool_

    exact, acc = jax.vmap(score_grid)(pred_grid, pred_mask, target_grid, target_mask)
    assert bool(exact.all())
    assert float(acc.mean()) == pytest.approx(1.0)

    # Wrong mask gives zero exact and zero cell accuracy under score_grid.
    bad_mask_logits = jnp.ones((2, 5, 5), dtype=jnp.float32) * 20.0
    bad_grid, bad_mask = predict_grids(colour_logits, bad_mask_logits)
    bad_exact, bad_acc = jax.vmap(score_grid)(bad_grid, bad_mask, target_grid, target_mask)
    assert not bool(bad_exact.any())
    assert float(bad_acc.mean()) == pytest.approx(0.0)


def _synthetic_split(seed: int = 0, pairs_per_task: int = 2) -> SplitData:
    rng = np.random.default_rng(seed)
    n_tasks = 4
    n = n_tasks * pairs_per_task
    obs = np.full((n, 5, 5, 12), -1.0, dtype=np.float32)
    target_grid = np.full((n, 5, 5), -1, dtype=np.int32)
    target_mask = np.zeros((n, 5, 5), dtype=bool)
    task_idx = np.repeat(np.arange(n_tasks, dtype=np.int32), pairs_per_task)
    pair_idx = np.tile(np.arange(pairs_per_task, dtype=np.int32), n_tasks)

    for i in range(n):
        inp = rng.integers(0, 5, size=(5, 5), dtype=np.int32)
        obs[i, :, :, 0] = inp
        obs[i, :, :, 1] = inp
        is_small = (i % 2) == 0
        # Put shape signal in context channel 2 so the network can predict the mask.
        obs[i, :, :, 2] = 1.0 if is_small else 0.0
        if is_small:
            target_mask[i, :3, :4] = True
            target_grid[i, :3, :4] = (inp[:3, :4] + 1) % 10
        else:
            target_mask[i, :, :] = True
            target_grid[i, :, :] = (inp + 1) % 10

    return SplitData(
        scenario="synthetic",
        episode_mode=0,
        obs=obs,
        target_grid=target_grid,
        target_mask=target_mask,
        task_idx=task_idx,
        pair_idx=pair_idx,
        task_ids=tuple(f"task_{t}" for t in range(n_tasks)),
        num_tasks=n_tasks,
    )


def test_train_seed_learns_colours_and_masks_and_is_deterministic():
    split = _synthetic_split(seed=7)
    model = SpatialGridPredictor()
    cfg = TrainConfig(lr=3e-3, weight_decay=0.0, batch_size=4, epochs=80, eval_every=40)

    params_a, history_a = train_seed(model, split, cfg, seed=11, eval_splits={"train": split})
    params_b, history_b = train_seed(model, split, cfg, seed=11, eval_splits={"train": split})

    assert [h["epoch"] for h in history_a] == [40, 80]
    eval_final = history_a[-1]["evals"]["train"]
    assert eval_final.exact == pytest.approx(1.0)
    assert eval_final.cell_accuracy == pytest.approx(1.0)
    assert eval_final.per_task_exact.shape == (4,)
    assert np.allclose(eval_final.per_task_exact, 1.0)
    assert history_a[-1]["train_loss"] < history_a[0]["train_loss"] or history_a[-1]["train_loss"] < 0.01

    # Re-evaluating directly matches history and second run with same seed matches identically.
    direct = evaluate_split(model, params_a, split)
    assert direct.exact == pytest.approx(eval_final.exact)
    for leaf_a, leaf_b in zip(jax.tree.leaves(params_a), jax.tree.leaves(params_b)):
        np.testing.assert_array_equal(np.asarray(leaf_a), np.asarray(leaf_b))
    assert history_a[-1]["train_loss"] == pytest.approx(history_b[-1]["train_loss"])


def _load_task_json(task_id: str) -> dict:
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "data" / "MiniARC" / "data" / "MiniARC"
    return json.loads((root / f"{task_id}.json").read_text())


def test_extract_split_examples_leave_one_out_and_k_vs_k_minus_1():
    train = extract_split_examples("Mini-split_train", episode_mode=0)
    assert train.obs.shape == (308, 5, 5, 12)
    assert train.obs.dtype == np.float32
    assert train.target_grid.shape == (308, 5, 5)
    assert train.target_mask.shape == (308, 5, 5)
    assert train.num_tasks == 89
    assert len(train.task_ids) == 89
    np.testing.assert_array_equal(train.obs[..., 0], train.obs[..., 1])

    # Check leave-one-out context slots against raw task JSON for a task with k <= 5 and k > 5.
    counts = np.bincount(train.task_idx, minlength=train.num_tasks)
    small_task = int(np.where(counts == 3)[0][0])
    large_task = int(np.where(counts >= 6)[0][0])
    for task_i in (small_task, large_task):
        raw = _load_task_json(train.task_ids[task_i])
        k = len(raw["train"])
        rows = np.where(train.task_idx == task_i)[0]
        assert len(rows) == k
        for r in rows:
            p = int(train.pair_idx[r])
            np.testing.assert_array_equal(train.obs[r, :, :, 0], raw["train"][p]["input"])
            np.testing.assert_array_equal(train.target_grid[r], raw["train"][p]["output"])
            other = [j for j in range(k) if j != p]
            for slot in range(5):
                in_ch, out_ch = 2 + 2 * slot, 3 + 2 * slot
                if slot < len(other):
                    src = other[slot]
                    np.testing.assert_array_equal(train.obs[r, :, :, in_ch], raw["train"][src]["input"])
                    np.testing.assert_array_equal(train.obs[r, :, :, out_ch], raw["train"][src]["output"])
                else:
                    np.testing.assert_array_equal(train.obs[r, :, :, in_ch], -1.0)
                    np.testing.assert_array_equal(train.obs[r, :, :, out_ch], -1.0)

    # G-in (Mini-split_train test pairs) under k demos and k - 1 demos.
    gin_k = extract_split_examples("Mini-split_train", episode_mode=1, drop_last_demo=False)
    gin_k1 = extract_split_examples("Mini-split_train", episode_mode=1, drop_last_demo=True)
    assert gin_k.obs.shape == (89, 5, 5, 12)
    assert gin_k1.obs.shape == (89, 5, 5, 12)
    np.testing.assert_array_equal(gin_k.obs[..., 0], gin_k.obs[..., 1])
    np.testing.assert_array_equal(gin_k1.obs[..., 0], gin_k1.obs[..., 1])

    # On a k=3 task, k fills slots 0..2; k-1 fills slots 0..1 and pads slot 2 with -1.
    raw_small = _load_task_json(gin_k.task_ids[small_task])
    np.testing.assert_array_equal(gin_k.obs[small_task, :, :, 0], raw_small["test"][0]["input"])
    np.testing.assert_array_equal(gin_k.target_grid[small_task], raw_small["test"][0]["output"])
    for slot in range(5):
        in_ch, out_ch = 2 + 2 * slot, 3 + 2 * slot
        if slot < 3:
            np.testing.assert_array_equal(gin_k.obs[small_task, :, :, in_ch], raw_small["train"][slot]["input"])
        else:
            np.testing.assert_array_equal(gin_k.obs[small_task, :, :, in_ch], -1.0)
        if slot < 2:
            np.testing.assert_array_equal(gin_k1.obs[small_task, :, :, in_ch], raw_small["train"][slot]["input"])
            np.testing.assert_array_equal(gin_k1.obs[small_task, :, :, out_ch], raw_small["train"][slot]["output"])
        else:
            np.testing.assert_array_equal(gin_k1.obs[small_task, :, :, in_ch], -1.0)
            np.testing.assert_array_equal(gin_k1.obs[small_task, :, :, out_ch], -1.0)

    # On a k>=6 task, slots 0..4 stay filled with demos 0..4 even after dropping demo k-1.
    np.testing.assert_array_equal(gin_k.obs[large_task], gin_k1.obs[large_task])

    # G-out (Mini-split_test) under k and k - 1 demos.
    gout_k = extract_split_examples("Mini-split_test", episode_mode=1, drop_last_demo=False)
    gout_k1 = extract_split_examples("Mini-split_test", episode_mode=1, drop_last_demo=True)
    assert gout_k.obs.shape == (30, 5, 5, 12)
    assert gout_k1.obs.shape == (30, 5, 5, 12)
    assert gout_k.num_tasks == 30

    with pytest.raises(ValueError, match="drop_last_demo"):
        extract_split_examples("Mini-split_train", episode_mode=0, drop_last_demo=True)


def test_bootstrap_mean_ci_brackets_mean_and_is_seeded():
    rng = np.random.default_rng(42)
    scores = rng.uniform(0.0, 1.0, size=(5, 20))
    mean, lo, hi = bootstrap_mean_ci(scores, reps=500, seed=3)
    assert mean == pytest.approx(float(scores.mean()))
    assert 0.0 <= lo <= mean <= hi <= 1.0
    assert (mean, lo, hi) == bootstrap_mean_ci(scores, reps=500, seed=3)

    const = np.full((4, 10), 0.25)
    assert bootstrap_mean_ci(const, reps=100) == pytest.approx((0.25, 0.25, 0.25))


def test_select_config_and_evaluate_seeds_end_to_end():
    train = _synthetic_split(seed=1, pairs_per_task=8)
    dev = _synthetic_split(seed=2, pairs_per_task=4)
    model = SpatialGridPredictor()

    bad = TrainConfig(lr=1e-7, weight_decay=0.0, batch_size=8, epochs=40, eval_every=20)
    good = TrainConfig(lr=3e-3, weight_decay=0.0, batch_size=8, epochs=80, eval_every=40)

    selected, leaderboard = select_config(model, train, dev, [bad, good], dev_seeds=(1, 2))
    assert selected.lr == pytest.approx(3e-3)
    assert selected.epochs in (40, 80)
    assert leaderboard[0]["dev_exact"] >= leaderboard[-1]["dev_exact"]

    report = evaluate_seeds(
        model,
        train,
        selected,
        seeds=(10, 11),
        eval_splits={"dev": dev},
        bootstrap_reps=200,
    )
    assert report["dev"]["exact_mean"] == pytest.approx(1.0)
    assert report["dev"]["exact_ci"] == pytest.approx([1.0, 1.0])
    assert len(report["dev"]["per_seed_exact"]) == 2
    assert report["dev"]["scores_shape"] == [2, 4]


def test_pair_encoder_is_permutation_and_empty_slot_invariant():
    obs = np.full((2, 5, 5, 12), -1.0, dtype=np.float32)
    rng = np.random.default_rng(123)
    obs[:, :, :, 0] = rng.integers(0, 10, size=(2, 5, 5))
    obs[:, :, :, 1] = obs[:, :, :, 0]
    # Populate 3 valid demo slots (0, 1, 2) and keep slots 3, 4 as -1 padding.
    obs[:, :, :, 2:8] = rng.integers(0, 10, size=(2, 5, 5, 6))

    perm_order = [2, 4, 0, 3, 1]
    perm_obs = obs.copy()
    for dst_slot, src_slot in enumerate(perm_order):
        perm_obs[:, :, :, 2 + 2 * dst_slot : 4 + 2 * dst_slot] = obs[
            :, :, :, 2 + 2 * src_slot : 4 + 2 * src_slot
        ]

    model_f32 = PairEncoderGridPredictor(dtype="float32")
    params_f32 = model_f32.init(jax.random.PRNGKey(0), jnp.asarray(obs))
    cl_a, ml_a = model_f32.apply(params_f32, jnp.asarray(obs))
    cl_b, ml_b = model_f32.apply(params_f32, jnp.asarray(perm_obs))
    np.testing.assert_allclose(np.asarray(cl_a), np.asarray(cl_b), atol=1e-5)
    np.testing.assert_allclose(np.asarray(ml_a), np.asarray(ml_b), atol=1e-5)

    # Default bfloat16 model handles both normal and all-empty context slots cleanly.
    model_bf16 = PairEncoderGridPredictor()
    params_bf16 = model_bf16.init(jax.random.PRNGKey(1), jnp.asarray(obs))
    empty_obs = obs.copy()
    empty_obs[:, :, :, 2:] = -1.0
    cl_e, ml_e = model_bf16.apply(params_bf16, jnp.asarray(empty_obs))
    assert cl_e.shape == (2, 5, 5, 10) and cl_e.dtype == jnp.float32
    assert ml_e.shape == (2, 5, 5) and ml_e.dtype == jnp.float32
    assert bool(jnp.isfinite(cl_e).all() and jnp.isfinite(ml_e).all())


def test_pair_encoder_learns_synthetic_task_to_exact_match():
    split = _synthetic_split(seed=7)
    model = PairEncoderGridPredictor()
    cfg = TrainConfig(lr=3e-3, weight_decay=0.0, batch_size=4, epochs=80, eval_every=40)

    _, history = train_seed(model, split, cfg, seed=11, eval_splits={"train": split})
    assert history[-1]["evals"]["train"].exact == pytest.approx(1.0)
