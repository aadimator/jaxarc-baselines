from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxarc_baselines.spatial_network import (
    SpatialPolicyHead,
    SpatialTorso,
    SpatialValueHead,
)

OPERATIONS = [*range(10), 33, 34]  # fills, Resize, Submit
KEY = jax.random.PRNGKey(0)


def policy_head(size, **kwargs):
    return SpatialPolicyHead(
        action_dim=11 * size * size + 1, allowed_operations=OPERATIONS, **kwargs
    )


def test_the_same_parameters_work_on_every_canvas():
    small, large = jnp.zeros((1, 5, 5, 13)), jnp.zeros((1, 30, 30, 13))
    torso = SpatialTorso()
    params = torso.init(KEY, small)
    head_params = policy_head(5).init(KEY, torso.apply(params, small))

    logits = policy_head(30).apply(head_params, torso.apply(params, large)).logits

    assert logits.shape == (1, 9901)


def test_cell_logits_are_ordered_by_operation_then_cell():
    features = jnp.zeros((1, 5, 5, 4)).at[0, 2, 3].set(1.0)
    head = policy_head(5)
    params = head.init(KEY, features)

    cells = np.asarray(head.apply(params, features).logits)[0, :-1].reshape(11, 5, 5)

    changed = cells != cells[:, :1, :1]
    assert np.array_equal(np.argwhere(changed.all(axis=0)), [[2, 3]])
    assert changed.sum() == 11


def test_mask_removes_only_fills_outside_the_grid():
    features = jax.random.normal(KEY, (1, 5, 5, 4))
    observation = jnp.full((1, 5, 5, 13), -1).at[:, :3, :2].set(0)
    active = observation[..., 0] >= 0
    head = policy_head(5, mask_out_of_grid_fills=True)
    params = head.init(KEY, features, observation)

    logits = np.asarray(head.apply(params, features, observation).logits)[0]
    masked = logits[:-1].reshape(11, 5, 5) < -1e8

    assert np.array_equal(
        masked[:10], np.broadcast_to(~np.asarray(active[0]), (10, 5, 5))
    )
    assert not masked[10].any()  # Resize
    assert logits[-1] > -1e8  # Submit


@pytest.mark.parametrize("seed", range(3))
def test_starting_values(seed):
    key = jax.random.PRNGKey(seed)
    features = jax.random.normal(key, (1, 5, 5, 64))

    logits, _ = policy_head(5, submit_bias=1.0).init_with_output(key, features)
    value, _ = SpatialValueHead(bias_init=-0.5).init_with_output(key, features)

    assert float(logits.logits[0, -1]) == pytest.approx(1.0, abs=0.2)
    assert float(value[0]) == pytest.approx(-0.5, abs=0.2)
