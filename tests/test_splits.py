from __future__ import annotations

import yaml

from jaxarc_baselines.splits import SUBSETS, make_splits, task_title


def test_the_committed_splits_are_reproduced():
    splits = make_splits()

    assert len(splits) == 12
    for name, (_, ids) in splits.items():
        assert yaml.safe_load((SUBSETS / f"{name}.yaml").read_text())["task_ids"] == ids


def test_variants_of_a_task_share_a_title():
    assert task_title("Tetris_l6ab7fu64lvutswrtbk") == task_title(
        "Tetris_edit_l6ae0g871owxvc1baq3"
    )
    assert task_title("One_Color_Gravity_l6b") == task_title("One_Color_gravity_2_l6b")
    assert task_title("Tetris_l6a") != task_title("Tiling_l6a")
