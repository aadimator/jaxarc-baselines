from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from jaxarc_baselines import tuning

EXPERIMENTS = tuning.ROOT / "configs" / "experiment"


@pytest.mark.parametrize(
    "path", sorted(EXPERIMENTS.glob("*.yaml")), ids=lambda p: p.stem
)
def test_the_selected_settings_come_from_the_search(path):
    search, space = tuning.load_search(path.stem)
    selected = yaml.safe_load(path.read_text())["system"]

    sampled = [
        {key.removeprefix("system."): value for key, value in config.items()}
        for config in tuning.sample(space, search["seed"])
    ]

    assert selected in sampled


def test_stage_one_runs_half_of_the_full_schedule():
    for name in ("ppo_miniarc", "pqn_miniarc"):
        search, space = tuning.load_search(name)
        config = tuning.sample(space, search["seed"])[0]
        half = tuning.run_arguments(search, config, 1, "stage1", Path("run"))

        assert "arch.total_timesteps=400000000" in half
        assert "arch.num_evaluation=20" in half
        if name == "ppo_miniarc":
            assert "system.lr_schedule_timesteps=800000000" in half
        else:
            fraction = config["system.exploration_fraction"]
            assert f"system.exploration_fraction={2 * fraction:.6g}" in half


def test_ties_go_to_the_higher_training_success(tmp_path):
    runs = {0: (0.0, 5.0), 1: (0.0, 9.0), 2: (0.1, 1.0)}
    for i, (exact, train_success) in runs.items():
        path = (
            tmp_path
            / "stage1"
            / f"config{i}_seed1"
            / "held_out"
            / "ff_ppo"
            / "run.jsonl"
        )
        path.parent.mkdir(parents=True)
        record = {"event": "evaluator", "per_task": {"exact": [exact]}}
        path.write_text(json.dumps({**record, "train_success": train_success}) + "\n")

    seeds = range(1, 2)
    assert tuning.rank(tmp_path, "stage1", [0, 1, 2], seeds, 1) == [2, 1, 0]
    with pytest.raises(ValueError, match="1 of 20 evaluations"):
        tuning.rank(tmp_path, "stage1", [0, 1, 2], seeds, 20)
