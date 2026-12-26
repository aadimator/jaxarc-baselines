"""Exact match of finished runs, with a bootstrap over seeds and tasks.

    python -m jaxarc_baselines.scores results/ppo_miniarc/*

prints the mean over the given runs (one per seed) and its 95% interval.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RESAMPLES = 4000


def read_evaluations(run_dir: str | Path) -> list[dict]:
    """The evaluations of one run, in order."""
    paths = list(Path(run_dir).glob("held_out/*/*.jsonl"))
    if len(paths) != 1:
        raise ValueError(f"{run_dir} has {len(paths)} evaluation files, expected 1")
    path = paths[0]
    records = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in records if r["event"] == "evaluator"]


def final_scores(run_dirs: list[str | Path]) -> np.ndarray:
    """Exact match at the end of training, as a (seeds, tasks) array."""
    finals = [read_evaluations(d)[-1] for d in run_dirs]
    if len({(final["t"], final["eval_scenario"]) for final in finals}) > 1:
        raise ValueError("the runs differ in length or in evaluation tasks")
    return np.array([final["per_task"]["exact"] for final in finals], dtype=float)


def bootstrap_means(scores: np.ndarray) -> np.ndarray:
    """Means over resampled seeds and resampled tasks."""
    rng = np.random.default_rng(0)
    num_seeds, num_tasks = scores.shape
    means = np.empty(RESAMPLES)
    for i in range(RESAMPLES):
        seeds = rng.integers(0, num_seeds, num_seeds)
        tasks = rng.integers(0, num_tasks, num_tasks)
        means[i] = scores[seeds][:, tasks].mean()
    return means


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()

    scores = final_scores(args.runs)
    low, high = np.quantile(bootstrap_means(scores), [0.025, 0.975])
    print(f"{scores.mean():.3f} [{low:.3f}, {high:.3f}] over {len(scores)} seeds")


if __name__ == "__main__":
    main()
