"""Two-stage random search over the spaces in configs/tuning.yaml.

Stage 1 trains 32 sampled configurations for half of the budget on 3 seeds, with the
schedules of a full run. Stage 2 trains the best 4 for the full budget on 5 new seeds.
Configurations are ranked by exact match on the validation tasks at the end of
training, averaged over tasks and seeds, and ties are broken by training success.

    python -m jaxarc_baselines.tuning stage1 ppo_miniarc
    python -m jaxarc_baselines.tuning stage2 ppo_miniarc
    python -m jaxarc_baselines.tuning select ppo_miniarc

The first two commands write one line of run_experiment.py arguments per run to
results/tuning/<search>/<stage>.txt. The last prints the selected configuration.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from jaxarc_baselines.scores import read_evaluations

ROOT = Path(__file__).resolve().parents[2]
NUM_CONFIGS, TOP_K = 32, 4
STAGE1_SEEDS, STAGE2_SEEDS = range(1, 4), range(101, 106)


def load_search(name: str) -> tuple[dict, dict]:
    """A search and its space from configs/tuning.yaml."""
    config = yaml.safe_load((ROOT / "configs" / "tuning.yaml").read_text())
    search = config["searches"][name]
    return search, config["spaces"][search["space"]]


def sample(space: dict, seed: int, n: int = NUM_CONFIGS) -> list[dict]:
    """``n`` configurations, as {config key: value}. Floats keep 3 significant digits."""
    rng = np.random.default_rng(seed)
    configs = []
    for _ in range(n):
        config = {}
        for keys, spec in space.items():
            [(kind, values)] = spec.items()
            if kind == "choice":
                value = values[int(rng.integers(len(values)))]
            else:
                low, high = values
                if kind == "log_uniform":
                    value = np.exp(rng.uniform(np.log(low), np.log(high)))
                else:
                    value = rng.uniform(low, high)
                value = float(np.clip(float(f"{value:.3g}"), low, high))
            keys = keys.split(", ")
            config.update(zip(keys, value if len(keys) > 1 else [value], strict=True))
        configs.append(config)
    return configs


def run_arguments(
    search: dict, config: dict, seed: int, stage: str, run_dir: Path
) -> list[str]:
    """The run_experiment.py arguments of one run."""
    config, budget, evaluations = dict(config), search["budget"], search["evaluations"]
    if stage == "stage1":
        # Stop halfway through the learning-rate or epsilon schedule of a full run.
        if search["space"] == "ppo":
            config["system.lr_schedule_timesteps"] = budget
        else:
            config["system.exploration_fraction"] *= 2
        budget, evaluations = budget // 2, evaluations // 2
    return [
        *search["overrides"],
        *(
            f"{key}={value:.6g}" if isinstance(value, float) else f"{key}={value}"
            for key, value in config.items()
        ),
        f"arch.seed={seed}",
        f"arch.total_timesteps={budget}",
        f"arch.num_evaluation={evaluations}",
        f"logger.base_exp_path={run_dir}",
        f"hydra.run.dir={run_dir}",
    ]


def write_runs(
    out: Path, stage: str, search: dict, configs: dict[int, dict], seeds: range
) -> None:
    lines = [
        " ".join(
            run_arguments(
                search, config, seed, stage, out / stage / f"config{i}_seed{seed}"
            )
        )
        for i, config in configs.items()
        for seed in seeds
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stage}.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} runs to {out / stage}.txt")


def rank(
    out: Path, stage: str, ids: list[int], seeds: range, evaluations: int
) -> list[int]:
    """Configuration ids from best to worst."""

    def final_evaluation(run_dir: Path) -> dict:
        records = read_evaluations(run_dir)
        if len(records) != evaluations:
            raise ValueError(
                f"{run_dir} has {len(records)} of {evaluations} evaluations"
            )
        return records[-1]

    def score(i: int) -> tuple[float, float]:
        evals = [
            final_evaluation(out / stage / f"config{i}_seed{seed}") for seed in seeds
        ]
        exact = np.mean([np.mean(e["per_task"]["exact"]) for e in evals])
        train_success = np.mean([e["train_success"] or 0.0 for e in evals])
        return round(float(exact), 9), float(train_success)

    return sorted(ids, key=score, reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("stage1", "stage2", "select"))
    parser.add_argument("search", help="a search in configs/tuning.yaml")
    parser.add_argument("--out", type=Path, default=Path("results/tuning"))
    args = parser.parse_args()

    search, space = load_search(args.search)
    configs = dict(enumerate(sample(space, search["seed"])))
    out = args.out / args.search
    if args.command == "stage1":
        write_runs(out, "stage1", search, configs, STAGE1_SEEDS)
        return
    evaluations = search["evaluations"]
    top = rank(out, "stage1", list(configs), STAGE1_SEEDS, evaluations // 2)[:TOP_K]
    if args.command == "stage2":
        write_runs(out, "stage2", search, {i: configs[i] for i in top}, STAGE2_SEEDS)
        return
    best = rank(out, "stage2", top, STAGE2_SEEDS, evaluations)[0]
    print(f"config{best}")
    for key, value in configs[best].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
