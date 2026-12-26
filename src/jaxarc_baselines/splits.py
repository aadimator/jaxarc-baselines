"""Training, validation and test splits, written to configs/env/jaxarc/subsets.

    python -m jaxarc_baselines.splits

MiniARC: tasks that share an input-output pair or a title are kept in the same split,
so that no validation or test task has a near-copy in the training tasks. A title is
the task id without its random suffix, case and variant marks such as ``_2`` or
``_edit``. ConceptARC is split the same way within each of its 16 concepts.

ARC-AGI-1: the test tasks are the public evaluation tasks that fit the canvas, and the
public training tasks that fit are divided into training and validation tasks. The
15x15 validation tasks include the 10x10 ones.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from jaxarc_baselines.datasets import dataset_root, task_folder

SUBSETS = Path(__file__).resolve().parents[2] / "configs" / "env" / "jaxarc" / "subsets"
MINIARC_SEED = 20261112
MINIARC_SIZES = {"test": 30, "val": 30}  # the other 89 are for training
CONCEPTARC_SEED = 20261116
CONCEPTARC_SIZES = {"test": 2, "val": 2}  # per concept; the other 6 are for training
ARC_SEED = 20261215
ARC_VAL_10, ARC_VAL_15_EXTRA = 36, 18
# MiniARC marks reworked copies of a task with these; ``Emcoding`` is a typo of ``encoding``.
_VARIANT_PREFIX = re.compile(r"^edit_+")
_VARIANT_SUFFIX = re.compile(r"(_+(edit|corrected|updated|\d+))+$")
_TYPOS = {"emcoding": "encoding"}


def task_title(task_id: str) -> str:
    """The task's family name: the id without its random suffix, case or variant marks.

    ``One_Color_gravity_2_l6b...`` and ``One_Color_Gravity_l6b...`` -> ``one_color_gravity``.
    """
    title = task_id.rsplit("_", 1)[0].lower()
    title = _VARIANT_SUFFIX.sub("", _VARIANT_PREFIX.sub("", title))
    for typo, fixed in _TYPOS.items():
        title = title.replace(typo, fixed)
    return title


def pair_hash(pair: dict) -> str:
    return hashlib.sha1(
        json.dumps([pair["input"], pair["output"]]).encode()
    ).hexdigest()


def task_groups(tasks: dict[str, list[dict]]) -> list[list[str]]:
    """Tasks linked by a shared pair or a shared title, as sorted groups."""
    parent = {t: t for t in tasks}

    def find(t: str) -> str:
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    first_seen: dict[str, str] = {}
    for task in sorted(tasks):
        keys = [f"title:{task_title(task)}"] + [
            f"pair:{pair_hash(p)}" for p in tasks[task]
        ]
        for key in keys:
            other = first_seen.setdefault(key, task)
            parent[find(other)] = find(task)

    groups: dict[str, list[str]] = {}
    for task in sorted(tasks):
        groups.setdefault(find(task), []).append(task)
    return sorted(groups.values())


def split_tasks(
    tasks: dict[str, list[dict]], sizes: dict[str, int], seed: int | list[int]
) -> dict[str, list[str]]:
    """Fill each named split in ``sizes`` order with whole groups; the rest is train.

    A group that doesn't fit the split being filled goes to the next one, so the
    sizes are exact unless groups make that impossible.
    """
    groups = task_groups(tasks)
    order = np.random.default_rng(seed).permutation(len(groups))
    split: dict[str, list[str]] = {name: [] for name in sizes}
    split["train"] = []
    for i in order:
        group = groups[i]
        target = next(
            (name for name, n in sizes.items() if len(split[name]) + len(group) <= n),
            "train",
        )
        split[target].extend(group)
    return {
        "train": sorted(split.pop("train")),
        **{k: sorted(v) for k, v in split.items()},
    }


def split_by_stratum(
    tasks: dict[str, list[dict]], sizes: dict[str, int], seed: int
) -> dict[str, list[str]]:
    """``split_tasks`` within each stratum, the id part before ``/`` (a ConceptARC concept).

    Every stratum gives ``sizes`` tasks to each named split; stratum ``i`` (in sorted
    order) is split with the seed ``[seed, i]``. Tasks linked across strata would leak
    between splits, so they raise.
    """
    stratum = {t: t.split("/", 1)[0] for t in tasks}
    for group in task_groups(tasks):
        if len({stratum[t] for t in group}) > 1:
            raise ValueError(f"tasks linked across strata: {', '.join(group)}")
    out: dict[str, list[str]] = {}
    for i, name in enumerate(sorted(set(stratum.values()))):
        part = split_tasks(
            {t: p for t, p in tasks.items() if stratum[t] == name},
            sizes,
            seed=[seed, i],
        )
        for split_name, ids in part.items():
            out.setdefault(split_name, []).extend(ids)
    return {k: sorted(v) for k, v in out.items()}


def load_tasks(directory: Path, pattern: str = "*.json") -> dict[str, list[dict]]:
    """Task id (the path below ``directory``) -> all of the task's pairs."""
    tasks = {}
    for path in sorted(directory.glob(pattern)):
        data = json.loads(path.read_text())
        task_id = str(path.relative_to(directory).with_suffix(""))
        tasks[task_id] = data["train"] + data["test"]
    return tasks


def fitting(tasks: dict[str, list[dict]], size: int) -> list[str]:
    """The tasks whose grids all fit a ``size`` x ``size`` canvas."""

    def fits(pair: dict) -> bool:
        grids = (pair["input"], pair["output"])
        return all(max(len(grid), len(grid[0])) <= size for grid in grids)

    return [task for task, pairs in tasks.items() if all(map(fits, pairs))]


def split_arc(
    train: dict[str, list[dict]], test: dict[str, list[dict]]
) -> dict[int, dict]:
    """The ARC-AGI-1 splits for the 10x10 and the 15x15 canvas."""
    fit10, fit15 = fitting(train, 10), fitting(train, 15)
    extra = [task for task in fit15 if task not in fit10]
    val10 = (
        np.random.default_rng(ARC_SEED)
        .choice(fit10, ARC_VAL_10, replace=False)
        .tolist()
    )
    val15 = (
        val10
        + np.random.default_rng(ARC_SEED + 1)
        .choice(extra, ARC_VAL_15_EXTRA, replace=False)
        .tolist()
    )
    return {
        size: {
            "train": [task for task in fit if task not in val],
            "val": sorted(val),
            "test": fitting(test, size),
        }
        for size, fit, val in ((10, fit10, val10), (15, fit15, val15))
    }


def make_splits() -> dict[str, tuple[str, list[str]]]:
    """Every subset file, as {path: (description, task ids)}."""
    mini = split_tasks(load_tasks(task_folder("mini_arc")), MINIARC_SIZES, MINIARC_SEED)
    concept = split_by_stratum(
        load_tasks(task_folder("concept_arc"), "*/*.json"),
        CONCEPTARC_SIZES,
        CONCEPTARC_SEED,
    )
    arc_root = dataset_root("arc_agi_1") / "data"
    arc = split_arc(
        load_tasks(arc_root / "training"), load_tasks(arc_root / "evaluation")
    )
    names = {"train": "training", "val": "validation", "test": "test"}
    subsets = {}
    for split, name in names.items():
        subsets[f"Mini/split_{split}"] = (f"MiniARC, {name} tasks", mini[split])
        subsets[f"Concept/split_{split}"] = (
            f"ConceptARC, {name} tasks",
            concept[split],
        )
        for size in arc:
            subsets[f"AGI1/split{size}_{split}"] = (
                f"ARC-AGI-1 tasks that fit {size}x{size}, {name} tasks",
                arc[size][split],
            )
    return subsets


def main() -> None:
    for name, (description, ids) in make_splits().items():
        path = SUBSETS / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = "".join(f'  - "{task}"\n' for task in ids)
        path.write_text(f"# {description}.\ntask_ids:\n{lines}")
        print(f"{name}: {len(ids)} tasks")


if __name__ == "__main__":
    main()
