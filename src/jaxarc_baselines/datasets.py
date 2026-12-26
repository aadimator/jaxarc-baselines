"""Where the task files of each dataset are."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

from jaxarc.configs import DatasetConfig
from jaxarc.utils.dataset_manager import DatasetManager
from omegaconf import OmegaConf

TASK_FOLDERS = {
    "mini_arc": "data/MiniARC",
    "concept_arc": "corpus",
    "arc_agi_1": "data/training",
    "arc_agi_2": "data/training",
}


def dataset_root(name: str) -> Path:
    """The dataset's folder. JaxARC downloads it into data/ if it is missing."""
    config = OmegaConf.load(str(files("jaxarc") / "conf" / "dataset" / f"{name}.yaml"))
    manager = DatasetManager()
    return manager.ensure_dataset_available(
        DatasetConfig.from_hydra(config), auto_download=True
    )


def task_folder(name: str) -> Path:
    """The folder with the dataset's (training) task files."""
    return dataset_root(name) / TASK_FOLDERS[name]
