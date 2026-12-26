"""Per-task evaluation scores.

JaxARC's evaluation environment reports the outcome of each episode. The logger here
averages them per task and appends every evaluation to a JSON-lines file, which the
tuning and scoring code reads.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
from jaxarc.evaluation import summarize
from jaxarc.stoix_adapter import jaxarc_custom_metrics
from omegaconf import DictConfig
from stoix.utils.logger import LogEvent, StoixLogger

EPISODE_KEYS = ("task_idx", "pair_idx", "exact", "cell_accuracy", "submitted")


def summarize_eval_metrics(metrics: dict) -> tuple[dict, dict | None]:
    """Replace per-episode outcomes with task-weighted scalars.

    Returns the metrics to log and the full summary, or the metrics unchanged
    and None when they hold no outcomes (training logs, other envs).
    """
    if not all(key in metrics for key in EPISODE_KEYS):
        return metrics, None
    summary = summarize(metrics, k=2)
    logged = {key: value for key, value in metrics.items() if key not in EPISODE_KEYS}
    for name in ("exact", "pass@2", "cell_accuracy", "submit_rate"):
        logged[name] = np.asarray(summary[name])
    return logged, summary


class JaxARCLogger(StoixLogger):
    """StoixLogger that also writes ``<base_exp_path>/held_out/<system>/<run>.jsonl``."""

    def __init__(self, config: DictConfig) -> None:
        super().__init__(config, jaxarc_custom_metrics)
        self._train_success = None
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
        directory = Path(
            config.logger.base_exp_path, "held_out", config.system.system_name
        )
        self._path = directory / f"{stamp}_seed{config.arch.seed}.jsonl"

    def log(self, metrics: dict, t: int, t_eval: int, event: LogEvent) -> None:
        if event == LogEvent.ACT and "solved" in metrics:
            self._train_success = float(np.mean(metrics["solved"]) * 100)
        metrics, summary = summarize_eval_metrics(metrics)
        if summary is not None:
            self._record(summary, t, event)
        super().log(metrics, t, t_eval, event)

    def _record(self, summary: dict, t: int, event: LogEvent) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        line = {
            "event": event.value,
            "t": int(t),
            "seed": self.cfg.arch.seed,
            "eval_scenario": self.cfg.env.get("eval_scenario")
            or self.cfg.env.scenario.name,
            "train_success": self._train_success,
            **{k: v for k, v in summary.items() if k != "per_task"},
            "per_task": {
                k: np.asarray(v).tolist() for k, v in summary["per_task"].items()
            },
        }
        with self._path.open("a") as f:
            f.write(json.dumps(line) + "\n")
