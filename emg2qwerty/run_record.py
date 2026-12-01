# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Record each training run's outcome so results can be traced and reported.

`build_results` collects metrics plus provenance (commit, hardware, overrides)
into a dict that `train.py` writes as `results.json` in the run directory.
`format_entry` renders that dict as an entry for the `results/*.md` files.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import torch


def git_state(repo: Path) -> tuple[str, bool]:
    """Return (short commit hash, whether the working tree has changes)."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    return git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain"))


def hardware_name() -> str:
    if torch.backends.mps.is_available():
        return "Mac M4 Pro (MPS)"
    if torch.cuda.is_available():
        return f"GCP {torch.cuda.get_device_name(0)}"
    return "CPU"


def build_results(
    val_metrics: list[dict[str, float]],
    test_metrics: list[dict[str, float]] | None,
    best_checkpoint: str,
    num_params: int,
    train_seconds: float,
    max_epochs: int,
    overrides: list[str],
    repo: Path,
    test_chunked_metrics: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """``test_metrics`` is the full-session test (None if skipped, e.g. for the
    Transformer); ``test_chunked_metrics`` the chunked test (None if off)."""
    commit, dirty = git_state(repo)
    return {
        "val_cer": val_metrics[0]["val/CER"],
        "test_cer": test_metrics[0]["test/CER"] if test_metrics else None,
        "test_chunked_cer": (
            test_chunked_metrics[0]["test/CER"] if test_chunked_metrics else None
        ),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_chunked_metrics": test_chunked_metrics,
        "best_checkpoint": best_checkpoint,
        "num_params": num_params,
        "train_seconds": train_seconds,
        "max_epochs": max_epochs,
        "overrides": list(overrides),
        "commit": commit,
        "dirty": dirty,
        "hardware": hardware_name(),
    }


def _cer(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _hhmm(seconds: float) -> str:
    minutes = int(round(seconds / 60))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def format_entry(
    results: dict[str, Any], run_number: int, name: str, date: str, log_dir: str
) -> str:
    """Render a run as the entry format in results/project_plan.md section 6."""
    run_name = log_dir.rstrip("/").split("logs/", 1)[-1]
    # dataset.root is added by the launcher itself, so leave it out
    overrides = [o for o in results["overrides"] if not o.startswith("dataset.root=")]
    command = " ".join(["scripts/run_experiment.sh", run_name, *overrides])
    commit = results["commit"]
    if results["dirty"]:
        commit += "  WARNING: uncommitted changes, code may not match this commit"
    return "\n".join(
        [
            f"### Run {run_number}: {name}        ({date})",
            "- Change from previous run: TODO",
            "- Why: TODO",
            f"- Hardware: {results['hardware']}",
            f"- Commit: {commit}    Log dir: {log_dir}",
            f"- Command: {command}",
            f"- Params: {results['num_params']:,}    "
            f"Epochs: {results['max_epochs']}    "
            f"Train time: {_hhmm(results['train_seconds'])}",
            f"- val/CER: {results['val_cer']:.2f}    "
            f"test/CER: full session {_cer(results.get('test_cer'))}, "
            f"chunked {_cer(results.get('test_chunked_cer'))} "
            "(recorded, not used for decisions)",
            "- Diagnosis / takeaway: TODO",
            "",
        ]
    )
