# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import subprocess
from pathlib import Path

from emg2qwerty.run_record import build_results, format_entry, git_state

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _make_repo(path: Path) -> Path:
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "test@example.com")
    _git(path, "config", "user.name", "test")
    (path / "a.txt").write_text("a")
    _git(path, "add", "a.txt")
    _git(path, "commit", "-q", "-m", "init")
    return path


def _results(tmp_path: Path, **overrides) -> dict:
    repo = _make_repo(tmp_path)
    results = build_results(
        val_metrics=[{"val/CER": 31.2, "val/loss": 1.0}],
        test_metrics=[{"test/CER": 33.0}],
        best_checkpoint="/x/checkpoints/epoch=3.ckpt",
        num_params=5_300_000,
        train_seconds=3725.0,
        max_epochs=40,
        overrides=["dataset.root=/repo/data", "model=tds", "optimizer.lr=3e-3"],
        repo=repo,
    )
    results.update(overrides)
    return results


def test_build_results_extracts_cer(tmp_path):
    results = _results(tmp_path)
    assert results["val_cer"] == 31.2
    assert results["test_cer"] == 33.0
    assert results["num_params"] == 5_300_000
    assert results["max_epochs"] == 40
    assert results["dirty"] is False


def test_git_state_reports_dirty(tmp_path):
    repo = _make_repo(tmp_path)
    commit, dirty = git_state(repo)
    assert len(commit) >= 7 and all(c in "0123456789abcdef" for c in commit)
    assert dirty is False
    (repo / "untracked.txt").write_text("x")
    assert git_state(repo) == (commit, True)


def test_format_entry_contains_template_fields(tmp_path):
    entry = format_entry(
        _results(tmp_path),
        run_number=3,
        name="lr 3e-3",
        date="2026-12-01",
        log_dir="logs/tds/r05",
    )
    for field in [
        "### Run 3: lr 3e-3",
        "Hardware:",
        "Commit:",
        "Command:",
        "val/CER: 31.20",
        "test/CER: full session 33.00, chunked n/a (recorded, not used for decisions)",
        "TODO",
        "01:02",  # 3725 s train time as hh:mm
        "Command: scripts/run_experiment.sh tds/r05 model=tds optimizer.lr=3e-3\n",
    ]:
        assert field in entry, field
    assert "WARNING" not in entry


def test_format_entry_flags_dirty_tree(tmp_path):
    entry = format_entry(
        _results(tmp_path, dirty=True),
        run_number=1,
        name="x",
        date="2026-12-01",
        log_dir="logs/x",
    )
    assert "WARNING: uncommitted changes" in entry


def test_run_experiment_refuses_finished_run(tmp_path):
    run_dir = tmp_path / "logs" / "x"
    run_dir.mkdir(parents=True)
    (run_dir / "results.json").write_text("{}")
    proc = subprocess.run(
        [str(REPO_ROOT / "scripts" / "run_experiment.sh"), "x"],
        env={**os.environ, "EMG_REPO": str(tmp_path), "EMG_DRY_RUN": "1"},
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "already finished" in proc.stderr


def test_build_results_records_chunked_test(tmp_path):
    repo = _make_repo(tmp_path)
    results = build_results(
        val_metrics=[{"val/CER": 31.2}], test_metrics=[{"test/CER": 33.0}],
        best_checkpoint="", num_params=1, train_seconds=0.0, max_epochs=40,
        overrides=[], repo=repo, test_chunked_metrics=[{"test/CER": 32.1}],
    )
    assert results["test_cer"] == 33.0
    assert results["test_chunked_cer"] == 32.1
    assert results["test_chunked_metrics"] == [{"test/CER": 32.1}]


def test_format_entry_handles_missing_full_test(tmp_path):
    repo = _make_repo(tmp_path)
    results = build_results(
        val_metrics=[{"val/CER": 31.2}], test_metrics=None,
        best_checkpoint="", num_params=1, train_seconds=0.0, max_epochs=40,
        overrides=[], repo=repo, test_chunked_metrics=[{"test/CER": 32.1}],
    )
    assert results["test_cer"] is None
    entry = format_entry(results, 1, "x", "2026-12-01", "logs/transformer/a")
    assert "n/a" in entry and "32.10" in entry


def test_run_experiment_uses_one_worktree_per_commit(tmp_path):
    """A second run started after a new commit must not switch the code under
    a run that is still training (one shared worktree did exactly that)."""
    (tmp_path / "repo").mkdir()
    repo = _make_repo(tmp_path / "repo")

    def worktree_for_dry_run() -> str:
        proc = subprocess.run(
            [str(REPO_ROOT / "scripts" / "run_experiment.sh"), "x"],
            env={**os.environ, "EMG_REPO": str(repo), "EMG_DRY_RUN": "1"},
            capture_output=True, text=True, check=True,
        )
        return proc.stdout.split(" && ")[0].removeprefix("cd ")

    first = worktree_for_dry_run()
    (repo / "b.txt").write_text("b")
    _git(repo, "add", "b.txt")
    _git(repo, "commit", "-q", "-m", "second")
    second = worktree_for_dry_run()
    commit, _ = git_state(repo)
    assert first != second
    assert second.endswith(commit)
