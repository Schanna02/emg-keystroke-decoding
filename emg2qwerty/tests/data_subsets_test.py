# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Checks for the (d) training-data-efficiency subsets (results/project_plan.md
H5): whole sessions, nested, spread across recording days, val/test untouched."""

from pathlib import Path

import pytest
import yaml

USER_DIR = Path(__file__).resolve().parents[2] / "config" / "user"
SIZES = [4, 8, 12]


def _dataset(name: str) -> dict:
    return yaml.safe_load((USER_DIR / f"{name}.yaml").read_text())["dataset"]


def _train_sessions(name: str) -> list[str]:
    return [s["session"] for s in _dataset(name)["train"]]


@pytest.mark.parametrize("n", SIZES)
def test_subset_has_n_sessions_from_full_train(n):
    subset = _train_sessions(f"single_user_train{n}")
    assert len(subset) == n == len(set(subset))
    assert set(subset) <= set(_train_sessions("single_user"))


@pytest.mark.parametrize("n", SIZES)
def test_subset_keeps_val_and_test(n):
    full, subset = _dataset("single_user"), _dataset(f"single_user_train{n}")
    assert subset["val"] == full["val"]
    assert subset["test"] == full["test"]


def test_subsets_are_nested():
    sets = [set(_train_sessions(f"single_user_train{n}")) for n in SIZES]
    assert sets[0] < sets[1] < sets[2]


@pytest.mark.parametrize("n,min_days", [(4, 4), (8, 6), (12, 6)])
def test_subset_spreads_across_recording_days(n, min_days):
    days = {s[:10] for s in _train_sessions(f"single_user_train{n}")}
    assert len(days) >= min_days
