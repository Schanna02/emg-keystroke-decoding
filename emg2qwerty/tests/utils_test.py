# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import pytorch_lightning as pl
import torch
from pytorch_lightning.accelerators import CPUAccelerator

from emg2qwerty.utils import trainer_for_test


def test_trainer_for_test_reuses_non_mps_trainer():
    trainer = pl.Trainer(accelerator="cpu", logger=False)
    assert trainer_for_test(trainer) is trainer


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple GPU")
def test_trainer_for_test_moves_mps_to_cpu():
    # MPS returns wrong outputs on full-session test inputs (~141k time steps):
    # test CER 457% on MPS vs 28.4% on CPU for the same checkpoint
    # (results/01_tds.md, run 1).
    test_trainer = trainer_for_test(pl.Trainer(accelerator="mps", logger=False))
    assert isinstance(test_trainer.accelerator, CPUAccelerator)
