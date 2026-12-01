# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch import nn

from emg2qwerty.lightning import CTCModule
from emg2qwerty.modules import RecurrentEncoder, TDSConvEncoder

REPO_ROOT = Path(__file__).resolve().parents[2]
NUM_FEATURES = 768  # 2 bands x 384 MLP features


def _num_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_recurrent_encoder_keeps_length_and_reports_out_features(cell):
    encoder = RecurrentEncoder(NUM_FEATURES, cell=cell, hidden_size=64, num_layers=2)
    outputs = encoder(torch.randn(50, 3, NUM_FEATURES))  # (T, N, C)
    assert outputs.shape == (50, 3, encoder.out_features)
    assert encoder.out_features == 2 * 64  # bidirectional


def test_recurrent_encoder_unidirectional_out_features():
    encoder = RecurrentEncoder(NUM_FEATURES, hidden_size=64, bidirectional=False)
    assert encoder.out_features == 64


def test_recurrent_encoder_uses_future_context_when_bidirectional():
    torch.manual_seed(0)
    encoder = RecurrentEncoder(NUM_FEATURES, hidden_size=32, num_layers=1).eval()
    x = torch.randn(20, 1, NUM_FEATURES)
    changed = x.clone()
    changed[-1] += 1.0  # only the LAST time step changes
    with torch.no_grad():
        first_step_delta = (encoder(x)[0] - encoder(changed)[0]).abs().max()
    assert first_step_delta > 0  # step 0 sees the future through the backward pass


def test_recurrent_encoder_rejects_unknown_cell():
    with pytest.raises(ValueError, match="cell"):
        RecurrentEncoder(NUM_FEATURES, cell="rnn_tanh")


@pytest.fixture(scope="module")
def config_for():
    def compose_model(model: str):
        with initialize_config_dir(config_dir=str(REPO_ROOT / "config"), version_base=None):
            return compose("base", overrides=[f"model={model}"])

    return compose_model


@pytest.mark.parametrize("model", ["lstm", "gru"])
def test_recurrent_configs_are_size_matched_to_tds(config_for, model):
    """Fair comparison: encoder parameter count within 15% of TDS's."""
    tds = _num_params(TDSConvEncoder(NUM_FEATURES))
    encoder = instantiate(config_for(model).module.encoder, num_features=NUM_FEATURES)
    assert isinstance(encoder, RecurrentEncoder)
    assert abs(_num_params(encoder) - tds) / tds < 0.15


@pytest.mark.parametrize("model", ["lstm", "gru"])
def test_recurrent_config_builds_ctc_module_and_clips_gradients(config_for, model):
    config = config_for(model)
    module = instantiate(
        config.module,
        optimizer=config.optimizer,
        lr_scheduler=config.lr_scheduler,
        decoder=config.decoder,
        _recursive_=False,
    )
    assert isinstance(module, CTCModule)
    with torch.no_grad():
        emissions = module(torch.randn(30, 2, 2, 16, 33))
    assert emissions.shape[:2] == (30, 2)  # recurrent encoder doesn't shrink T
    assert config.trainer.gradient_clip_val == 1.0


# --- Hybrid (day 3): TDS conv front end + recurrent encoder ---------------

from emg2qwerty.modules import HybridEncoder  # noqa: E402


def test_hybrid_encoder_shrinks_by_conv_receptive_field_only():
    encoder = HybridEncoder(NUM_FEATURES, block_channels=[24, 24], kernel_width=32,
                            hidden_size=64, num_layers=1)
    outputs = encoder(torch.randn(100, 2, NUM_FEATURES))
    # 2 TDS blocks x (32 - 1) = 62 steps; the RNN keeps the length
    assert outputs.shape == (100 - 62, 2, 2 * 64)
    assert encoder.out_features == 2 * 64


def test_hybrid_encoder_is_conv_then_recurrent():
    encoder = HybridEncoder(NUM_FEATURES, cell="gru", hidden_size=32, num_layers=1)
    assert isinstance(encoder.conv, TDSConvEncoder)
    assert isinstance(encoder.rnn, RecurrentEncoder)
    assert isinstance(encoder.rnn.rnn, nn.GRU)


@pytest.mark.parametrize("overrides", [[], ["module.encoder.cell=gru", "module.encoder.hidden_size=224"]])
def test_hybrid_config_is_size_matched_and_clips(overrides):
    with initialize_config_dir(config_dir=str(REPO_ROOT / "config"), version_base=None):
        config = compose("base", overrides=["model=hybrid", *overrides])
    tds = _num_params(TDSConvEncoder(NUM_FEATURES))
    encoder = instantiate(config.module.encoder, num_features=NUM_FEATURES)
    assert isinstance(encoder, HybridEncoder)
    assert abs(_num_params(encoder) - tds) / tds < 0.15
    assert config.trainer.gradient_clip_val == 1.0
