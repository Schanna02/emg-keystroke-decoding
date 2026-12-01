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


# --- MPS BatchNorm workaround -------------------------------------------------
# PyTorch 2.3's MPS backend returns wrong BatchNorm2d weight/bias gradients
# (relative error > 100%) and slightly wrong input gradients, at every size
# tested. SpectrogramNorm is the first layer of every model, so Mac training was
# corrupting it (results/01_tds.md, Run G1 vs Run 2).

from emg2qwerty.modules import MpsSafeBatchNorm2d, SpectrogramNorm  # noqa: E402


def _bn_step(bn: nn.Module, device: str):
    torch.manual_seed(0)
    x = torch.randn(4, 32, 33, 50).to(device).requires_grad_(True)
    g = torch.randn(4, 32, 33, 50, generator=torch.Generator().manual_seed(1)).to(device)
    y = bn.to(device).train()(x)
    (y * g).sum().backward()
    return y.detach().cpu(), x.grad.cpu(), bn.weight.grad.cpu(), bn.bias.grad.cpu(), \
        bn.running_mean.cpu(), bn.running_var.cpu()


def test_mps_safe_batchnorm_matches_batchnorm_on_cpu():
    reference = _bn_step(nn.BatchNorm2d(32), "cpu")
    ours = _bn_step(MpsSafeBatchNorm2d(32), "cpu")
    for a, b in zip(reference, ours):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple GPU")
def test_mps_safe_batchnorm_gradients_on_mps_match_cpu():
    reference = _bn_step(nn.BatchNorm2d(32), "cpu")
    ours = _bn_step(MpsSafeBatchNorm2d(32), "mps")
    for a, b in zip(reference, ours):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-3)


def test_spectrogram_norm_uses_mps_safe_batchnorm():
    assert isinstance(SpectrogramNorm(32).batch_norm, MpsSafeBatchNorm2d)


# --- MPS recurrent dropout workaround ----------------------------------------
# PyTorch 2.3's MPS LSTM/GRU silently ignores `dropout` between stacked layers
# (train-mode output == eval-mode output), so Mac RNN runs trained without the
# regularization the config asks for (results/02_rnn.md, Mac vs GCP Run 1).


def _dropout_effect(encoder: nn.Module, device: str, T: int = 40) -> float:
    torch.manual_seed(0)
    encoder = encoder.to(device)
    x = torch.randn(T, 4, NUM_FEATURES, device=device)
    with torch.no_grad():
        reference = encoder.eval()(x)
        trained = encoder.train()(x)
    return ((trained - reference).norm() / reference.norm()).item()


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_layerwise_forward_matches_fused_rnn_without_dropout(cell):
    torch.manual_seed(0)
    encoder = RecurrentEncoder(NUM_FEATURES, cell=cell, hidden_size=32, num_layers=3)
    x = torch.randn(25, 3, NUM_FEATURES)
    torch.testing.assert_close(encoder.layerwise_forward(x), encoder(x))


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_layerwise_forward_applies_dropout_between_layers_on_cpu(cell):
    encoder = RecurrentEncoder(NUM_FEATURES, cell=cell, hidden_size=32, num_layers=3, dropout=0.2)
    torch.manual_seed(0)
    x = torch.randn(25, 3, NUM_FEATURES)
    encoder.train()
    assert not torch.equal(encoder.layerwise_forward(x), encoder.layerwise_forward(x))
    encoder.eval()
    torch.testing.assert_close(encoder.layerwise_forward(x), encoder(x))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple GPU")
@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_recurrent_dropout_is_applied_on_mps_like_on_cpu(cell):
    encoder = RecurrentEncoder(NUM_FEATURES, cell=cell, hidden_size=64, num_layers=3, dropout=0.2)
    cpu = _dropout_effect(encoder, "cpu")
    mps = _dropout_effect(encoder, "mps")
    assert cpu > 0.05
    assert abs(mps - cpu) / cpu < 0.3


def test_recurrent_state_dict_keys_unchanged():
    """Old checkpoints must still load: weights stay inside the fused nn.LSTM."""
    keys = RecurrentEncoder(NUM_FEATURES, hidden_size=8, num_layers=2).state_dict().keys()
    assert "rnn.weight_ih_l1_reverse" in keys


# --- Hybrid time downsampling (day 3) ------------------------------------------


@pytest.mark.parametrize("downsample", [1, 2, 3])
def test_hybrid_downsample_shortens_time_and_reports_lengths(downsample):
    encoder = HybridEncoder(NUM_FEATURES, block_channels=[24, 24], kernel_width=32,
                            hidden_size=16, num_layers=1, downsample=downsample)
    outputs = encoder(torch.randn(500, 2, NUM_FEATURES))
    assert outputs.shape[0] == (500 - 62) // downsample
    lengths = encoder.output_lengths(torch.tensor([500, 400, 63]))
    assert lengths.tolist() == [(n - 62) // downsample for n in (500, 400, 63)]


def test_hybrid_downsample_adds_no_parameters():
    make = lambda d: HybridEncoder(NUM_FEATURES, hidden_size=16, num_layers=1, downsample=d)
    assert make(2).state_dict().keys() == make(1).state_dict().keys()
    assert _num_params(make(2)) == _num_params(make(1))


def test_hybrid_downsample_is_causal_per_sequence():
    """Padding at the end of a shorter sequence must not leak into its valid steps."""
    torch.manual_seed(0)
    encoder = HybridEncoder(NUM_FEATURES, hidden_size=16, num_layers=1,
                            bidirectional=False, downsample=2).eval()
    x = torch.randn(200, 1, NUM_FEATURES)
    padded = torch.cat([x, torch.randn(50, 1, NUM_FEATURES)])
    n = encoder.output_lengths(torch.tensor([200])).item()
    with torch.no_grad():
        torch.testing.assert_close(encoder(padded)[:n], encoder(x)[:n])


def test_hybrid_gru_config_uses_gru_and_is_size_matched():
    with initialize_config_dir(config_dir=str(REPO_ROOT / "config"), version_base=None):
        config = compose("base", overrides=["model=hybrid_gru"])
    encoder = instantiate(config.module.encoder, num_features=NUM_FEATURES)
    assert isinstance(encoder.rnn.rnn, nn.GRU)
    tds = _num_params(TDSConvEncoder(NUM_FEATURES))
    assert abs(_num_params(encoder) - tds) / tds < 0.15
    assert config.trainer.gradient_clip_val == 1.0


# --- Transformer family (day 4) ----------------------------------------------------

from emg2qwerty.modules import TransformerEncoder  # noqa: E402

SMALL = dict(d_model=32, num_heads=4, ffn_dim=64, num_layers=1)
VARIANTS = {
    "A": dict(conv_blocks=[], **SMALL),
    "B": dict(conv_blocks=[24, 24], kernel_width=32, downsample=2, **SMALL),
    "C": dict(conv_blocks=[24, 24], kernel_width=32, downsample=2,
              layer_type="conformer", **SMALL),
}


@pytest.mark.parametrize("variant,expected_T", [("A", 500), ("B", 219), ("C", 219)])
def test_transformer_encoder_shapes_and_lengths(variant, expected_T):
    encoder = TransformerEncoder(NUM_FEATURES, **VARIANTS[variant])
    outputs = encoder(torch.randn(500, 2, NUM_FEATURES))
    assert outputs.shape == (expected_T, 2, 32)
    assert encoder.out_features == 32
    assert encoder.output_lengths(torch.tensor([500])).tolist() == [expected_T]


@pytest.mark.parametrize("model", ["transformer", "conv_transformer", "conformer"])
def test_transformer_configs_are_size_matched(config_for, model):
    config = config_for(model)
    encoder = instantiate(config.module.encoder, num_features=NUM_FEATURES)
    assert isinstance(encoder, TransformerEncoder)
    tds = _num_params(TDSConvEncoder(NUM_FEATURES))
    assert abs(_num_params(encoder) - tds) / tds < 0.15
    assert config.trainer.gradient_clip_val == 1.0
    assert config.full_session_test is False


def test_transformer_uses_position():
    torch.manual_seed(0)
    encoder = TransformerEncoder(NUM_FEATURES, **VARIANTS["A"]).eval()
    x = torch.zeros(50, 1, NUM_FEATURES)  # every step identical
    with torch.no_grad():
        out = encoder(x)
    assert (out[0] - out[30]).abs().max() > 1e-3  # only position tells them apart


def test_transformer_rejects_unknown_layer_type():
    with pytest.raises(ValueError, match="layer_type"):
        TransformerEncoder(NUM_FEATURES, layer_type="mamba")


@pytest.mark.parametrize("model", ["transformer", "conv_transformer", "conformer"])
def test_transformer_ctc_step_finite(config_for, model):
    config = config_for(model)
    module = instantiate(config.module, optimizer=config.optimizer,
                         lr_scheduler=config.lr_scheduler, decoder=config.decoder,
                         _recursive_=False)
    batch = {
        "inputs": torch.randn(300, 2, 2, 16, 33),
        "targets": torch.randint(0, 90, (10, 2)),
        "input_lengths": torch.tensor([300, 300]),
        "target_lengths": torch.tensor([10, 7]),
    }
    assert torch.isfinite(module._step("train", batch))


# --- MPS checks for the Transformer family (day 4) -------------------------------
# Two earlier MPS bugs (BatchNorm2d gradients, LSTM dropout) only showed up as
# worse CER, so every new layer type is checked against the CPU before Mac runs.


def _three_adam_steps(encoder: nn.Module, device: str) -> list[float]:
    torch.manual_seed(0)
    encoder = encoder.to(device).train()
    opt = torch.optim.Adam(encoder.parameters(), lr=1e-3)
    x = torch.randn(625, 4, NUM_FEATURES, generator=torch.Generator().manual_seed(1)).to(device)
    losses = []
    for _ in range(3):
        loss = encoder(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple GPU")
@pytest.mark.parametrize("variant", ["A", "B", "C"])
def test_transformer_family_training_step_matches_cpu_on_mps(variant):
    import copy
    torch.manual_seed(0)
    encoder = TransformerEncoder(NUM_FEATURES, **{**VARIANTS[variant], "dropout": 0.0})
    cpu = _three_adam_steps(copy.deepcopy(encoder), "cpu")
    mps = _three_adam_steps(copy.deepcopy(encoder), "mps")
    for a, b in zip(cpu, mps):
        assert abs(a - b) / abs(a) < 1e-3, (cpu, mps)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple GPU")
@pytest.mark.parametrize("variant", ["A", "C"])
def test_transformer_dropout_applied_on_mps(variant):
    encoder = TransformerEncoder(NUM_FEATURES, **{**VARIANTS[variant], "dropout": 0.2})
    cpu = _dropout_effect(encoder, "cpu", T=200)
    mps = _dropout_effect(encoder, "mps", T=200)
    assert cpu > 0.05
    assert abs(mps - cpu) / cpu < 0.3
