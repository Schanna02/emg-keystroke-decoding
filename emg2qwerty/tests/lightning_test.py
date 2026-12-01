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

from emg2qwerty.charset import charset
from emg2qwerty.lightning import CTCModule, TDSConvCTCModule
from emg2qwerty.modules import TDSConvEncoder

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERIC_CKPT = REPO_ROOT / "models" / "generic.ckpt"
# Output of the ORIGINAL TDSConvCTCModule (before the CTCModule refactor) with
# models/generic.ckpt weights on a seeded random input. See lightning_test.py
# history / results/plans/2026-11-30-day1-tds-baseline.md Task 3.
FIXTURE = Path(__file__).parent / "fixtures" / "tds_generic_forward.pt"

TDS_ENCODER = {
    "_target_": "emg2qwerty.modules.TDSConvEncoder",
    "block_channels": [24, 24, 24, 24],
    "kernel_width": 32,
}


@pytest.fixture(scope="module")
def config():
    with initialize_config_dir(config_dir=str(REPO_ROOT / "config"), version_base=None):
        return compose("base", overrides=["model=tds"])


def _ctc_module(config) -> CTCModule:
    return CTCModule(
        in_features=528,
        mlp_features=[384],
        encoder=TDS_ENCODER,
        optimizer=config.optimizer,
        lr_scheduler=config.lr_scheduler,
        decoder=config.decoder,
    )


def _fixture_input_output() -> tuple[torch.Tensor, torch.Tensor, int]:
    fixture = torch.load(FIXTURE)
    generator = torch.Generator().manual_seed(fixture["seed"])
    inputs = torch.randn(*fixture["input_shape"], generator=generator)
    return inputs, fixture["output"], fixture["num_params"]


def test_ctc_module_matches_legacy_architecture(config):
    inputs, expected, expected_params = _fixture_input_output()
    module = _ctc_module(config)
    ckpt = torch.load(GENERIC_CKPT, map_location="cpu")
    module.load_state_dict(ckpt["state_dict"], strict=True)
    module.eval()

    assert sum(p.numel() for p in module.parameters()) == expected_params
    with torch.no_grad():
        outputs = module(inputs)
    # 4 TDS blocks x (kernel_width - 1) = 124 steps of receptive-field shrink
    assert outputs.shape == (200 - 124, 2, charset().num_classes)
    torch.testing.assert_close(outputs, expected)


def test_legacy_checkpoint_loads_into_tds_module():
    inputs, expected, _ = _fixture_input_output()
    module = TDSConvCTCModule.load_from_checkpoint(GENERIC_CKPT, map_location="cpu")
    assert isinstance(module, CTCModule)
    with torch.no_grad():
        torch.testing.assert_close(module.eval()(inputs), expected)


def test_tds_encoder_out_features():
    assert TDSConvEncoder(num_features=768).out_features == 768


def test_tds_config_instantiates(config):
    module = instantiate(
        config.module,
        optimizer=config.optimizer,
        lr_scheduler=config.lr_scheduler,
        decoder=config.decoder,
        _recursive_=False,
    )
    assert type(module) is CTCModule
    assert isinstance(module.model[3], TDSConvEncoder)


# --- Emission lengths with a downsampling encoder (day 3) ----------------------


def _hybrid_module(downsample: int):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    root = Path(__file__).resolve().parents[2]
    with initialize_config_dir(config_dir=str(root / "config"), version_base=None):
        config = compose("base", overrides=[
            "model=hybrid", f"module.encoder.downsample={downsample}",
            "module.encoder.hidden_size=16", "module.encoder.num_layers=1"])
    return instantiate(config.module, optimizer=config.optimizer,
                       lr_scheduler=config.lr_scheduler, decoder=config.decoder,
                       _recursive_=False)


@pytest.mark.parametrize("downsample", [1, 2])
def test_emission_lengths_follow_the_encoder(downsample):
    module = _hybrid_module(downsample)
    lengths = module.emission_lengths(torch.tensor([300, 200]), T_in=300, T_out=None)
    assert lengths.tolist() == [(300 - 62) // downsample, (200 - 62) // downsample]


def test_ctc_step_with_downsampling_encoder_gives_finite_loss():
    module = _hybrid_module(2)
    T, N = 300, 2
    batch = {
        "inputs": torch.randn(T, N, 2, 16, 33),
        "targets": torch.randint(0, 90, (10, N)),
        "input_lengths": torch.tensor([300, 250]),
        "target_lengths": torch.tensor([10, 8]),
    }
    loss = module._step("train", batch)
    assert torch.isfinite(loss)


# --- Chunked test pass (day 4) --------------------------------------------------

from torch import nn  # noqa: E402

from emg2qwerty.modules import _avg_pool_time  # noqa: E402


class ConvPoolEncoder(nn.Module):
    """Test-only: 2 TDS blocks then the hybrid's time pooling. Each output only
    depends on a fixed window of inputs, so chunked == full exactly."""

    def __init__(self, num_features: int, downsample: int = 2) -> None:
        super().__init__()
        self.conv = TDSConvEncoder(num_features, (24, 24), 32)
        self.downsample = downsample
        self.out_features = num_features

    def forward(self, x):
        return _avg_pool_time(self.conv(x), self.downsample)

    def output_lengths(self, lengths):
        return torch.div(lengths - 62, self.downsample, rounding_mode="floor")


def _module_with(config, encoder) -> CTCModule:
    return CTCModule(in_features=528, mlp_features=[384], encoder=encoder,
                     optimizer=config.optimizer, lr_scheduler=config.lr_scheduler,
                     decoder=config.decoder).eval()


ENCODERS = {
    "tds": TDS_ENCODER,
    "hybrid_ds2_conv_only": {"_target_": f"{__name__}.ConvPoolEncoder", "downsample": 2},
}


@pytest.mark.parametrize("name", list(ENCODERS))
def test_chunked_emissions_equal_full_for_receptive_field_models(config, name):
    torch.manual_seed(0)
    module = _module_with(config, ENCODERS[name])
    x = torch.randn(1700, 1, 2, 16, 33)
    with torch.no_grad():
        torch.testing.assert_close(module.chunked_emissions(x, 625, 500), module(x),
                                   atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("T", [300, 625, 1234])
def test_chunked_emissions_cover_short_and_ragged_inputs(config, T):
    module = _module_with(config, TDS_ENCODER)
    x = torch.randn(T, 1, 2, 16, 33)
    with torch.no_grad():
        assert module.chunked_emissions(x, 625, 500).shape == module(x).shape


def test_test_step_uses_chunking_when_set(config, monkeypatch):
    module = _module_with(config, TDS_ENCODER)
    batch = {
        "inputs": torch.randn(1300, 1, 2, 16, 33),
        "targets": torch.randint(0, 90, (20, 1)),
        "input_lengths": torch.tensor([1300]),
        "target_lengths": torch.tensor([20]),
    }
    with torch.no_grad():
        full = module._step("test", batch)
        calls = []
        original = module.chunked_emissions
        monkeypatch.setattr(module, "chunked_emissions",
                            lambda *a, **k: calls.append(1) or original(*a, **k))
        module.test_chunking = (625, 500)
        chunked = module._step("test", batch)
    assert calls, "test step did not use chunked emissions"
    torch.testing.assert_close(chunked, full, atol=1e-4, rtol=1e-4)
