# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import MultiBandRotationInvariantMLP, SpectrogramNorm
from emg2qwerty.transforms import Transform


class WindowedEMGDataModule(pl.LightningDataModule):
    def __init__(
        self,
        window_length: int,
        padding: tuple[int, int],
        batch_size: int,
        num_workers: int,
        train_sessions: Sequence[Path],
        val_sessions: Sequence[Path],
        test_sessions: Sequence[Path],
        train_transform: Transform[np.ndarray, torch.Tensor],
        val_transform: Transform[np.ndarray, torch.Tensor],
        test_transform: Transform[np.ndarray, torch.Tensor],
    ) -> None:
        super().__init__()

        self.window_length = window_length
        self.padding = padding

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_sessions = train_sessions
        self.val_sessions = val_sessions
        self.test_sessions = test_sessions

        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.train_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=True,
                )
                for hdf5_path in self.train_sessions
            ]
        )
        self.val_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.val_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=False,
                )
                for hdf5_path in self.val_sessions
            ]
        )
        self.test_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.test_transform,
                    # Feed the entire session at once without windowing/padding
                    # at test time for more realism
                    window_length=None,
                    padding=(0, 0),
                    jitter=False,
                )
                for hdf5_path in self.test_sessions
            ]
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def test_dataloader(self) -> DataLoader:
        # Test dataset does not involve windowing and entire sessions are
        # fed at once. Limit batch size to 1 to fit within GPU memory and
        # avoid any influence of padding (while collating multiple batch items)
        # in test scores.
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )


class CTCModule(pl.LightningModule):
    """Shared model for every architecture: spectrogram front end -> encoder ->
    linear CTC head. Only the encoder changes between architectures, so the
    comparison isolates the encoder.

    Encoder contract: constructed as ``instantiate(encoder, num_features=...)``,
    exposes ``out_features: int``, and maps (T, N, num_features) to
    (T', N, out_features) with T' <= T.
    """

    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        encoder: DictConfig | dict[str, Any],
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        # (window, stride) in spectrogram steps; when set, the test step runs
        # the model on overlapping chunks instead of the whole session at once.
        self.test_chunking: tuple[int, int] | None = None

        num_features = self.NUM_BANDS * mlp_features[-1]
        encoder_module = instantiate(encoder, num_features=num_features)

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            # (T', N, encoder_module.out_features)
            encoder_module,
            # (T', N, num_classes)
            nn.Linear(encoder_module.out_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)

    def emission_lengths(
        self, input_lengths: torch.Tensor, T_in: int, T_out: int | None
    ) -> torch.Tensor:
        """Valid emission steps per sequence, for CTCLoss and decoding.

        An encoder that downsamples in time provides ``output_lengths``.
        Otherwise the encoder only trims its receptive field, so every
        sequence loses the same ``T_in - T_out`` steps.
        """
        encoder = self.model[3]
        if hasattr(encoder, "output_lengths"):
            return encoder.output_lengths(input_lengths)
        return input_lengths - (T_in - T_out)

    def chunked_emissions(
        self, inputs: torch.Tensor, window: int, stride: int
    ) -> torch.Tensor:
        """Emissions for a long input computed on overlapping windows.

        Windows of ``window`` steps start every ``stride`` steps (both rounded
        down to multiples of the encoder's time downsampling, so chunk outputs
        line up with the full-input outputs). Each output step is taken from
        the chunk in which it is most central: the boundary between two
        neighbouring chunks is the middle of their overlap.
        """
        encoder = self.model[3]
        d = getattr(encoder, "downsample", 1)
        window, stride = window - window % d, stride - stride % d
        T = inputs.shape[0]
        offsets = list(range(0, max(T - window, 0) + 1, stride))
        last = max(T - window, 0)
        last -= last % d
        if offsets[-1] < last:
            offsets.append(last)

        chunks = [(o // d, self.model(inputs[o : o + window])) for o in offsets]
        if hasattr(encoder, "output_lengths"):
            total = int(encoder.output_lengths(torch.tensor([T]))[0])
        else:  # encoder only trims its receptive field: same trim per chunk
            total = T - (min(window, T) - chunks[0][1].shape[0])
        pieces, lo = [], 0
        for k, (start, emissions) in enumerate(chunks):
            if k + 1 < len(chunks):
                hi = (start + emissions.shape[0] + chunks[k + 1][0]) // 2
            else:
                hi = total
            pieces.append(emissions[lo - start : hi - start])
            lo = hi
        return torch.cat(pieces)

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)  # batch_size

        if phase == "test" and self.test_chunking is not None:
            emissions = self.chunked_emissions(inputs, *self.test_chunking)
        else:
            emissions = self.forward(inputs)

        emission_lengths = self.emission_lengths(
            input_lengths, T_in=inputs.shape[0], T_out=emissions.shape[0]
        )

        loss = self.ctc_loss(
            log_probs=emissions,  # (T, N, num_classes)
            targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
            input_lengths=emission_lengths,  # (N,)
            target_lengths=target_lengths,  # (N,)
        )

        # Decode emissions
        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        # Update metrics
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            # Unpad targets (T, N) for batch entry
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )


class TDSConvCTCModule(CTCModule):
    """The original baseline, kept with its original constructor so existing
    configs (``model=tds_conv_ctc``) and checkpoints (``models/*.ckpt``) still
    work. Equivalent to ``CTCModule`` with a ``TDSConvEncoder``."""

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__(
            in_features=in_features,
            mlp_features=mlp_features,
            encoder={
                "_target_": "emg2qwerty.modules.TDSConvEncoder",
                "block_channels": list(block_channels),
                "kernel_width": kernel_width,
            },
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            decoder=decoder,
        )
        # Re-save with this class's own arguments so load_from_checkpoint works
        self.save_hyperparameters()
