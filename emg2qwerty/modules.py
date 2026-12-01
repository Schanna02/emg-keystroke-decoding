# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

import torch
from torch import nn


class MpsSafeBatchNorm2d(nn.BatchNorm2d):
    """`nn.BatchNorm2d` that trains correctly on Apple GPUs (MPS).

    PyTorch 2.3's MPS BatchNorm2d backward returns wrong weight/bias gradients
    (relative error > 100%) and slightly wrong input gradients. In training mode
    on MPS this computes batch norm from elementary ops instead, whose MPS
    gradients are correct. Everywhere else it is plain `nn.BatchNorm2d`.
    Parameters and buffers are identical, so checkpoints are interchangeable.
    """

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not (self.training and inputs.device.type == "mps"):
            return super().forward(inputs)
        dims = (0, 2, 3)
        mean = inputs.mean(dim=dims)
        var = inputs.var(dim=dims, unbiased=False)
        with torch.no_grad():
            n = inputs.numel() / inputs.shape[1]
            self.running_mean.lerp_(mean, self.momentum)
            self.running_var.lerp_(var * n / (n - 1), self.momentum)
            self.num_batches_tracked.add_(1)
        shape = (1, -1, 1, 1)
        x = (inputs - mean.view(shape)) * torch.rsqrt(var.view(shape) + self.eps)
        return x * self.weight.view(shape) + self.bias.view(shape)


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

        self.batch_norm = MpsSafeBatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, bands, C, freq = inputs.shape  # (T, N, bands=2, C=16, freq)
        assert self.channels == bands * C

        x = inputs.movedim(0, -1)  # (N, bands=2, C=16, freq, T)
        x = x.reshape(N, bands * C, freq, T)
        x = self.batch_norm(x)
        x = x.reshape(N, bands, C, freq, T)
        return x.movedim(-1, 0)  # (T, N, bands=2, C=16, freq)


class RotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that takes an input tensor of shape
    (T, N, electrode_channels, ...) corresponding to a single band, applies
    an MLP after shifting/rotating the electrodes for each positional offset
    in ``offsets``, and pools over all the outputs.

    Returns a tensor of shape (T, N, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input of
            shape (T, N, C, ...), this should be equal to C * ... (that is,
            the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__()

        assert len(mlp_features) > 0
        mlp: list[nn.Module] = []
        for out_features in mlp_features:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        assert pooling in {"max", "mean"}, f"Unsupported pooling: {pooling}"
        self.pooling = pooling

        self.offsets = offsets if len(offsets) > 0 else (0,)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # (T, N, C, ...)

        # Create a new dim for band rotation augmentation with each entry
        # corresponding to the original tensor with its electrode channels
        # shifted by one of ``offsets``:
        # (T, N, C, ...) -> (T, N, rotation, C, ...)
        x = torch.stack([x.roll(offset, dims=2) for offset in self.offsets], dim=2)

        # Flatten features and pass through MLP:
        # (T, N, rotation, C, ...) -> (T, N, rotation, mlp_features[-1])
        x = self.mlp(x.flatten(start_dim=3))

        # Pool over rotations:
        # (T, N, rotation, mlp_features[-1]) -> (T, N, mlp_features[-1])
        if self.pooling == "max":
            return x.max(dim=2).values
        else:
            return x.mean(dim=2)


class MultiBandRotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that applies a separate instance of
    `RotationInvariantMLP` per band for inputs of shape
    (T, N, num_bands, electrode_channels, ...).

    Returns a tensor of shape (T, N, num_bands, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input
            of shape (T, N, num_bands, C, ...), this should be equal to
            C * ... (that is, the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
        num_bands (int): ``num_bands`` for an input of shape
            (T, N, num_bands, C, ...). (default: 2)
        stack_dim (int): The dimension along which the left and right data
            are stacked. (default: 2)
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
        num_bands: int = 2,
        stack_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.stack_dim = stack_dim

        # One MLP per band
        self.mlps = nn.ModuleList(
            [
                RotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    pooling=pooling,
                    offsets=offsets,
                )
                for _ in range(num_bands)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.shape[self.stack_dim] == self.num_bands

        inputs_per_band = inputs.unbind(self.stack_dim)
        outputs_per_band = [
            mlp(_input) for mlp, _input in zip(self.mlps, inputs_per_band)
        ]
        return torch.stack(outputs_per_band, dim=self.stack_dim)


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape  # TNC

        # TNC -> NCT -> NcwT
        x = inputs.movedim(0, -1).reshape(N, self.channels, self.width, T_in)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(N, C, -1).movedim(-1, 0)  # NcwT -> NCT -> TNC

        # Skip connection after downsampling
        T_out = x.shape[0]
        x = x + inputs[-T_out:]

        # Layer norm over C
        return self.layer_norm(x)  # TNC


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # TNC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # TNC


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()
        self.out_features = num_features

        assert len(block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in block_channels:
            assert (
                num_features % channels == 0
            ), "block_channels must evenly divide num_features"
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(channels, num_features // channels, kernel_width),
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)


class RecurrentEncoder(nn.Module):
    """A (bi)directional LSTM or GRU encoder over time.

    Unlike `TDSConvEncoder`, whose receptive field is fixed (~1 s), a recurrent
    encoder carries a hidden state across the whole input sequence, and a
    bidirectional one also reads the sequence backwards, so every output step
    can use context from the entire window (past and future).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        cell (str): "lstm" or "gru".
        hidden_size (int): Hidden units per direction per layer.
        num_layers (int): Number of stacked recurrent layers.
        bidirectional (bool): Also run a backward pass and concatenate.
        dropout (float): Dropout between stacked layers.
    """

    CELLS = {"lstm": nn.LSTM, "gru": nn.GRU}

    def __init__(
        self,
        num_features: int,
        cell: str = "lstm",
        hidden_size: int = 256,
        num_layers: int = 3,
        bidirectional: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if cell not in self.CELLS:
            raise ValueError(f"cell must be one of {sorted(self.CELLS)}, got {cell!r}")
        self.rnn = self.CELLS[cell](
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_features = hidden_size * (2 if bidirectional else 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # PyTorch 2.3's MPS LSTM ignores inter-layer dropout, so on the Apple
        # GPU run the layers one at a time and apply the dropout ourselves.
        if (
            inputs.device.type == "mps"
            and self.training
            and self.rnn.dropout > 0
            and self.rnn.num_layers > 1
        ):
            return self.layerwise_forward(inputs)
        outputs, _ = self.rnn(inputs)  # (T, N, num_features) -> (T, N, out_features)
        return outputs

    def layerwise_forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Same computation as ``self.rnn(inputs)``, one layer at a time, with
        dropout on each layer's output except the last (as nn.LSTM/GRU define
        it). Uses the fused module's own weights, so checkpoints are unchanged."""
        rnn = self.rnn
        directions = 2 if rnn.bidirectional else 1
        per_layer = len(rnn._flat_weights) // rnn.num_layers
        run = torch._VF.lstm if isinstance(rnn, nn.LSTM) else torch._VF.gru
        outputs = inputs
        for layer in range(rnn.num_layers):
            weights = rnn._flat_weights[layer * per_layer : (layer + 1) * per_layer]
            h0 = inputs.new_zeros(directions, inputs.shape[1], rnn.hidden_size)
            hx = (h0, h0) if isinstance(rnn, nn.LSTM) else h0
            outputs = run(
                outputs, hx, weights, rnn.bias, 1, 0.0, self.training,
                rnn.bidirectional, False,
            )[0]
            if layer < rnn.num_layers - 1:
                outputs = nn.functional.dropout(outputs, rnn.dropout, self.training)
        return outputs


def _avg_pool_time(x: torch.Tensor, downsample: int) -> torch.Tensor:
    """Average non-overlapping groups of `downsample` time steps of a (T, N, C)
    tensor (a trailing partial group is dropped). Output step j only sees input
    steps [j*d, (j+1)*d), so padding never leaks into a sequence's valid steps."""
    if downsample == 1:
        return x
    return nn.functional.avg_pool1d(x.permute(1, 2, 0), downsample, downsample).permute(2, 0, 1)



class HybridEncoder(nn.Module):
    """CNN + RNN: a short `TDSConvEncoder` followed by a `RecurrentEncoder`.

    The convolutional blocks learn local muscle-activation patterns (each
    output step sees ``len(block_channels) * (kernel_width - 1) + 1`` input
    steps); the recurrent layers then model how those patterns follow each
    other across the whole window. Each part does what it is good at.

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): Channels per TDS block (see `TDSConvEncoder`).
        kernel_width (int): Temporal kernel size of the TDS blocks.
        cell, hidden_size, num_layers, bidirectional, dropout: See
            `RecurrentEncoder`.
        downsample (int): Average-pool over time by this factor between the
            conv blocks and the RNN (1 = off), so the RNN runs on fewer steps.
            Adds no parameters.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24),
        kernel_width: int = 32,
        cell: str = "lstm",
        hidden_size: int = 192,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.0,
        downsample: int = 1,
    ) -> None:
        super().__init__()
        if downsample < 1:
            raise ValueError(f"downsample must be >= 1, got {downsample}")
        self.downsample = downsample
        self.receptive_field_shrink = len(block_channels) * (kernel_width - 1)
        self.conv = TDSConvEncoder(num_features, block_channels, kernel_width)
        self.rnn = RecurrentEncoder(
            self.conv.out_features, cell, hidden_size, num_layers, bidirectional, dropout
        )
        self.out_features = self.rnn.out_features

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.conv(inputs)  # (T, N, C) -> (T - shrink, N, C)
        return self.rnn(_avg_pool_time(x, self.downsample))  # (T', N, out_features)

    def output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Valid output steps for each sequence's valid input length."""
        return torch.div(
            input_lengths - self.receptive_field_shrink,
            self.downsample,
            rounding_mode="floor",
        )
