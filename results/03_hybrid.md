# Architecture 3: CNN + RNN hybrid

The plan and decision rules are in [project_plan.md](project_plan.md); the code was prepared Nov 30, ahead of day 3, at Samir's request.

- **Selection** uses `val/CER` only.
- **Gaps:** ≥ 2.0 points is a real difference; anything smaller is a tie.
- **Tuning runs** are 40 epochs.
- **Size:** size-matched first; try bigger only if it underfits.

## Design

| | Hybrid (LSTM) | Hybrid (GRU) | TDS (reference) |
|---|---|---|---|
| Encoder | 2 TDS blocks (kernel 32) → BiLSTM 2 × 192 | 2 TDS blocks → BiGRU 2 × 224 | 4 TDS blocks |
| Encoder params | 4,770,864 | 4,647,216 | 4,810,848 |
| Total params | 5,215,315 | (similar) | 5,293,315 |
| Local receptive field | 63 steps ≈ 0.5 s, then the RNN sees the whole window | same | 125 steps ≈ 1 s |
| Regularization | dropout 0.2, gradient clip 1.0 | same | none |

- **RNN cell:** follows the day 2 winner (LSTM or GRU). For GRU use `module.encoder.cell=gru module.encoder.hidden_size=224`.
- **Smoke test (Nov 30, CPU, 3 batches):** trains and tests end to end; the full 19-min test session takes about 60 s on CPU.

## Run order

1. Hybrid with the day 2 winning cell, 40 epochs, lr 1e-3 (or the day 2 learning rate if that changed).
2. Learning rate: two values at 40 epochs.
3. Diagnose: if it underfits, try bigger (e.g. 3 TDS blocks, or RNN 256).
4. 150-epoch final, overnight.

## Ideas not tried

- Downsampling in time (stride 2) in the conv blocks, so the RNN runs on half as many steps: faster, and common in speech models. This needs emission-length handling in `CTCModule._step`, which currently assumes no downsampling.

## Runs

## Final configuration
