# Architecture 2: Recurrent encoder (bidirectional LSTM / GRU)

The plan and decision rules are in [project_plan.md](project_plan.md); the design was agreed Nov 30.

- **Selection** uses `val/CER` only.
- **Gaps:** ≥ 2.0 points is a real difference; anything smaller is a tie.
- **Tuning runs** are 40 epochs (the lesson from TDS Runs 3–5).
- **Size:** size-matched first; try bigger only if it underfits (Samir, Nov 30).

## Design

| | LSTM | GRU | TDS (reference) |
|---|---|---|---|
| Encoder | 3 layers × 256 per direction, bidirectional | 3 × 300, bidirectional | 4 TDS blocks, kernel 32 |
| Encoder params | 5,255,168 | 5,173,200 | 4,810,848 |
| Total params | 5,712,291 | (similar) | 5,293,315 |
| Regularization | dropout 0.2 between layers, gradient clip 1.0 | same | none |

- **Smoke test (Nov 30, CPU, 3 batches):** trains and tests end to end. The full 19-min test session takes about 23 s on CPU for the BiLSTM.

## Run order

1. LSTM vs GRU, 40 epochs each, lr 1e-3. Keep the lower val CER.
2. Learning rate for the winner (two values at 40 epochs).
3. Diagnose: if it underfits, try a bigger model (e.g. 4 layers or 384 units).
4. 150-epoch final, overnight.

## Runs

## Ideas not tried

## Final configuration
