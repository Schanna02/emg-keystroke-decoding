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

### Run G1: TDS + BiLSTM hybrid, lr 1e-3, 40 epochs, GCP        (2026-12-01)
- Change: first hybrid run (`model=hybrid`: 2 TDS blocks [24, 24], kernel 32, then 2 × 192 BiLSTM, dropout 0.2, clip 1.0)
- Hardware: GCP NVIDIA L4; test on CUDA    Commit: fbf0298 (clean)    Log dir: logs/hybrid/gcp_hybrid_lstm_40ep (on the VM)
- Command: scripts/run_experiment.sh hybrid/gcp_hybrid_lstm_40ep model=hybrid trainer.max_epochs=40
- Params: 5,215,315    Epochs: 40 (best: epoch 39)    Train time: 00:32
- val/CER: **18.19**    test/CER: 19.04
- Diagnosis / takeaway: 1.2 better than the plain LSTM at 40 epochs (19.38): a tie by the 2-point rule. Still improving at epoch 39.

### Run G2: TDS + BiGRU hybrid, lr 1e-3, 40 epochs, GCP        (2026-12-01)
- Change from Run G1: `module.encoder.cell=gru module.encoder.hidden_size=224`
- Hardware: GCP NVIDIA L4; test on CUDA    Commit: fbf0298 (clean)    Log dir: logs/hybrid/gcp_hybrid_gru_40ep (on the VM)
- Command: scripts/run_experiment.sh hybrid/gcp_hybrid_gru_40ep model=hybrid trainer.max_epochs=40 module.encoder.cell=gru module.encoder.hidden_size=224
- Params: 5,098,003    Epochs: 40 (best: epoch 39)    Train time: 00:32
- val/CER: **16.39**    test/CER: 16.75 (best 40-epoch result so far)
- Diagnosis / takeaway: 1.8 better than the LSTM hybrid (a tie by the rule, but same direction as GRU vs LSTM); 0.4 better than the plain GRU (tie). Day 3 starts from here.
- Note: the hybrid LSTM would hit the MPS dropout bug on the Mac; fixed in 812dd0c before any Mac hybrid run.

## Final configuration
