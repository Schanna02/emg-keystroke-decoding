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

Run order note: LSTM vs GRU (step 1) is done on GCP so both cells run on the same hardware; GRU is ~12× slower on the Apple GPU. The Mac runs the LSTM track: 40-epoch check, lr check, 150-epoch final (driven overnight by a script that applies the decision rule).

### Run 1: BiLSTM, lr 1e-3, 40 epochs        (2026-12-01)
- Change from previous run: first recurrent run (`model=lstm`: 3 × 256 BiLSTM, dropout 0.2, gradient clip 1.0)
- Why: 40-epoch check of the size-matched LSTM, same budget as TDS Runs 1–2
- Hardware: Mac M4 Pro (MPS, with the BatchNorm fix); test on CPU    Commit: 34ac850 (clean)    Log dir: logs/rnn/mac_lstm_40ep
- Command: scripts/run_experiment.sh rnn/mac_lstm_40ep model=lstm trainer.max_epochs=40
- Params: 5,712,291    Epochs: 40 (best checkpoint: epoch 38)    Train time: 00:31
- val/CER: **59.90**    test/CER: 55.63 (recorded, not used for decisions)
- Diagnosis / takeaway:
  - **Much slower start than TDS:** val CER stayed at 100% (all blanks) until about epoch 24; TDS left the blank plateau by about epoch 9.
  - **Still dropping fast at the end** (96 → 87 → 73 → 64 → 60 over epochs 24–39; train loss 1.82). The 40-epoch number mostly measures how late it left the plateau, not how good it gets. The 150-epoch final is the real comparison.

### Run 2: BiLSTM, lr 5e-4, 40 epochs        (2026-12-01)
- Change from previous run: `optimizer.lr=5e-4`
- Why: step 2, learning-rate check
- Hardware: Mac M4 Pro (MPS); test on CPU    Commit: a8263df (clean; docs-only changes since Run 1)    Log dir: logs/rnn/mac_lstm_lr5e-4_40ep
- Command: scripts/run_experiment.sh rnn/mac_lstm_lr5e-4_40ep model=lstm trainer.max_epochs=40 optimizer.lr=5e-4
- Params: 5,712,291    Epochs: 40 (best: epoch 38)    Train time: 00:31
- val/CER: **64.84**    test/CER: 63.15
- Diagnosis / takeaway: left the plateau at about the same time but improved more slowly; 4.9 points worse than lr 1e-3.

### Run 3: BiLSTM, lr 2e-3, 40 epochs        (2026-12-01)
- Change from Run 1: `optimizer.lr=2e-3`
- Why: step 2, learning-rate check
- Hardware: Mac M4 Pro (MPS); test on CPU    Commit: a8263df (clean)    Log dir: logs/rnn/mac_lstm_lr2e-3_40ep
- Command: scripts/run_experiment.sh rnn/mac_lstm_lr2e-3_40ep model=lstm trainer.max_epochs=40 optimizer.lr=2e-3
- Params: 5,712,291    Epochs: 40 (best: epoch 1, i.e. nothing learned)    Train time: 00:31
- val/CER: **100.0**    test/CER: 100.0
- Diagnosis / takeaway: **never left the blank plateau** (train loss stuck around 3.2–3.7 for all 40 epochs). Too high a rate for the LSTM with CTC: the updates keep knocking it back to the "predict blank everywhere" solution.
- **Decision (val only):** keep **lr 1e-3** (59.90 beats 64.84 by 4.9 and 100.0 by 40). The 150-epoch final `rnn/mac_lstm_final_150ep` started automatically at 02:27 with lr 1e-3.

## Ideas not tried

## Final configuration
