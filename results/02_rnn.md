# Architecture 2: Recurrent encoder (bidirectional LSTM / GRU)

The plan and decision rules are in [project_plan.md](project_plan.md); the design was agreed Nov 30.

- **Selection** uses `val/CER` only.
- **Gaps:** ≥ 2.0 points is a real difference; anything smaller is a tie.
- **Tuning runs** are 40 epochs (the lesson from TDS Runs 3–5).
- **Size:** size-matched first; try bigger only if it underfits (my decision, Nov 30).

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

> **Runs 1–3 are affected by the MPS LSTM dropout bug** (found Dec 1; see "MPS LSTM dropout bug" below). On the Apple GPU, PyTorch 2.3's LSTM silently skipped the dropout between layers, so these runs trained without regularization. Kept as a record; not used for the comparison. The lr decision is redone on GCP for the winning cell.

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
- **Decision (val only, at the time):** keep **lr 1e-3** (59.90 beats 64.84 by 4.9 and 100.0 by 40). The 150-epoch final `rnn/mac_lstm_final_150ep` started automatically at 02:27 with lr 1e-3.

### Run F0: BiLSTM 150-epoch final, Mac, WITH the dropout bug        (2026-12-01)
- Change from Run 1: `trainer.max_epochs=150`
- Hardware: Mac M4 Pro (MPS); test on CPU    Commit: a8263df (clean)    Log dir: logs/rnn/mac_lstm_final_150ep
- Command: scripts/run_experiment.sh rnn/mac_lstm_final_150ep model=lstm trainer.max_epochs=150 optimizer.lr=1e-3
- Params: 5,712,291    Epochs: 150 (best: epoch 136)    Train time: 01:59
- val/CER: **22.84**    test/CER: 23.10
- Diagnosis / takeaway: **affected by the dropout bug**; superseded by Run F1. Worse than GCP's 40-epoch LSTM (19.38), which is what exposed the bug.

### Run G1: BiLSTM, lr 1e-3, 40 epochs, GCP        (2026-12-01)
- Change from Run 1: same settings on GCP (NVIDIA L4, g2-standard-8, `num_workers=8`); cuDNN applies dropout correctly
- Why: step 1 of the run order, LSTM vs GRU on the same hardware
- Hardware: GCP NVIDIA L4; test on CUDA    Commit: fbf0298 (clean)    Log dir: logs/rnn/gcp_lstm_40ep (on the VM; copied back at the end)
- Command: scripts/run_experiment.sh rnn/gcp_lstm_40ep model=lstm trainer.max_epochs=40
- Params: 5,712,291    Epochs: 40 (best: epoch 39)    Train time: 00:32
- val/CER: **19.38**    test/CER: 20.08
- Diagnosis / takeaway: left the blank plateau at about epoch 10 (Mac Run 1: epoch 24) and reached train loss 0.6 (Mac: 1.8). Beats GCP TDS at 40 epochs (21.95) by 2.6.

### Run G2: BiGRU, lr 1e-3, 40 epochs, GCP        (2026-12-01)
- Change from Run G1: `model=gru` (3 × 300 BiGRU, dropout 0.2, clip 1.0)
- Why: step 1, LSTM vs GRU
- Hardware: GCP NVIDIA L4; test on CUDA    Commit: fbf0298 (clean)    Log dir: logs/rnn/gcp_gru_40ep (on the VM)
- Command: scripts/run_experiment.sh rnn/gcp_gru_40ep model=gru trainer.max_epochs=40
- Params: 5,639,035    Epochs: 40 (best: epoch 34)    Train time: 00:33
- val/CER: **16.77**    test/CER: 16.27
- Diagnosis / takeaway:
  - **GRU beats LSTM by 2.6 points** (16.77 vs 19.38), past the 2-point bar. Already better at 40 epochs than the TDS 150-epoch final (18.54, Mac).
  - **Decision (val only): GRU is the recurrent winner.** Its lr check (5e-4, 2e-3 at 40 epochs) is queued on GCP; GRU trains ~12× slower on the Apple GPU, so its runs stay on GCP.

### MPS LSTM dropout bug (found 2026-12-01)
- **Symptom:** identical 40-epoch LSTM runs: Mac val 59.90 (Run 1) vs GCP 19.38 (Run G1).
- **Ruled out:**
  - LSTM forward and gradients on MPS vs CPU at training sizes (T = 50/500, batch 32, 1 or 3 layers): relative error ≤ 2.5e-6.
  - Gradient-norm clipping on MPS: same norm and same scale as CPU.
  - **Whole training step** (real batches, CTC loss, Adam, clipping) from identical weights for 25 steps with dropout off: **CPU and MPS losses identical** to 2 decimals, for LSTM and TDS.
- **Cause:** with `dropout=0.2`, the LSTM's train-mode output on CPU differs from eval-mode output by 31% (dropout working); **on MPS it differs by 0%.** PyTorch 2.3's MPS LSTM ignores inter-layer dropout. GRU on MPS applies it correctly.
- **Fix (commit 812dd0c):** `RecurrentEncoder.layerwise_forward`. On MPS in training, run the layers one at a time with the fused module's own weights and apply dropout between them; checkpoints unchanged. Tests: layer-wise = fused without dropout; dropout applied on CPU and on MPS like CPU; state-dict keys unchanged. Suite 76/76.
- **Affected:** Mac LSTM Runs 1–3 and F0. Not affected: TDS (no dropout), anything on GCP.
- **Correction (Dec 2): the bug is worse than "dropout ignored".** The dropout-off control on GCP (`rnn/gcp_lstm_nodropout_40ep`, below) got 20.65, only 1.3 worse than with dropout, so missing dropout can't explain the Mac's 59.9. Re-test (3-layer BiLSTM, hidden 128, dropout 0.2, T = 200, batch 32, PyTorch 2.3):
  - with **gradients off** (how the first check above was run), MPS train mode = the correct no-dropout output (dropout just skipped);
  - with **gradients on** (every real training step), MPS output is **390% off** the correct no-dropout output, **4.3× its norm**, and identical on every call (no randomness). CPU with dropout: 20% off, norm ratio ~1, random. (2 layers, p = 0.5: 51% off.)
  - So the Mac LSTM trained on corrupted activations and gradients. GRU on MPS behaves normally (random, norm ratio 1.05).
  - **The fix is unaffected:** with `layerwise_forward`, the encoder on MPS is 19.6% off the no-dropout output with norm ratio 1.02 (CPU: 19.7%), random per call; and the fixed Mac LSTM (Run 4, 20.23) matches GCP (19.38).
  - Lesson: our original diagnosis tested the symptom under the wrong condition (no_grad); the control run caught it.

### Run G5: BiLSTM without dropout (control), lr 1e-3, 40 epochs, GCP        (2026-12-01, queue 3 on emg-alt2; fetched Dec 2)
- Change from Run G1: `module.encoder.dropout=0.0`
- Hardware: GCP L4    Commit: a69376e (clean)    Log dir: logs/rnn/gcp_lstm_nodropout_40ep (copied to `logs/fetched/emg-alt2/` from the stopped VM's disk)
- Command: scripts/run_experiment.sh rnn/gcp_lstm_nodropout_40ep model=lstm trainer.max_epochs=40 module.encoder.dropout=0.0
- Epochs: 40 (best: epoch 39)    Train time: 32 min
- val/CER: **20.65**    test/CER: 21.46 full, 21.27 chunked
- Takeaway: dropout helps the BiLSTM by 1.3 points (G1 19.38), a tie by the 2-point rule. It disproves "missing dropout" as the cause of the Mac's 59.9 (see the correction above).

### Run 4: BiLSTM, lr 1e-3, 40 epochs, Mac, WITH the dropout fix        (2026-12-01)
- Change from Run 1: commit 812dd0c (MPS dropout fix); otherwise identical
- Why: confirm the fix
- Hardware: Mac M4 Pro (MPS); test on CPU    Commit: 812dd0c (clean)    Log dir: logs/rnn/mac_lstm_dropfix_40ep
- Command: scripts/run_experiment.sh rnn/mac_lstm_dropfix_40ep model=lstm trainer.max_epochs=40
- Params: 5,712,291    Epochs: 40 (best: epoch 35)    Train time: 00:32
- val/CER: **20.23**    test/CER: 20.40
- Diagnosis / takeaway: **fix confirmed**: 59.90 → 20.23, within 0.9 of GCP Run G1 (19.38). The Mac LSTM 150-epoch final is rerun with the fix (`rnn/mac_lstm_dropfix_final_150ep`, started 05:04) as the Mac's recurrent entry (GRU is too slow on MPS for 150 epochs).
- A dropout-off LSTM control (`rnn/gcp_lstm_nodropout_40ep`) is queued on GCP to measure directly how much the dropout matters.

### Run F1: BiLSTM 150-epoch final, Mac, WITH the dropout fix        (2026-12-01)
- Change from Run 4: `trainer.max_epochs=150` (lr 1e-3)
- Why: the Mac's recurrent entry in the comparison table (GRU is too slow on MPS for 150 epochs)
- Hardware: Mac M4 Pro (MPS); test on CPU    Commit: 812dd0c (clean)    Log dir: logs/rnn/mac_lstm_dropfix_final_150ep
- Command: scripts/run_experiment.sh rnn/mac_lstm_dropfix_final_150ep model=lstm trainer.max_epochs=150
- Params: 5,712,291    Epochs: 150 (best: epoch 133)    Train time: 01:59
- val/CER: **14.33**    test/CER: 15.24 (recorded, not used for decisions)
- Error breakdown (val): insertions 3.54, deletions 1.35, substitutions 9.44
- Diagnosis / takeaway:
  - **Beats the TDS final by 4.2 points** (18.54, Run F2 in `01_tds.md`) on the same machine with a similar size (5.71M vs 5.29M). Supports H1 (a recurrent model beats TDS).
  - **The dropout bug cost 8.5 points** at 150 epochs (F0 22.84 → F1 14.33).
  - The test gap is small (+0.9; TDS +2.9): seeing the whole window in both directions may make the LSTM less sensitive to the full-session test input.
  - Best epoch 133 of 150: still slowly improving near the end.
- **Chunked re-test** (`retest/lstm_final_chunked_s250`, commit c2378c4): test/CER full **15.24**, chunked **15.19** (window 625, stride 250). With the first setting (stride 500, `retest/lstm_final_chunked`) it was 23.00, which is how the chunk-margin problem was found (`04_transformer.md`).

## Ideas not tried

## Final configuration

### Runs G3–G4: GRU learning-rate check, 40 epochs, GCP        (2026-12-01, queue 3 on emg-alt2)
| lr | val/CER | test/CER full | test/CER chunked |
|---|---|---|---|
| 5e-4 | 16.24 | 16.45 | 16.47 |
| 1e-3 (G2) | see G2 | | |
| 2e-3 | 25.68 | 27.25 | 24.47 |
- 2e-3 is clearly too high. 5e-4 vs 1e-3 is compared against G2 by the 2-point rule; params and timing to be filled in when the logs are fetched.
- The LSTM no-dropout control is Run G5 (fetched Dec 2): 20.65.

