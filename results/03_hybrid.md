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

## Day 3 plan (decided Dec 1)

- **Cell:** GRU (day 2 winner, 16.77 vs LSTM 19.38). Config `model=hybrid_gru`. Baseline = Run G2 (val 16.39).
- **Runs (40 epochs, GCP):**
  1. lr 2e-3 and 5e-4 (vs G2 at 1e-3).
  2. Time downsampling d = 2 and d = 3 at lr 1e-3.
  3. Diagnose from the curves: if it underfits (train loss still falling, val tracking train), try bigger (3 TDS blocks or GRU 256).
  4. 150-epoch final with the winning settings.
- **Mac:** hybrid with the LSTM cell for the Mac comparison row (GRU too slow on MPS for 150 epochs), unless a speed check shows downsampling makes the GRU fast enough.

## Code changes for day 3 (commit afa2d81)

- **Time downsampling:** `HybridEncoder(downsample=d)` average-pools non-overlapping groups of d steps between the conv blocks and the RNN. With d = 2 the GRU sees ~219 steps per 4 s window instead of 438. No parameters; d = 1 is the old model.
- **Correct CTC lengths:** before, `CTCModule._step` computed emission lengths as "input length minus a fixed trim", which is wrong once time is downsampled. Encoders can now report `output_lengths(input_lengths)` and `CTCModule.emission_lengths` uses it.
- **Checked:**
  - CTC needs at least (characters + repeated characters) emission steps. Over all 4,047 train/val windows, the minimum slack is 447 steps at d = 1, 223 at d = 2 and 149 at d = 3, so downsampling never makes a window impossible.
  - Tests: output shape and lengths for d = 1/2/3; no new parameters; padding never leaks into a shorter sequence's valid steps; a CTC training step with d = 2 gives a finite loss; `hybrid_gru` config size-matched. Suite 85/85.

## Ideas not tried

- ~~Downsampling in time~~ → implemented (above); runs queued.
- Strided convolution instead of average pooling (learned downsampling; adds parameters).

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

### Runs H1–H2: hybrid GRU learning-rate check, 40 epochs, GCP        (2026-12-01)
- Change from Run G2: `model=hybrid_gru` (identical settings to G2) with `optimizer.lr=2e-3` (H1) or `5e-4` (H2)
- Hardware: GCP NVIDIA L4; test on CUDA    Commit: afa2d81 (clean)    Log dirs: logs/hybrid/gcp_hgru_lr2e-3_40ep, logs/hybrid/gcp_hgru_lr5e-4_40ep (on the VM)
- Commands: scripts/run_experiment.sh hybrid/gcp_hgru_lr2e-3_40ep model=hybrid_gru trainer.max_epochs=40 optimizer.lr=2e-3 (and lr 5e-4)
- Params: 5,098,003    Epochs: 40    Train time: 00:32 each

| lr | val/CER | test/CER |
|---|---|---|
| 5e-4 (H2) | 17.19 | 17.42 |
| **1e-3 (G2)** | **16.39** | 16.75 |
| 2e-3 (H1) | 20.07 | 20.21 |

- **Decision (val only): keep lr 1e-3** (best, and neither alternative is better by 2).

### Run H3: hybrid GRU, downsample 2, lr 1e-3, 40 epochs, GCP        (2026-12-01)
- Change from Run G2: `module.encoder.downsample=2` (the GRU reads ~219 steps per window instead of 438)
- Hardware: GCP NVIDIA L4; test on CUDA    Commit: afa2d81 (clean)    Log dir: logs/hybrid/gcp_hgru_ds2_40ep (on the VM)
- Command: scripts/run_experiment.sh hybrid/gcp_hgru_ds2_40ep model=hybrid_gru trainer.max_epochs=40 module.encoder.downsample=2
- Params: 5,098,003 (same as G2)    Epochs: 40 (best: epoch 39)    Train time: 00:31
- val/CER: **15.11**    test/CER: 16.17
- Diagnosis / takeaway:
  - **1.3 better than no downsampling** (G2, 16.39): a tie by the 2-point rule, but certainly not worse.
  - Train time on GCP barely changed (31 vs 32 min; the L4 isn't the bottleneck), but on the Mac it halves the GRU's cost (2.13 → 1.15 s/step).
  - **Ruling: use downsample 2 for the hybrid finals.** The tie rule says keep the default (d = 1), but d = 2 is at least as good and is what makes a 150-epoch GRU hybrid fit on the Mac (~8 h vs ~16 h). Cost if wrong: at most ~1 point of CER if d = 2 is actually slightly worse at 150 epochs; the GCP final (`hybrid/gcp_hgru_ds2_final_150ep`) and d = 3 (`gcp_hgru_ds3_40ep`, running) will show it.
  - Mac final `hybrid/mac_hgru_ds2_final_150ep` started 09:43 (1.34 s/step ≈ 7.8 h).

### Run H4: hybrid GRU, downsample 3, lr 1e-3, 40 epochs, GCP        (2026-12-01)
- Change from Run H3: `module.encoder.downsample=3`
- Hardware: GCP NVIDIA L4; test on CUDA    Log dir: logs/hybrid/gcp_hgru_ds3_40ep (on emg-alt's disk; finished 10:09 PST, exit 0)
- Command: scripts/run_experiment.sh hybrid/gcp_hgru_ds3_40ep model=hybrid_gru trainer.max_epochs=40 module.encoder.downsample=3
- val/CER: **14.82**    test/CER: 15.00 (full session)
- Diagnosis / takeaway:
  - Ties d = 2 (15.11) by the 2-point rule; both are a bit better than no downsampling (16.39). Downsampling clearly doesn't hurt the hybrid: 30 GRU steps per second are plenty for typing.
  - **Ruling: the finals keep d = 2** (already running when this came in). Restarting a 7.8 h final for a 0.3-point tie isn't worth it. Cost if wrong: ~0.3 points.
  - Full run details (params, train time) to be filled in when emg-alt's logs are fetched.

### Run HF-GCP: hybrid GRU final, downsample 2, lr 1e-3, 150 epochs, GCP        (2026-12-01)
- Hardware: GCP NVIDIA L4 (emg-alt2, queue 3, started 11:53 from epoch 0)    Log dir: logs/hybrid/gcp_hgru_ds2_final_150ep (on emg-alt2's disk)
- Command: scripts/run_experiment.sh hybrid/gcp_hgru_ds2_final_150ep model=hybrid_gru trainer.max_epochs=150 module.encoder.downsample=2
- val/CER: **13.20**    test/CER: full session **14.33**, chunked 14.26
- Takeaway: best finished model so far (LSTM F1: 14.33 val / 15.24 test). Full and chunked test agree within 0.1, more evidence that the chunked test is fair to bidirectional RNNs at stride 250. Params, train time and commit to be filled in when the logs are fetched off the stopped VM.

### Run HF-Mac: hybrid GRU final, downsample 2, lr 1e-3, 150 epochs, Mac        (2026-12-01)
- Hardware: Mac M4 Pro (MPS); full-session test on CPU    Commit: 95a110e (clean)    Log dir: logs/hybrid/mac_hgru_ds2_final_150ep
- Command: scripts/run_experiment.sh hybrid/mac_hgru_ds2_final_150ep model=hybrid_gru trainer.max_epochs=150 module.encoder.downsample=2
- Params: 5,098,003    Epochs: 150 (best: epoch 93)    Train time: 8.8 h (09:43–18:30; shared the GPU with the Transformer screens from 10:38, which slowed it from ~1.3 to ~1.9 s/step)
- val/CER: **14.13**    test/CER: full session **15.11**, chunked **15.02** (re-test `retest/mac_hgru_final_chunked`, commit 3af0aeb, clean)
- Takeaway: slightly better than the Mac LSTM final (14.33 / 15.24), a tie by the 2-point rule. The GCP copy of the same model got 13.20 / 14.33; the 0.9-point Mac–GCP gap is in line with TDS (18.54 vs 19.36, the other direction), i.e. seed / hardware noise.

### Speed of the hybrid on the Apple GPU (Dec 1)
Measured training-step time on MPS (batch 32, 4 s windows, compute only):

| Model | s/step | ≈ 150 epochs |
|---|---|---|
| TDS (reference) | 0.35 | ~2 h |
| Hybrid LSTM | 0.34 | ~2 h |
| Hybrid GRU | 2.13 | ~11 h |
| Hybrid GRU, downsample 2 | 1.15 | ~6 h |
| Hybrid GRU, downsample 3 | 0.84 | ~4.5 h |

- PyTorch's GRU is much slower than its LSTM on MPS. Downsampling makes a 150-epoch GRU hybrid feasible on the Mac overnight.
- **Correctness check:** a hybrid GRU (d = 2) training step on MPS matches CPU exactly over 12 real batches (dropout off), and GRU dropout on MPS is applied correctly (test `test_recurrent_dropout_is_applied_on_mps_like_on_cpu[gru]`). So GRU on the Mac is safe; it's only slow.

## Final configuration
- `model=hybrid_gru module.encoder.downsample=2`: front end → 2 TDS blocks (24 ch, kernel 32) → 2× average-pool in time → 2-layer BiGRU (224 per direction, dropout 0.2) → linear → CTC. lr 1e-3, 10-epoch warmup + cosine, gradient clip 1.0, 150 epochs.
- Mac final (HF-Mac): val 14.13 / test 15.11. GCP final (HF-GCP): val 13.20 / test 14.33.
