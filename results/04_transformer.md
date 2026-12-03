# Architecture 4: Transformer family (attention)

I agreed the design on Dec 1: [plans/2026-12-01-day4-transformer-design.md](plans/2026-12-01-day4-transformer-design.md); implementation plan in [plans/2026-12-01-day4-transformer.md](plans/2026-12-01-day4-transformer.md). Hypothesis H3 ([project_plan.md](project_plan.md)): the Transformer doesn't beat the others on this amount of data.

- **Selection** uses `val/CER` only; **≥ 2.0 points** is a real difference.
- **Screening:** all three variants at 40 epochs; **only the winner gets the 150-epoch finals** (my call: once the screens pick a winner, 150-epoch runs on the others add nothing).

## Design: a ladder where each step adds one thing

| Variant | Config | Encoder | Encoder params (TDS 4.81M) | Question it answers |
|---|---|---|---|---|
| **A. Plain** | `model=transformer` | front end → linear → 6 pre-LN attention layers (d 256, 4 heads, ffn 1024) | 4,935,936 (+2.6%) | Can attention alone learn this? |
| **B. Conv + Transformer** | `model=conv_transformer` | 2 TDS blocks → 2× time downsample → 3 attention layers (d 256) | 4,972,080 (+3.4%) | What does a conv front end add? (B vs the hybrid = attention vs recurrence) |
| **C. Conv + Conformer** | `model=conformer` | 2 TDS blocks → 2× downsample → 2 Conformer layers (d 224, ffn 896, conv kernel 31) | 4,913,104 (+2.1%) | What does convolution inside every attention block add? |

- All: sinusoidal positional encoding, dropout 0.1, gradient clip 1.0, same optimizer and schedule as every model (Adam lr 1e-3, 10-epoch warmup, cosine).
- **No padding mask:** training windows are fixed-length (only a session's last window can be shorter).
- **Tested chunked only** (`full_session_test: false`): attention over a whole ~19-min session (~141k steps) doesn't fit in memory.
- **Apple GPU checks (before any Mac run):** three Adam steps from identical weights match CPU for A, B and C (including the Conformer's BatchNorm1d), and dropout is applied like on CPU (tests in `modules_test.py`). After two silent MPS bugs, every new layer type is checked first.
- **Mac speed** (compute only, measured while the hybrid final shared the GPU): A 0.60 s/step, B 0.38, C 0.39.

## Chunked testing (every model)

- **What:** `CTCModule.chunked_emissions` runs the model on overlapping windows and takes each output step from the window in which it is most central. `results.json` now has `test_cer` (full session, one pass) and `test_chunked_cer`.
- **Exactness check:** for TDS, where each output only depends on a fixed window of inputs, chunked must equal full exactly. Re-test of TDS F2: **full 21.44, chunked 21.44**, val 18.54 reproduced.

### Choosing the chunk settings (Dec 1)
The first setting (window 625 = 5 s, the training input length; stride 500, so 0.5 s margins) gave the LSTM final a chunked test CER of **23.00 vs 15.24** full-session. Insertions went 2.6 → 11.6.

Sweep on the same checkpoint (LSTM F1, `rnn/mac_lstm_dropfix_final_150ep`):

| Window (steps) | Stride | Margin each side | test CER | Insertions |
|---|---|---|---|---|
| 625 | 500 | 0.5 s | 23.00 | 11.56 |
| 625 | 375 | 1.0 s | 15.52 | 2.96 |
| **625** | **250** | **1.5 s** | **15.19** | 2.70 |
| 1250 | 1000 | 1.0 s | 15.39 | 2.62 |
| 2500 | 2000 | 2.0 s | 15.13 | 2.68 |
| 5000 | 4000 | 4.0 s | 15.19 | 2.68 |
| (full session) | | | 15.24 | |

- **Cause:** a bidirectional model's outputs are unreliable within about 1 s of a window's edge (it hasn't seen enough context on that side), and those edge outputs produce extra characters. The margin matters, not the number of seams.
- **Decision (ruling):** **window 625, stride 250.** It keeps the training length (important for the Transformer's positional encoding) and matches the full pass on both TDS and LSTM. Cost: 2.5× the test compute (minutes on CPU).

## Runs

All three 40-epoch screens run on the Mac (M4 Pro, MPS), sharing the GPU with the hybrid GRU final. Test is chunked only (window 625, stride 250); per the 2-point rule only val/CER is used for decisions.

### Run T1 (B): conv + Transformer, lr 1e-3, 40 epochs, Mac        (2026-12-01)
- Config: `model=conv_transformer` (2 TDS blocks → 2× downsample → 3 pre-LN Transformer layers, d 256)
- Commit: d2dc7cb (clean)    Log dir: logs/transformer/mac_conv_transformer_40ep
- Command: scripts/run_experiment.sh transformer/mac_conv_transformer_40ep model=conv_transformer trainer.max_epochs=40
- Params: 5,403,859    Epochs: 40 (best: epoch 39)    Train time: 00:37 (10:38–11:16)
- val/CER: **15.95**    test/CER: chunked 17.22
- Takeaway: **ties the hybrid GRU** (H3, 15.11, same conv front end and downsample). With everything else equal, attention ≈ recurrence here. Still improving at epoch 39.

### Run T2 (C): conv + Conformer, lr 1e-3, 40 epochs, Mac        (2026-12-01)
- Config: `model=conformer` (2 TDS blocks → 2× downsample → 2 Conformer layers, d 224, kernel 31)
- Commit: a69376e (clean)    Log dir: logs/transformer/mac_conformer_40ep
- Command: scripts/run_experiment.sh transformer/mac_conformer_40ep model=conformer trainer.max_epochs=40
- Params: 5,341,715    Epochs: 40 (best: epoch 37)    Train time: 00:38 (11:16–11:54)
- val/CER: **13.07**    test/CER: chunked 14.50
- Takeaway: **best 40-epoch result of the project.** 2.9 better than B (a real difference by the 2-point rule) and 2.0 better than the hybrid (borderline). Convolution inside each attention block is what helps: local patterns from the conv module + long-range context from attention.

### Run T3 (A): plain Transformer, lr 1e-3, 40 epochs, Mac        (2026-12-01)
- Config: `model=transformer` (front end → linear → 6 pre-LN layers, d 256, no conv, no downsample)
- Commit: a69376e (clean)    Log dir: logs/transformer/mac_transformer_40ep
- Command: scripts/run_experiment.sh transformer/mac_transformer_40ep model=transformer trainer.max_epochs=40
- Params: encoder 4,935,936    Epochs: 40 (best: epoch 37)    Train time: 10.4 h (11:54–22:19), shared the GPU with the hybrid and Conformer finals the whole time (~15 min/epoch while shared)
- val/CER: **24.04**    test/CER: chunked 24.92
- Takeaway:
  - **Worst of the three by far** (B 15.95, C 13.07), and worse than the TDS baseline at 40 epochs. Supports H3: attention alone, without a local conv front end, struggles on ~3 h of data.
  - Slow start: val CER stayed at 100% (blank plateau) until about epoch 10, then fell steadily; still improving at the end. It did leave the plateau, so the design's "one longer run if still on the plateau" isn't triggered. A longer run might close some of the gap, but not 11 points.
  - Also the most expensive: 6 layers of attention over all ~625 steps vs 2–3 layers over ~300 for B and C.

### Winner and finals (decided Dec 1, ~18:45)
- **Winner: C (conv + Conformer).** 13.07 vs B 15.95 (≥ 2 points). A was at 29.97 by epoch 26, far behind.
- **Ruling: the Mac 150-epoch final starts now at the default lr 1e-3, before the lr check.** The lr check (5e-4 / 2e-3) is queued on GCP, but GCP has had no L4s since 18:04, and the Mac GPU is free now that the hybrid final is done. Every other architecture kept lr 1e-3 after its check (TDS, GRU, hybrid). Cost if wrong: if an lr check wins by ≥ 2 points, the Mac final is re-run at that lr (~2–3 h).
- Mac final: `transformer/mac_conformer_final_150ep` (started ~18:45, shares the GPU with A until A finishes). GCP final: `transformer/gcp_conformer_final_150ep` in queue 4.

### Runs T4–T5: Conformer learning-rate check, 40 epochs, GCP        (2026-12-01, queue 4 on emg-alt3)
| lr | val/CER | test/CER chunked | Where |
|---|---|---|---|
| 5e-4 | 14.11 | 14.44 | GCP L4 |
| 1e-3 (T2) | 13.07 | 14.50 | Mac |
| 2e-3 | 14.33 | 14.74 | GCP L4 |
- **lr 1e-3 stays.** Neither alternative beats it (both are about 1 point worse on val, a tie by the 2-point rule, and the default wins ties). So the ruling to start the Mac final at 1e-3 before the check holds; no re-run needed. Caveat: 1e-3 was measured on the Mac, the others on GCP (Mac–GCP noise has been ~1 point).
- GCP final `transformer/gcp_conformer_final_150ep` started 20:23 at lr 1e-3.

### Run TF-Mac: conv + Conformer final, lr 1e-3, 150 epochs, Mac        (2026-12-01)
- Commit: 77376b9 (clean)    Log dir: logs/transformer/mac_conformer_final_150ep
- Command: scripts/run_experiment.sh transformer/mac_conformer_final_150ep model=conformer trainer.max_epochs=150
- Params: 5,341,715    Epochs: 150 (best: epoch 138)    Train time: 3.5 h (18:35–22:05; shared the GPU with screen A)
- val/CER: **12.78**    test/CER: chunked **13.14** (no full-session test: attention over 19 min doesn't fit)
- Takeaway: **best model of the project on the Mac**, 1.35 val / 1.9 test better than the hybrid GRU (14.13 / 15.02 chunked) — just under the 2-point bar, so "best, but not decisively" until the GCP seeds. Only ~0.3 better than its own 40-epoch screen (13.07): the Conformer learns fast and gains little from longer training.

### Run TF-GCP: conv + Conformer final, lr 1e-3, 150 epochs, GCP        (2026-12-01)
- Hardware: GCP L4 (emg-alt3, queue 4)    Commit: dec0783 (clean)    Log dir: logs/transformer/gcp_conformer_final_150ep (on emg-alt3)
- Command: scripts/run_experiment.sh transformer/gcp_conformer_final_150ep model=conformer trainer.max_epochs=150
- Epochs: 150 (best: epoch 123)    Train time: 1.8 h
- val/CER: **12.07**    test/CER: chunked **13.49**
- Takeaway: best GCP model too (hybrid GCP final 13.20 / 14.33). Mac and GCP agree within 0.7 val / 0.35 test.

## Ideas not tried
- Relative positional encoding (Conformer papers use it; torchaudio's Conformer has none, so we add sinusoidal positions).
- Padding masks; longer warmup for A if it is slow to start.

## Final configuration
