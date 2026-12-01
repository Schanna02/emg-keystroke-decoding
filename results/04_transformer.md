# Architecture 4: Transformer family (attention)

The design was agreed with Samir on Dec 1: [plans/2026-12-01-day4-transformer-design.md](plans/2026-12-01-day4-transformer-design.md); implementation plan in [plans/2026-12-01-day4-transformer.md](plans/2026-12-01-day4-transformer.md). Hypothesis H3 ([project_plan.md](project_plan.md)): the Transformer doesn't beat the others on this amount of data.

- **Selection** uses `val/CER` only; **≥ 2.0 points** is a real difference.
- **Screening:** all three variants at 40 epochs; **only the winner gets the 150-epoch finals** (Samir: "why would we do the others also").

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

## Ideas not tried
- Relative positional encoding (Conformer papers use it; torchaudio's Conformer has none, so we add sinusoidal positions).
- Padding masks; longer warmup for A if it is slow to start.

## Final configuration
