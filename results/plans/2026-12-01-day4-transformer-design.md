# Day 4 design: Transformer family + chunked testing for every model

## Outcome (added Dec 3)

**Status: carried out as designed, with one ruling (chunk stride, below).**
- **Ladder at 40 epochs (Mac, val CER):** A plain 24.04 → B conv + Transformer 15.95 → **C conv + Conformer 13.07**. Each step was a real improvement by the 2-point rule.
- **Winner C got the finals:** Mac 12.78 val / 13.14 test; GCP 3 seeds **12.21 ± 0.16 / 13.90 ± 0.55**, the best model in the project. lr check on GCP (5e-4: 14.11, 2e-3: 14.33) kept 1e-3.
- **H3 refuted:** the Conformer beat every other architecture on every seed, on both machines. Plain attention (A) did badly, as H3 predicted, so the finding is "attention needs convolution on this little data".
- **Chunked testing:** done for every model; TDS chunked = full session exactly (21.44), RNN-type models differ by 0.3 on average (at most 1.2).
- **MPS checks:** all three variants matched CPU, including the Conformer's BatchNorm1d, so no `use_group_norm` switch was needed.
- **Step 5 of the run plan** (a longer run for A) was not needed: A left the blank plateau within 40 epochs.
- Full record: `results/04_transformer.md`, `results/comparison_gcp.md`.

Agreed on Dec 1 (my conversation with Claude). The spec this extends is [project_plan.md](../project_plan.md) (H3, section 5 "Transformer" knobs, C9, section 11 "Transformer test chunks").

## Intent

Add the fourth architecture (attention) and find out **what attention needs to work on this little data**. My goals: lowest achievable CER, try every reasonable variant, and be able to explain every concept to the professor.

## What I decided

1. **Try all three Transformer variants**, as a ladder where each step adds one thing:

   | Variant | Encoder | Question it answers |
   |---|---|---|
   | **A. Plain** | front end → linear → attention layers | Can attention alone learn this? (H3 predicts: poorly) |
   | **B. Conv + Transformer** | front end → 2 TDS blocks → 2× time downsample → attention layers | What does a local conv front end add? B vs the hybrid = attention vs recurrence with everything else equal |
   | **C. Conv + Conformer** | same as B but Conformer layers (conv inside each block) | What does convolution *inside* each attention layer add? |

2. **Only the winner gets the 150-epoch finals** (Mac + GCP). A, B, C are screened at 40 epochs; I saw no reason to run the others for 150 epochs. Same as LSTM vs GRU.
3. **Test every model both ways:** the existing full-session test (one pass over the 19-min session) *and* a new chunked test. Final checkpoints of TDS, LSTM and hybrid are re-tested chunked (no retraining). The Transformer can only be tested chunked.

## Approaches considered (for the variant choice)

- One variant only (B recommended first) — cheaper, but leaves "did we try everything" open.
- **All three as a ladder (chosen)** — ~1.5–2 h extra of 40-epoch runs, and a clearer story.
- Full 150-epoch finals for all three — I rejected this: the screening runs already pick the winner.

## Design (Claude's calls, correctable)

### Encoder: `TransformerEncoder` in `emg2qwerty/modules.py`
- Args: `conv_blocks` (list of TDS block channels, `[]` for A), `kernel_width=32`, `downsample`, `d_model`, `num_heads=4`, `num_layers`, `ffn_dim`, `dropout=0.1`, `layer_type: transformer | conformer`, `conformer_kernel=31`.
- Pipeline: optional TDS conv blocks → optional avg-pool downsample (same as the hybrid) → `Linear(num_features → d_model)` → sinusoidal positional encoding → layers.
  - `transformer`: `nn.TransformerEncoderLayer(norm_first=True)` (pre-LayerNorm: more stable, works without long warmup).
  - `conformer`: `torchaudio.models.Conformer` (installed, 2.3.0). It has no positional encoding of its own, so the sinusoidal one is added before it too.
- Implements `output_lengths()` (so CTC lengths are right) and exposes `downsample` (used by chunked testing).
- **No padding mask:** training windows are fixed-length; only a session's last window can be shorter. Cost if wrong: a few batches attend to padding.
- **Sizes (encoder params; TDS = 4.81M):**
  - A: d 256, ffn 1024, 6 layers → 4.94M.
  - B: 2 TDS blocks (2.41M) + d 256, ffn 1024, 3 layers → 4.98M.
  - C: 2 TDS blocks + Conformer d 224, ffn 896, 2 layers → 4.92M.
- Configs: `config/model/transformer.yaml` (A), `conv_transformer.yaml` (B), `conformer.yaml` (C). All with gradient clip 1.0, the same optimizer and schedule as every other model (lr 1e-3, 10-epoch warmup, cosine), and `full_session_test: false`.
- **MPS checks before any Mac run:** CPU-vs-MPS training-step equality (dropout off) for all three, and a dropout check like the LSTM's. Conformer's conv module uses BatchNorm1d, which is the same family as the earlier MPS bug. If it fails on MPS, use `use_group_norm=True` for C on **both** machines, so it stays one model.

### Chunked testing (all models): in `CTCModule`
- `chunked_emissions(inputs, window, stride)`: run overlapping windows of `window` spectrogram steps every `stride` steps (start offsets are multiples of the encoder's `downsample`). Every global emission step comes from the chunk where it is most central (boundaries at the midpoint of each overlap). Then decode the stitched emissions greedily, as now.
- **Defaults:** `window` 625 steps (5 s = the training input: 4 s window + 1 s padding), `stride` 500 (4 s, i.e. 0.5 s of overlap on each side).
- **Exactness check:** for TDS (each output only depends on a fixed window of inputs), chunked emissions must equal full-session emissions exactly. For the LSTM they will differ slightly, which is the point of measuring.
- **Config:** `test_chunking: {enabled, window, stride}` in `base.yaml`, and `full_session_test` (default true). `results.json` gets `test_chunked_cer` (+ metrics) next to `test_cer`.
- **Re-testing old finals:** `train=False checkpoint=...` with chunking on, through `scripts/run_experiment.sh` (run names `retest/<model>_chunked`).

## Run plan

1. Code + tests (TDD), MPS checks.
2. A, B, C at 40 epochs, split across Mac and GCP. The plan's "hybrid-first" ordering puts B and C on GCP after the current queue, and A on the Mac once the hybrid final finishes. Or as capacity frees up.
3. Winner: lr / warmup check (Transformers are warmup-sensitive), then 150-epoch finals (Mac + GCP).
4. Chunked re-test of TDS F2, LSTM F1 and the hybrid finals; both test columns in the comparison tables.
5. If A is still on the blank plateau at 40 epochs: report it, and give A one longer run so "slow start" isn't mistaken for "bad model" (C2 in the plan).

## Non-goals
- No padding masks, relative positional encoding or Conformer kernel tuning beyond the defaults (each could be an "ideas not tried" line).
- No change to how training or validation work.

## Anti-goals
- A Transformer number measured under different test conditions than the others without saying so (C9). This is the reason everything gets tested chunked.

## Ruling (Dec 1, during Task 4): chunk stride 250, not 500
- Re-testing the LSTM final chunked with window 625 / stride 500 gave test CER 23.00 vs 15.24 full-session (insertions 11.6 vs 2.6). Sweep on the same checkpoint: 1250/1000 → 15.39, 2500/2000 → 15.13, 625/375 → 15.52, **625/250 → 15.19**.
- Cause: a bidirectional model is unreliable within ~1 s of a window edge, so a 0.5 s margin keeps bad outputs. The number of seams is not the issue.
- Decision: **window 625 (= training input length, safe for the Transformer's positional encoding), stride 250** (1.5 s margins). TDS is unaffected (chunked = full exactly). Cost: 2.5× the test compute, a few minutes on CPU.
