# Day 4: Transformer family + chunked testing — Implementation Plan

## Outcome (added Dec 3)

**Status: all four tasks done Dec 1** (commits 368a590, 40a25a6, a609239, c2378c4; suite 110 passed). I didn't tick the checkboxes as I went; the results and rulings are in `results/04_transformer.md` and the change log in `project_plan.md`.
- **Task 1 (chunked test):** done. The default stride was changed from 500 to 250 by measurement (ruling at the end of this file).
- **Task 2 (TransformerEncoder A/B/C):** done; all three within 4% of the TDS encoder size.
- **Task 3 (MPS checks):** passed for all three, so the Conformer keeps BatchNorm on both machines.
- **Task 4 (operations):** re-tests done (TDS 21.44 = full; LSTM 15.19 chunked vs 15.24 full). **Change:** the screens ran on the Mac, not GCP, because the GCP login expired and every zone was out of L4s; this also put the whole ladder on one machine. Branch pushed Dec 1.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Add three size-matched Transformer encoders (plain, conv + Transformer, conv + Conformer), and add a chunked test pass that every model is evaluated with, next to the existing full-session test.

**Architecture:** `TransformerEncoder` plugs into `CTCModule` like every other encoder (`out_features`, `output_lengths`, `downsample`). `CTCModule` gets chunked emissions for the test step, switched on by an attribute that `train.py` sets from the `test_chunking` config. It then runs a second test pass, and its metrics go into `results.json` as `test_chunked_*`.

**Tech Stack:** PyTorch 2.3, torchaudio 2.3 (`torchaudio.models.Conformer`), PyTorch Lightning 1.8.6, Hydra 1.3.

**Spec:** [2026-12-01-day4-transformer-design.md](2026-12-01-day4-transformer-design.md) (from [project_plan.md](../project_plan.md)).

## Global Constraints

- Encoder parameter counts are within 15% of TDS's encoder (4,810,848), checked by tests like the existing ones.
- Chunk defaults: `window: 625`, `stride: 500` (spectrogram steps at 125 Hz).
- Chunk start offsets are multiples of the encoder's `downsample` (attribute, default 1 when missing).
- `full_session_test: true` by default; `false` in the three Transformer configs.
- Optimizer and schedule unchanged (lr 1e-3, 10-epoch warmup, cosine); `trainer.gradient_clip_val: 1.0` in the Transformer configs.
- Existing checkpoints and configs keep working (no state-dict key changes in existing modules).
- Tests run with `PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m pytest -q emg2qwerty/tests/ --ignore=emg2qwerty/tests/decoder_test.py`.

## Review Focus

1. **A session shorter than one window** (or the last chunk only partly filled): the chunked pass must still cover every emission step exactly once. Pinned by `test_chunked_emissions_cover_short_and_ragged_inputs`.
2. **An encoder with downsampling** (hybrid d = 2, conv-Transformer): global emission indices must line up across chunks. Pinned by `test_chunked_emissions_equal_full_for_receptive_field_models[hybrid_ds2_conv_only]`, which uses the conv part only so the result must be exact.
3. **`full_session_test: false`:** `results.json` must still be written, with `test_cer: null`, and `format_entry` must not crash on it. Pinned by `test_format_entry_handles_missing_full_test`.
4. **Re-testing an old checkpoint** (`train=False checkpoint=...`): must produce `results.json` with both test numbers and `train_seconds 0`. Checked by running it on TDS F2 (Task 4).
5. **MPS correctness of the new layers** (attention, Conformer's BatchNorm1d and depthwise conv): CPU-vs-MPS training-step equality before any Mac run (Task 3).

---

### Task 1: Chunked test pass for every model

**Files:**
- Modify: `emg2qwerty/lightning.py` (CTCModule: `chunked_emissions`, `test_step`), `emg2qwerty/train.py` (second test pass), `emg2qwerty/run_record.py` (`build_results`, `format_entry`), `config/base.yaml`
- Test: `emg2qwerty/tests/lightning_test.py`, `emg2qwerty/tests/run_record_test.py`

**Interfaces:**
- Produces: `CTCModule.chunked_emissions(inputs: Tensor (T, N, ...), window: int, stride: int) -> Tensor (T_out, N, C)` where `T_out == emission_lengths(T)`; `CTCModule.test_chunking: tuple[int, int] | None` (default None; when set, `_step("test")` uses chunked emissions); `build_results(..., test_metrics: list | None, test_chunked_metrics: list | None = None)`, giving keys `test_cer` (None if no full test), `test_chunked_cer`, `test_chunked_metrics`.
- Config: `full_session_test: true`, `test_chunking: {enabled: true, window: 625, stride: 500}` in `base.yaml`.

- [x] **Step 1: Write failing tests** in `lightning_test.py`:
  - `test_chunked_emissions_equal_full_for_receptive_field_models[tds]` and `[hybrid_ds2_conv_only]`: for a TDS module, and for a CTCModule whose encoder is a test-only `ConvPoolEncoder` (defined in `lightning_test.py`: 2 TDS blocks then the hybrid's avg-pool with `downsample=2`, exposing `out_features`, `downsample`, `output_lengths`; built through its dotted `_target_`), in eval mode with T = 1,700: `chunked_emissions(x, 625, 500)` equals `model(x)` (`assert_close`, atol 1e-5).
  - `test_chunked_emissions_cover_short_and_ragged_inputs`: TDS module, T ∈ {300 (< window), 625, 1,234}: output shape equals the full-forward shape.
  - `test_test_step_uses_chunking_when_set`: setting `module.test_chunking = (625, 500)` makes `_step("test", batch)` call `chunked_emissions` (check via the loss being finite and equal to the full-pass loss for TDS within 1e-4).
  In `run_record_test.py`: `test_build_results_records_chunked_test` (keys `test_chunked_cer`, `test_chunked_metrics`) and `test_format_entry_handles_missing_full_test` (`test_metrics=None` → `test_cer` None; the entry shows "test/CER: n/a" and the chunked number).
- [x] **Step 2: Run them**, expect FAIL (no `chunked_emissions`, `build_results` signature).
- [x] **Step 3: Implement.** Algorithm for `chunked_emissions` (the part the tests don't fully pin):
  ```text
  d = getattr(encoder, "downsample", 1); stride, window rounded down to multiples of d
  offsets = 0, stride, 2*stride, ... while offset + window < T; then one last chunk at max(0, T - window) rounded down to a multiple of d (if not already included)
  for each chunk: e_k = model(inputs[o_k : o_k + window]); global start g_k = o_k // d; length n_k
  owned range of chunk k: [lo_k, hi_k) with lo_0 = 0, hi_last = G (= emission_lengths(T)),
      boundary between k and k+1 = (g_k + n_k + g_{k+1}) // 2   (midpoint of the overlap)
  output[lo_k:hi_k] = e_k[lo_k - g_k : hi_k - g_k]
  ```
  `train.py`: if `config.full_session_test`, run the existing test; if `config.test_chunking.enabled`, set `module.test_chunking = (window, stride)` and run `test_trainer.test` again; pass both to `build_results`. `format_entry` prints `test/CER (full session)` and `test/CER (chunked)`.
- [x] **Step 4: Run the full suite**, expect all pass.
- [x] **Step 5: Commit** ("Chunked test pass for every model").

### Task 2: TransformerEncoder (A, B, C) and configs

**Files:**
- Modify: `emg2qwerty/modules.py` (new `SinusoidalPositionalEncoding`, `TransformerEncoder`)
- Create: `config/model/transformer.yaml`, `config/model/conv_transformer.yaml`, `config/model/conformer.yaml`
- Test: `emg2qwerty/tests/modules_test.py`

**Interfaces:**
- Consumes: `TDSConvEncoder`; the hybrid's avg-pool downsampling (reuse the same pooling code, factored into a helper `_avg_pool_time(x, d)`, so the hybrid and the Transformer share it).
- Produces: `TransformerEncoder(num_features, conv_blocks: Sequence[int] = (), kernel_width=32, downsample=1, d_model=256, num_heads=4, num_layers=6, ffn_dim=1024, dropout=0.1, layer_type="transformer", conformer_kernel=31)` with `out_features = d_model`, `downsample`, `output_lengths(lengths)`. Raises ValueError for an unknown `layer_type` or `downsample < 1`.
- Configs: A `transformer.yaml` (conv_blocks [], d 256, ffn 1024, 6 layers); B `conv_transformer.yaml` (conv_blocks [24, 24], k 32, downsample 2, d 256, ffn 1024, 3 layers); C `conformer.yaml` (conv_blocks [24, 24], k 32, downsample 2, layer_type conformer, d 224, ffn 896, 2 layers). All: heads 4, dropout 0.1, `trainer.gradient_clip_val: 1.0`, `full_session_test: false`, same datamodule block as `hybrid.yaml`.

- [x] **Step 1: Write failing tests:**
  - `test_transformer_encoder_shapes_and_lengths[A|B|C]`: small sizes (d 32, ffn 64, 1 layer), T = 500, N = 2: output shape `(output_lengths(500), 2, d_model)`; A: length 500; B/C (2 blocks k 32, d = 2): (500 − 62) // 2 = 219.
  - `test_transformer_configs_are_size_matched[transformer|conv_transformer|conformer]`: within 15% of TDS; also assert gradient clip 1.0 and `full_session_test` false.
  - `test_transformer_uses_position`: A in eval mode, the same input frame placed at two different time positions gives different outputs at those positions (positional encoding is applied).
  - `test_transformer_rejects_unknown_layer_type`.
  - `test_transformer_ctc_step_finite[conv_transformer|conformer]`: a CTCModule from the config gives a finite `_step("train")` loss on random input (T 300).
- [x] **Step 2: Run**, expect FAIL.
- [x] **Step 3: Implement.** Pre-LN `nn.TransformerEncoderLayer(d_model, num_heads, ffn_dim, dropout, norm_first=True)` stacked in `nn.TransformerEncoder(num_layers, enable_nested_tensor=False)`; Conformer via `torchaudio.models.Conformer(d_model, num_heads, ffn_dim, num_layers, conformer_kernel, dropout)` called with full-length `lengths`; a final `LayerNorm(d_model)` for the transformer type (pre-LN needs it). Sinusoidal encoding as in "Attention Is All You Need", computed for the input length (no maximum).
- [x] **Step 4: Run the full suite**, expect all pass.
- [x] **Step 5: Commit** ("Transformer family: plain, conv+Transformer, conv+Conformer").

### Task 3: MPS correctness checks for the new layers

**Files:**
- Test: `emg2qwerty/tests/modules_test.py` (MPS-only, skipped elsewhere)

- [x] **Step 1: Write tests:** `test_transformer_family_training_step_matches_cpu_on_mps[A|B|C]`: small configs, dropout 0, 3 Adam steps from identical weights on CPU and MPS with real shapes (T 625, N 4); losses agree within 1e-3 relative. `test_transformer_dropout_applied_on_mps[A|C]`: train-vs-eval output difference on MPS within 30% of CPU's (like the LSTM test).
- [x] **Step 2: Run.** If C fails, set `use_group_norm=True` (a `conformer_group_norm` arg, default as the test result requires) in `conformer.yaml` for both machines and record it in `04_transformer.md`. If A/B fail, investigate with superpowers:systematic-debugging before any Mac run.
- [x] **Step 3: Full suite, commit.**

### Task 4: Re-test the finals chunked, and start the runs (operations, no new code)

- [x] Re-test TDS F2, LSTM F1 (Mac checkpoints) with `train=False checkpoint="'<best ckpt>'" model=<...>`, via `scripts/run_experiment.sh retest/<name>_chunked ...` (CPU test, minutes each). Check: `results.json` has both test numbers; for TDS, chunked ≈ full (exact match expected up to session-edge effects).
- [x] Measure Mac s/step for A, B, C (`mps_speed.py`).
- [x] Queue B and C at 40 epochs on GCP (after the current queue); A at 40 epochs on the Mac after the hybrid final (or on GCP if the Mac is busy longer).
- [x] Create `results/04_transformer.md` (design table, run order, entries). Add the test-both-ways columns to `comparison_mac.md` and `comparison_gcp.md`. Add concepts entries: self-attention, positional encoding, pre-LN, Conformer, chunked inference. Add a change-log entry to `project_plan.md`.
- [x] Push the branch (my rule: push at the end of each day).

## Ruling (Dec 1, during Task 4): chunk stride 250, not 500
- Re-testing the LSTM final chunked with window 625 / stride 500 gave test CER 23.00 vs 15.24 full-session (insertions 11.6 vs 2.6). Sweep on the same checkpoint: 1250/1000 → 15.39, 2500/2000 → 15.13, 625/375 → 15.52, **625/250 → 15.19**.
- Cause: a bidirectional model is unreliable within ~1 s of a window edge, so a 0.5 s margin keeps bad outputs. The number of seams is not the issue.
- Decision: **window 625 (= training input length, safe for the Transformer's positional encoding), stride 250** (1.5 s margins). TDS is unaffected (chunked = full exactly). Cost: 2.5× the test compute, a few minutes on CPU.
