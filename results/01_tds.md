# Architecture 1: TDS (time-depth separable convolution), course baseline

The plan and decision rules are in [project_plan.md](project_plan.md).

- **Selection** uses `val/CER` only.
- **Gaps:** ≥ 2.0 points is a real difference; anything smaller is a tie.
- **Entries** are generated with `scripts/log_run.py`; the TODO fields are then filled in by hand.

## Runs

### Run 1: Course baseline reproduction (original module)        (2026-11-30)
- Change from previous run: none (repo defaults: lr 1e-3, block_channels [24,24,24,24], kernel_width 32)
- Why: validate the whole pipeline (data, splits, code, Mac setup) against the course reference of ~30% val CER at 40 epochs
- Hardware: Mac M4 Pro (MPS)
- Commit: 8683ab5    Log dir: logs/tds/r01_legacy_40ep
- Command: scripts/run_experiment.sh tds/r01_legacy_40ep trainer.max_epochs=40
- Params: 5,293,315    Epochs: 40    Train time: 00:32
- val/CER: 27.38    test/CER: **28.40 on CPU** (recorded, not used for decisions). See Run 1b; the 457.49 reported on MPS is invalid.
- Diagnosis / takeaway:
  - **Pipeline validated:** 27.38 is inside the 25–35 check range and slightly better than the course's ~30%.
  - **Still improving at the end:** the best checkpoint is the **last** epoch (39). Val CER went 81.1 (epoch 18) → 35.0 (epoch 26) → 28.1 (epoch 35) → 27.4 (epoch 39) and was still falling. The model is under-trained at 40 epochs, so the 150-epoch final should help.
  - **The MPS test number was wrong;** see Run 1b.

### Run 1b: Run 1 checkpoint re-scored on CPU        (2026-11-30)
- Change from previous run: evaluation only (`train=False`), same checkpoint, `trainer.accelerator=cpu`
- Why: Run 1's test CER of 457% made no sense next to val 27%. The test set feeds each whole ~19-min session (~141k time steps) through the model at once; the suspect was the Apple GPU (MPS) mishandling very long inputs.
- Hardware: Mac M4 Pro, CPU    Commit: 40ff432    Log dir: logs/tds/r01_eval_cpu
- Command: scripts/run_experiment.sh tds/r01_eval_cpu train=False "checkpoint='<repo>/logs/tds/r01_legacy_40ep/checkpoints/epoch=39-step=4800.ckpt'" trainer.accelerator=cpu
- val/CER: 27.38 (identical to MPS)    test/CER: **28.40** (recorded, not used for decisions)
- Diagnosis / takeaway:
  - **Confirmed: MPS gives wrong outputs on full-session inputs.** The 4-second windows used for training and validation are unaffected.
  - **Fix (commit 34c1512):** `utils.trainer_for_test` runs the test pass on CPU whenever training used MPS, and `results.json` records `test_device`.
  - **Effect on the numbers:**
    - Test CER from Run 2 on is trustworthy.
    - Mac and GCP test numbers stay comparable, because both are computed correctly (CPU on Mac, CUDA on GCP).
  - **Write-up note:** worth one sentence in the report as a reproducibility pitfall.


### Run 2: Shared CTCModule, same TDS settings (parity check)        (2026-11-30)
- Change from previous run: the model is built by the new shared `CTCModule` (`model=tds`) instead of the original `TDSConvCTCModule`; same settings and seed
- Why: verify the refactor doesn't change results before any architecture is compared through it (pass rule: |Δ val CER| < 2.0)
- Hardware: Mac M4 Pro (MPS); test pass on CPU
- Commit: 44275de    Log dir: logs/tds/r02_ctcmodule_40ep
- Command: scripts/run_experiment.sh tds/r02_ctcmodule_40ep model=tds trainer.max_epochs=40
- Params: 5,293,315    Epochs: 40    Train time: 00:31
- val/CER: 27.94    test/CER: 29.50 (recorded, not used for decisions)
- Diagnosis / takeaway:
  - **PASS:** Δ val CER = 0.55 vs Run 1 (27.38), well under the 2.0 threshold; identical parameter count. Together with the exact-output unit test, the shared module is confirmed equivalent.
  - **Noise estimate:** the 0.55-point gap is run-to-run noise (the original and shared code produce the same outputs given the same weights). It's a first estimate of how much CER moves between otherwise identical runs.
  - **Still under-trained:** the best checkpoint is again the last epoch.
  - **Check-run role:** this is the TDS 40-epoch check run (the (d) 100% point and the (b) "all on" run), unless tuning changes the settings.

## Ideas not tried

## Final configuration
