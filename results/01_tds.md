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

### Runs 3–5: Learning-rate sweep at 15 epochs (inconclusive)        (2026-11-30)
- Change from previous run: `model=tds trainer.max_epochs=15`, with `optimizer.lr` = 1e-3 (Run 3) / 3e-4 (Run 4) / 3e-3 (Run 5)
- Why: plan Task 5 Step 1, picking the learning rate on short runs
- Hardware: Mac M4 Pro (MPS), test on CPU    Commit: 523fc58    Log dirs: logs/tds/r03_lr1e-3_15ep, r04_lr3e-4_15ep, r05_lr3e-3_15ep

| Run | lr | val/CER | test/CER (not used) | train loss at epoch 14 |
|---|---|---|---|---|
| 3 | 1e-3 | 85.18 | 84.85 | 2.32 |
| 4 | 3e-4 | 93.93 | 93.75 | (slower than Run 3) |
| 5 | 3e-3 | 100.00 | 100.00 | 2.78 |

- Diagnosis / takeaway:
  - **15 epochs is too short to compare settings for this model.** A CTC model first sits on a "blank plateau" (loss ≈ 3.2, predicting mostly blanks) and only later learns to emit characters.
  - **Why the runs never got there:** with 10 warmup epochs, a 15-epoch run gets only 5 epochs of real training, so none got far past that phase. For comparison, the 40-epoch Run 1 was still at 81% CER at epoch 18 and only reached 27% by epoch 39.
  - **Decision (val only):** keep **lr = 1e-3**. It's the only rate that clearly left the plateau within 15 epochs. Neither alternative showed any sign of being better, and 3e-3 learned more slowly or less stably.
  - **Plan correction:** future tuning runs use **40 epochs**, not 15 (ruling in the progress ledger). Learning-rate tuning at 40 epochs is a candidate for the GCP queue.
  - **No size run:** Runs 1–2 were still improving at their last epoch, which says *train longer*, not *make bigger*. The 150-epoch final tests exactly that.

### Run G1: GCP reference, lr 1e-3, 40 epochs        (2026-11-30)
- Change from previous run: same code (f743930), settings and seed as Run 2, but on GCP (NVIDIA L4, g2-standard-8, `num_workers=8`)
- Why: same-hardware reference for GCP runs, and the 16-session point of the (d) curve on GCP
- Hardware: GCP NVIDIA L4; test pass on CUDA    Log dir: logs/tds/gcp_lr1e-3_40ep
- Command: scripts/run_experiment.sh tds/gcp_lr1e-3_40ep model=tds trainer.max_epochs=40 num_workers=8
- Params: 5,293,315    Epochs: 40    Train time: 00:20
- val/CER: 21.95    test/CER: 23.19 (recorded, not used for decisions)
- Diagnosis / takeaway:
  - **6 points better than the identical Mac run** (Run 2, val 27.94).
  - **Far beyond the run-to-run noise measured on the Mac** (0.55, Runs 1 vs 2).
  - **Not a different seed:** a different worker count (8 vs 4) changes augmentation randomness, but that should behave like a new seed, not cost 6 points.
  - **Open question: is training on the Apple GPU (MPS) degrading the model?** MPS is already known to compute wrong results on long test inputs (Run 1b). Under investigation before more Mac results are trusted for comparisons.

### Run F1: 150-epoch final, Mac, BEFORE the BatchNorm fix        (2026-11-30)
- Change from previous run: `trainer.max_epochs=150` (lr 1e-3; the 15-epoch sweep couldn't beat it)
- Why: Runs 1–2 were still improving at 40 epochs, so train longer
- Hardware: Mac M4 Pro (MPS); test on CPU    Commit: 94da295    Log dir: logs/tds/final_150ep
- Command: scripts/run_experiment.sh tds/final_150ep model=tds trainer.max_epochs=150
- Params: 5,293,315    Epochs: 150 (best checkpoint: epoch 121)    Train time: 01:56
- val/CER: **19.76**    test/CER: 23.15 (recorded, not used for decisions)
- Diagnosis / takeaway:
  - **Longer training helps a lot:** 27.4 → 19.8 val CER (−7.6 points).
  - **Converged:** the best epoch was 121 of 150, so it was no longer improving by the end.
  - **Trained with the MPS BatchNorm bug.** It was found while this run was training (Run G1 vs Run 2; fix in commit 282c5d4). The first layer's batch-norm weights got wrong gradients throughout.
  - **Superseded** for the comparison table by Run F2 (the rerun with the fix). Kept as a record of the effect of the bug.

### Run F2: 150-epoch final, Mac, WITH the BatchNorm fix        (2026-11-30 → 12-01)
- Change from previous run: same as Run F1, but with `MpsSafeBatchNorm2d` (commit 282c5d4) so the first layer gets correct gradients on the Apple GPU
- Why: F1 was trained with the MPS BatchNorm bug; this is the run that goes in the comparison table
- Hardware: Mac M4 Pro (MPS); test on CPU    Commit: 2b0e1e8 (clean)    Log dir: logs/tds/final_150ep_bnfix
- Command: scripts/run_experiment.sh tds/final_150ep_bnfix model=tds trainer.max_epochs=150
- Params: 5,293,315    Epochs: 150 (best checkpoint: epoch 107)    Train time: 02:00
- val/CER: **18.54**    test/CER: 21.44 (recorded, not used for decisions)
- Error breakdown (val): insertions 4.30, deletions 2.08, substitutions 12.16; substitutions (wrong key) are most of the error
- Diagnosis / takeaway:
  - **The fix helps:** 19.76 → 18.54 val (−1.2) and 23.15 → 21.44 test (−1.7) vs F1. That's under the 2-point bar for a "real" difference from one run, but it's the expected direction and the fix is a correctness fix, so F2 replaces F1 regardless.
  - **Well below the course baseline** (~30% val CER from the paper-style 40-epoch setup).
  - **Best epoch 107 of 150:** converged; more epochs at this size won't help much.
  - **Test is ~3 points above val** (as in F1 and G1). The test pass reads the whole session at once while val uses 4 s windows, so a gap is expected.
  - The TDS lr checks at 40 epochs (2e-3, 5e-4) moved to the GCP queue so the Mac could start Day 2 right away.

### Runs G2–G3: learning-rate check at 40 epochs, GCP        (2026-12-01)
- Change from Run G1: `optimizer.lr=2e-3` (G2) and `optimizer.lr=5e-4` (G3)
- Hardware: GCP NVIDIA L4; test on CUDA    Commit: fbf0298 (clean)    Log dirs: logs/tds/gcp_lr2e-3_40ep, logs/tds/gcp_lr5e-4_40ep (on the VM)
- Commands: scripts/run_experiment.sh tds/gcp_lr2e-3_40ep model=tds trainer.max_epochs=40 optimizer.lr=2e-3 (and lr 5e-4)
- Params: 5,293,315    Epochs: 40    Train time: 00:30 each

| lr | val/CER | test/CER |
|---|---|---|
| 5e-4 (G3) | 29.53 | 30.34 |
| 1e-3 (G1) | 21.95 | 23.19 |
| **2e-3 (G2)** | **19.94** | 21.22 |

- **Decision (val only):** lr 2e-3 beats 1e-3 by **2.01**, just past the 2-point bar, so by the rule TDS switches to **lr 2e-3**. A 150-epoch Mac final at lr 2e-3 (`tds/final_150ep_lr2e-3`) is queued after the LSTM final. If it doesn't beat Run F2 by 2 points at 150 epochs, F2 stays (the gap is borderline at 40 epochs, and long runs often erase lr differences).

### Run F3: 150-epoch final, Mac, lr 2e-3        (2026-12-01)
- Change from Run F2: `optimizer.lr=2e-3` (the 40-epoch GCP check G2 beat 1e-3 by 2.01)
- Why: the decision rule said switch to 2e-3; the gap was borderline, so confirm at 150 epochs before replacing F2
- Hardware: Mac M4 Pro (MPS); test on CPU    Commit: 6b1b547 (clean)    Log dir: logs/tds/final_150ep_lr2e-3
- Command: scripts/run_experiment.sh tds/final_150ep_lr2e-3 model=tds trainer.max_epochs=150 optimizer.lr=2e-3
- Params: 5,293,315    Epochs: 150 (best: epoch 114)    Train time: 01:59
- val/CER: **19.32**    test/CER: 22.20
- Diagnosis / takeaway: **0.8 worse than F2** (18.54, lr 1e-3). The 40-epoch advantage of 2e-3 came from learning faster early, which doesn't matter when training is long enough. **F2 stays the TDS final.** Lesson: short tuning runs favour higher learning rates.

### Run GF: 150-epoch final, GCP, lr 1e-3, seed 1501        (2026-12-01)
- Change from Run F2: same settings on GCP (NVIDIA L4)
- Why: cross-hardware reference for the comparison
- Hardware: GCP NVIDIA L4; test on CUDA    Commit: afa2d81 (clean)    Log dir: logs/tds/gcp_final_150ep_s1501 (on the VM)
- Command: scripts/run_experiment.sh tds/gcp_final_150ep_s1501 model=tds trainer.max_epochs=150
- Params: 5,293,315    Epochs: 150 (best: epoch 129)    Train time: 01:54
- val/CER: **19.36**    test/CER: 21.22
- Diagnosis / takeaway: **Mac (18.54) and GCP (19.36) agree within 0.8** now that the MPS BatchNorm bug is fixed (before the fix, the gap was 6 points at 40 epochs). Confirms the Mac TDS numbers are trustworthy.

### Re-test of Run F2 with the chunked test pass        (2026-12-01)
- Command: scripts/run_experiment.sh retest/tds_final_chunked model=tds train=False "checkpoint='<F2 best checkpoint>'"    Commit: 96ada20 (clean)    Log dir: logs/retest/tds_final_chunked
- val/CER 18.54 (reproduced), test/CER full session **21.44**, chunked **21.44**: identical, as expected for a model whose outputs depend only on a fixed input window. (Run with the first chunk setting, window 625 / stride 500; the stride doesn't matter for TDS.)


- ~~Learning rate 2e-3 or 5e-4 at 40 epochs~~ → **scheduled** as Runs 6–7 on the Mac, right after the 150-epoch final (Nov 30). Compared against Run 2 (lr 1e-3, 40 ep, Mac).
- ~~Shorter warmup for short runs~~ → **dropped** (Nov 30). It only mattered for 15-epoch tuning runs, which are no longer used (tuning is now 40 epochs), and 10 warmup epochs is only 7% of a 150-epoch final.

## Final configuration

- **Run F2** (`tds/final_150ep_bnfix`): `model=tds trainer.max_epochs=150`, lr 1e-3, batch 32, 10-epoch warmup + cosine, 4 × TDS blocks of 24 channels, kernel 32.
- **val/CER 18.54, test/CER 21.44** on the Mac (M4 Pro, MPS training, CPU test pass), 5.29 M parameters, 2.0 h.

### Re-test: GCP TDS final (Run GF), chunked        (2026-12-02)
- The checkpoint (`epoch=129-step=15600.ckpt`) was copied off emg-alt's stopped disk (`logs/fetched/emg-alt/`) and re-tested on the Mac CPU (the GCP queue 3 attempt had failed: the checkpoint was on another VM).
- Command: scripts/run_experiment.sh retest/gcp_tds_final_chunked model=tds train=False "checkpoint='<that checkpoint>'"    Commit: 0d849f0 (clean)
- test/CER: full session **21.22**, chunked **21.22**: identical to each other and to the CUDA test of Run GF (21.22), as expected for TDS's fixed receptive field.

