# Day 1: TDS Baseline Implementation Plan

## Outcome (added Dec 3, after the project finished)

**Status: done, with two changes to the plan.** Checkboxes: `[x]` done as written, `[~]` done with changes (Tasks 5 and 7, see the table). I didn't tick them as I went; I tracked progress in `results/01_tds.md`, `results/gcp_budget.md` and the change log in `project_plan.md`. This table is the record of how each task ended.

| Task | Result | Where it's recorded |
|---|---|---|
| 1. Run recording and launcher | Done. Every run since writes `results.json` with its commit. On Dec 1 I found and fixed a launcher hazard: one shared code folder for all runs meant a new commit could change the code under a running job, so the launcher now uses one folder per commit (commit 96ada20). | `run_record.py`, `run_experiment.sh` |
| 2. Reproduce the course baseline | Done. Run 1: val 27.38 (check range 25–35, course reference ~30). The test number on the Apple GPU (457%) was wrong; re-scored on CPU: 28.40. That was the first of three Apple GPU (MPS) problems; Mac test passes run on CPU since. | `01_tds.md` Runs 1, 1b |
| 3. Shared `CTCModule` | Done. Same parameter count and outputs as the original module; old checkpoints still load. | `lightning.py`, tests |
| 4. Parity check | Done. Run 2: val 27.94 vs 27.38 (gap 0.56, under the 2-point bar). | `01_tds.md` Run 2 |
| 5. Light tuning (15 epochs) | **Changed.** Runs 3–5 at 15 epochs were inconclusive (85 / 94 / 100 CER): 15 epochs with 10 warmup epochs never gets past the CTC blank plateau. I kept lr 1e-3 and **moved all later tuning to 40 epochs**. A 40-epoch lr check on GCP (G2–G3) and a 150-epoch lr 2e-3 final (F3, 19.32) confirmed 1e-3. | `01_tds.md` Runs 3–5, G2–G3, F3 |
| 6. 150-epoch final | Done, twice. F1 (19.76) ran before the fix for the second MPS problem (wrong BatchNorm gradients, found because GCP beat the identical Mac run by 6 points); F2 with the fix: **val 18.54, test 21.44**, the Mac TDS row. | `01_tds.md` F1, F2 |
| 7. GCP setup | Done, with a **bigger budget**. The $50 course coupon couldn't be found, so I used the $300 free trial and raised the ceiling from $45 to **$250** (never my own money). L4 speed measured on `emg-bench`; VMs stop themselves (`--max-run-duration`, auto power-off when the queue is empty). Total spent by Dec 3: ~$47. | `gcp_budget.md`, `project_plan.md` 7a |

The "$45" figures in this plan are the original ceiling, kept as written; the ceiling in force from Nov 30 onward was $250.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reproduce the course TDS baseline (~30% val CER at 40 epochs), move it onto a shared CTC module with swappable encoders without changing its results, tune it lightly, launch the 150-epoch overnight final, record every run in `results/`, and get GCP ready within the $45 ceiling.

**Architecture:**
- Every training run is launched by `scripts/run_experiment.sh` from a clean git worktree pinned to a commit, so code edits during a run can't affect it and every result maps to a commit.
- `train.py` writes `results.json` into each run directory, and `scripts/log_run.py` turns it into a results entry.
- The model refactor adds `CTCModule` (front end + any encoder + CTC head). `TDSConvCTCModule` becomes a thin subclass, so old checkpoints still load.

**Tech Stack:** Python 3.10 venv (`.venv`), PyTorch 2.3 (MPS), PyTorch Lightning 1.8.6, Hydra 1.3, pytest; Google Cloud CLI.

**Spec:** `results/project_plan.md` (approved Nov 30). Read sections 2, 5, 6, 7a and 10 before starting.

## Global Constraints

- **Mac runs** need `PYTORCH_ENABLE_MPS_FALLBACK=1`, plus `caffeinate -i` for anything longer than a few minutes.
- **Selection:** choose on `val/CER` only. `test/CER` is recorded but never used for a decision.
- **Seed:** 1501 (the `base.yaml` default) for every run unless the entry says otherwise.
- **Training lengths:**
  - Reproduction / parity / check runs: `trainer.max_epochs=40`.
  - Tuning runs: `trainer.max_epochs=15`.
  - Final: `trainer.max_epochs=150`.
- **Decision threshold:** a val CER gap of **≥ 2.0 points** is a real difference; anything smaller is a tie. Ties keep the simpler or default option.
- **Results entry format:** exactly the template in `project_plan.md` section 6. Every run gets an entry, including failed or aborted ones.
- **Commits:** end every commit message with the two attribution lines in use in this repo (`Co-Authored-By: ...`, `Claude-Session: ...`).
- **`data/` and `logs/`** are never committed.
- **GCP spending:**
  - never above $45 total;
  - every VM gets `--max-run-duration` and `--instance-termination-action=STOP`;
  - every VM session is logged in `results/gcp_budget.md`.
- **Concepts:** every technique used in the code gets a plain-language entry in `results/concepts.md` (what it is / why it helps here / where in the code), written so I can explain it in an oral check.

## Review Focus

1. **A run is relaunched under an existing name.** A finished run (with `results.json`) must be refused, not overwritten. An unfinished one (killed overnight) must resume from its `last.ckpt`. Covered by Task 1 `test_run_experiment_refuses_finished_run`.
2. **A results entry points at the wrong code** (dirty tree or edited after launch). Runs launch from a clean worktree at a commit, `results.json` stores the commit and a `dirty` flag, and the entry shows a warning if dirty. Covered by Task 1 `test_format_entry_flags_dirty_tree`.
3. **Old checkpoints stop loading after the refactor** (`models/generic.ckpt`, Task 2's run). Covered by Task 3 `test_legacy_checkpoint_loads_into_tds_module`.
4. **The refactor silently changes the model.** Same parameter count, same state-dict keys, same output for the same weights. Covered by Task 3 `test_ctc_module_matches_legacy_architecture`, plus the Task 4 training-parity check (|Δ val CER| < 2.0).
5. **A GCP VM keeps running and burns credits.** Covered by Task 7's max-run-duration flag, self-shutdown, the ledger, and the final step checking that no instances are running.

---

### Task 1: Run recording and launcher

**Files:**
- Create: `emg2qwerty/run_record.py`
- Create: `scripts/run_experiment.sh`
- Create: `scripts/log_run.py`
- Modify: `emg2qwerty/train.py:57-124` (time the fit, count parameters, write `results.json`)
- Create: `results/01_tds.md`, `results/concepts.md`, `results/gcp_budget.md`, `results/comparison_mac.md`
- Test: `emg2qwerty/tests/run_record_test.py`

**Interfaces:**
- Produces:
  - `run_record.git_state(repo: Path) -> tuple[str, bool]`: (short commit hash, dirty?).
  - `run_record.hardware_name() -> str`: `"Mac M4 Pro (MPS)"` if MPS is available, `"GCP <torch.cuda.get_device_name(0)>"` if CUDA, else `"CPU"`.
  - `run_record.build_results(val_metrics: list[dict], test_metrics: list[dict], best_checkpoint: str, num_params: int, train_seconds: float, max_epochs: int, overrides: list[str], repo: Path) -> dict` with keys `val_cer, test_cer, val_metrics, test_metrics, best_checkpoint, num_params, train_seconds, max_epochs, overrides, commit, dirty, hardware`.
  - `run_record.format_entry(results: dict, run_number: int, name: str, date: str, log_dir: str) -> str`: the section 6 entry with numbers filled in and `TODO` for "Change from previous run", "Why" and "Diagnosis / takeaway".
  - CLI: `scripts/run_experiment.sh <run_name> [hydra overrides...]` runs from worktree `../emg2qwerty-run` at `HEAD` and writes to `<repo>/logs/<run_name>/`.
  - CLI: `.venv/bin/python scripts/log_run.py logs/<run_name> --run <n> --name "<short name>"` prints an entry to append.

- [x] **Step 1: Write failing tests** in `emg2qwerty/tests/run_record_test.py`:
  - `test_build_results_extracts_cer`: `build_results(val_metrics=[{"val/CER": 31.2, "val/loss": 1.0}], test_metrics=[{"test/CER": 33.0}], ...)` returns `val_cer == 31.2`, `test_cer == 33.0`, and `num_params` / `max_epochs` passed through unchanged.
  - `test_git_state_reports_dirty`: in a `tmp_path` git repo with one commit, the result is `(hash, False)`. After writing an untracked file it's `(hash, True)`; the hash is 7+ hex characters.
  - `test_format_entry_contains_template_fields`: the output contains `"### Run 3: lr 3e-3"`, `"Hardware:"`, `"Commit:"`, `"Command:"`, `"val/CER: 31.20"`, `"test/CER: 33.00 (recorded, not used for decisions)"` and `"TODO"`.
  - `test_format_entry_flags_dirty_tree`: with `dirty=True`, the output contains `"WARNING: uncommitted changes"`.
  - `test_run_experiment_refuses_finished_run`: create `tmp_path/logs/x/results.json`, then run `scripts/run_experiment.sh x` with env `EMG_REPO=<tmp_path>` and `EMG_DRY_RUN=1`. It exits non-zero, with `"already finished"` on stderr.

- [x] **Step 2: Run the tests and verify they fail**

  Run: `.venv/bin/pytest emg2qwerty/tests/run_record_test.py -v`
  Expected: FAIL (`ModuleNotFoundError: emg2qwerty.run_record`)

- [x] **Step 3: Implement `emg2qwerty/run_record.py`** with the four functions in the Interfaces block.
  - `git_state` uses `git rev-parse --short HEAD` and `git status --porcelain`.
  - The entry's "Command:" line is `scripts/run_experiment.sh <name> <overrides joined by space>`.
  - Times are shown as `hh:mm`.

- [x] **Step 4: Implement `scripts/run_experiment.sh`.**
  - **Repo root:** `${EMG_REPO:-<script dir>/..}`.
  - **Refuse finished runs:** if `logs/<run_name>/results.json` exists, print `already finished` to stderr and exit 1.
  - **Worktree:** check out `../emg2qwerty-run` at `HEAD`; create it with `git worktree add --detach` the first time, otherwise `git -C ../emg2qwerty-run checkout --detach <HEAD hash>`. Refuse if the main tree is dirty, unless `EMG_ALLOW_DIRTY=1`.
  - **Run:** from the worktree, `PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i <repo>/.venv/bin/python -m emg2qwerty.train hydra.run.dir=<repo>/logs/<run_name> dataset.root=<repo>/data "$@"`. Use `caffeinate` only if it exists, so the same script works on Linux/GCP.
  - **Dry run:** with `EMG_DRY_RUN=1`, print the command instead of running it.
  - **Resume:** an existing run directory without `results.json` is reused. Hydra changes the working directory into it, so `train.py` resumes from `checkpoints/last.ckpt`.

- [x] **Step 5: Modify `emg2qwerty/train.py`.**
  - Record `time.time()` around `trainer.fit`.
  - After `trainer.test`, call `build_results(...)` with:
    - `num_params = sum(p.numel() for p in module.parameters())`;
    - `overrides` from `HydraConfig.get().overrides.task`;
    - `repo = Path(get_original_cwd())`.
  - Write it as `results.json` (indent 2) in the run directory, and keep the existing `pprint`.
  - When `train=False`, `train_seconds` is `0.0`.

- [x] **Step 6: Implement `scripts/log_run.py`.** It loads `<run_dir>/results.json` and prints `format_entry(...)`. `date` is the modification date of `results.json`, and `log_dir` is the run directory as given.

- [x] **Step 7: Run the tests and verify they pass**

  Run: `.venv/bin/pytest emg2qwerty/tests/run_record_test.py -v`
  Expected: 5 passed

- [x] **Step 8: End-to-end smoke run through the launcher**

  First commit Steps 1–6 (so the tree is clean), then run:
  ```
  scripts/run_experiment.sh smoke/launcher trainer.max_epochs=1 +trainer.limit_train_batches=5 +trainer.limit_val_batches=2 +trainer.limit_test_batches=1
  ```
  Expected:
  - `logs/smoke/launcher/results.json` exists with `"hardware": "Mac M4 Pro (MPS)"` and a `commit` equal to `git rev-parse --short HEAD`.
  - `scripts/log_run.py logs/smoke/launcher --run 0 --name smoke` prints an entry.

  Then delete `logs/smoke/`.

- [x] **Step 9: Create the results files.**
  - `results/01_tds.md`: a title, a link to `project_plan.md`, and an empty "Runs" section and "Final configuration" section.
  - `results/comparison_mac.md`: a table with columns `Architecture | Params | Final run | val/CER | test/CER | Train time` and one row per architecture, all `—`.
  - `results/gcp_budget.md`: a header with `Ceiling: $45 of $50 credit`, and a ledger table with columns `Date | VM | Hours | Rate | Cost | Running total | Purpose`.
  - `results/concepts.md`: one entry for each of the following (what / why here / where in code):
    - CTC loss;
    - CER;
    - log spectrogram;
    - SpectrogramNorm;
    - rotation-invariant MLP;
    - TDS convolution and receptive field;
    - greedy CTC decoding;
    - linear warmup + cosine annealing;
    - Adam;
    - seeds and run-to-run noise;
    - validation vs test selection;
    - the MPS CPU fallback.

- [x] **Step 10: Commit**

  ```bash
  git add emg2qwerty/run_record.py emg2qwerty/train.py emg2qwerty/tests/run_record_test.py scripts/run_experiment.sh scripts/log_run.py results/
  git commit -m "Add run launcher, results.json recording and results files"
  ```

---

### Task 2: Reproduce the course baseline (original module, 40 epochs)

**Files:**
- Modify: `results/01_tds.md` (Run 1 entry)

**Interfaces:**
- Consumes: `scripts/run_experiment.sh`, `scripts/log_run.py` (Task 1).
- Produces: `logs/tds/r01_legacy_40ep/results.json`, the reference `val_cer` for Task 4's parity check.

- [x] **Step 1: Launch in the background** (about 1 h). Task 3 can be coded meanwhile, because the run uses the pinned worktree.

  Run: `scripts/run_experiment.sh tds/r01_legacy_40ep trainer.max_epochs=40`

- [x] **Step 2: Check progress after epoch 2.** In `logs/tds/r01_legacy_40ep/lightning_logs`, train loss should be falling and an epoch should take about 1.5 min. If an epoch takes over 3 min, stop and investigate data loading before continuing.

- [x] **Step 3: Verify the result.** `results.json` has `val_cer` within **25–35** (course reference about 30%).
  - Outside that range: don't tune. Investigate with superpowers:systematic-debugging, because the pipeline itself is suspect.

- [x] **Step 4: Record Run 1** in `results/01_tds.md` from `scripts/log_run.py logs/tds/r01_legacy_40ep --run 1 --name "Course baseline reproduction (legacy module)"`. Fill in:
  - Change: "none (repo defaults)";
  - Why: "validate pipeline against course reference ~30%";
  - Diagnosis: read from the curves.

- [x] **Step 5: Commit** `results/01_tds.md` with the message `"Record TDS run 1: baseline reproduction"`.

---

### Task 3: Shared `CTCModule` with swappable encoders

**Files:**
- Modify: `emg2qwerty/lightning.py:140-320` (add `CTCModule`; `TDSConvCTCModule` becomes a subclass)
- Modify: `emg2qwerty/modules.py:243-280` (`TDSConvEncoder` gains `out_features`)
- Create: `config/model/tds.yaml`
- Modify: `results/concepts.md` (encoder/front-end/head split)
- Test: `emg2qwerty/tests/lightning_test.py`

**Interfaces:**
- Produces:
  - `CTCModule(in_features: int, mlp_features: Sequence[int], encoder: DictConfig, optimizer: DictConfig, lr_scheduler: DictConfig, decoder: DictConfig)`.
    - Builds `self.model = nn.Sequential(SpectrogramNorm, MultiBandRotationInvariantMLP, Flatten, <encoder>, Linear(encoder.out_features, num_classes), LogSoftmax)`, in this exact order, so the state-dict keys stay `model.0…model.5`.
    - The encoder is built with `instantiate(encoder, num_features=NUM_BANDS * mlp_features[-1])`.
    - All step, metric and optimizer logic moves here unchanged.
  - **Encoder contract** (Day 2–4 encoders follow this):
    - constructor takes `num_features: int` plus its own settings;
    - exposes `out_features: int`;
    - `forward` maps `(T, N, num_features)` to `(T', N, out_features)`, with `T' ≤ T`.
    - Emission lengths stay `input_lengths - (T - T')` as today. Encoders that downsample in time are handled on Day 3.
  - `TDSConvCTCModule(in_features, mlp_features, block_channels, kernel_width, optimizer, lr_scheduler, decoder)`: same signature as today. It calls `CTCModule.__init__` with `encoder = {"_target_": "emg2qwerty.modules.TDSConvEncoder", "block_channels": ..., "kernel_width": ...}`, then re-saves the original hyperparameters so `load_from_checkpoint` keeps working.
  - `TDSConvEncoder.out_features: int == num_features`.
  - `config/model/tds.yaml`: `module._target_: emg2qwerty.lightning.CTCModule` with `in_features: 528`, `mlp_features: [384]`, and `encoder: {_target_: emg2qwerty.modules.TDSConvEncoder, block_channels: [24,24,24,24], kernel_width: 32}`. The `datamodule` block is copied from `tds_conv_ctc.yaml`. Select it with `model=tds`.

- [x] **Step 1: Write failing tests** in `emg2qwerty/tests/lightning_test.py`. Build modules with the optimizer, lr_scheduler and decoder configs composed from `config/` via `hydra.compose`.
  - `test_ctc_module_matches_legacy_architecture`:
    - With `torch.manual_seed(0)` before each construction, `CTCModule` (TDS encoder config) and `TDSConvCTCModule` (same values) have equal `state_dict()` keys, equal parameter counts, and `torch.allclose` outputs on `torch.randn(200, 2, 2, 16, 33)` in eval mode.
    - Output shape is `(200 - 124, 2, charset().num_classes)`; the receptive-field shrink is 4 × (32 − 1) = 124.
  - `test_legacy_checkpoint_loads_into_tds_module`: `TDSConvCTCModule.load_from_checkpoint("models/generic.ckpt", map_location="cpu")` succeeds, and `CTCModule(...TDS config...).load_state_dict(ckpt["state_dict"], strict=True)` succeeds.
  - `test_tds_encoder_out_features`: `TDSConvEncoder(num_features=768).out_features == 768`.
  - `test_tds_config_instantiates`: `instantiate(compose("base", overrides=["model=tds"]).module, optimizer=..., lr_scheduler=..., decoder=..., _recursive_=False)` is a `CTCModule`.

- [x] **Step 2: Run the tests and verify they fail**

  Run: `.venv/bin/pytest emg2qwerty/tests/lightning_test.py -v`
  Expected: FAIL (`ImportError: cannot import name 'CTCModule'`)

- [x] **Step 3: Implement** `CTCModule`, the `TDSConvCTCModule` subclass, `TDSConvEncoder.out_features` and `config/model/tds.yaml` per the Interfaces block.

- [x] **Step 4: Run the full test suite and verify it passes**

  Run: `.venv/bin/pytest -q --ignore=emg2qwerty/tests/decoder_test.py`
  Expected: all pass (32 existing + 5 + 4 new)

- [x] **Step 5: Add a concepts entry** to `results/concepts.md`: "Shared front end / swappable encoder / CTC head". Explain why only swapping the encoder makes the architecture comparison fair, and where it lives in `lightning.py`.

- [x] **Step 6: Commit**

  ```bash
  git add emg2qwerty/lightning.py emg2qwerty/modules.py config/model/tds.yaml emg2qwerty/tests/lightning_test.py results/concepts.md
  git commit -m "Add CTCModule with swappable encoders; TDS as first encoder"
  ```

---

### Task 4: Training parity check (shared module, 40 epochs)

**Files:**
- Modify: `results/01_tds.md` (Run 2 entry)

**Interfaces:**
- Consumes: Task 2's `val_cer`, and `model=tds` (Task 3).
- Produces: `logs/tds/r02_ctcmodule_40ep/results.json`. If it passes, this also serves as the TDS 40-epoch check run (the (d) 100% point and the (b) "all on" run) when tuning keeps the defaults.

- [x] **Step 1: Launch** (after Task 2 finishes; one Mac run at a time).

  Run: `scripts/run_experiment.sh tds/r02_ctcmodule_40ep model=tds trainer.max_epochs=40`

- [x] **Step 2: Verify parity:** |val_cer(Run 2) − val_cer(Run 1)| < 2.0.
  - If it fails: stop, don't tune, and debug the refactor (superpowers:systematic-debugging). Task 3's tests passing plus failed parity points at training-path differences, not the architecture.

- [x] **Step 3: Record Run 2** (Change: "shared CTCModule, same TDS settings"; Why: "verify refactor doesn't change results"), then commit with the message `"Record TDS run 2: CTCModule parity"`.

---

### Task 5: Light TDS tuning (15 epochs, val-only)

**Files:**
- Modify: `results/01_tds.md` (Runs 3–6), `results/concepts.md` (learning rate entry, plus any new concept)

**Interfaces:**
- Consumes: `model=tds`.
- Produces: the chosen TDS overrides, recorded under "Final configuration (provisional)" in `01_tds.md`, for Task 6.

- [~] **Step 1: Learning-rate sweep.** Run these one after another, each about 22 min:
  ```
  scripts/run_experiment.sh tds/r03_lr1e-3_15ep model=tds trainer.max_epochs=15
  scripts/run_experiment.sh tds/r04_lr3e-4_15ep model=tds trainer.max_epochs=15 optimizer.lr=3e-4
  scripts/run_experiment.sh tds/r05_lr3e-3_15ep model=tds trainer.max_epochs=15 optimizer.lr=3e-3
  ```
  Record each as Runs 3–5.

- [~] **Step 2: Pick the learning rate.**
  - Lowest val CER wins only if it beats 1e-3 by **≥ 2.0** points; otherwise keep 1e-3.
  - Write the decision and the numbers in `01_tds.md`.

- [~] **Step 3: Diagnose the best run** using the improvement loop in `project_plan.md` section 5.
  - **Underfitting** (train loss still falling steeply at epoch 15): run one size variant `module.encoder.block_channels=[32,32,32,32]` at 15 epochs as Run 6, and apply the same ≥ 2.0 rule.
  - **Overfitting or flat:** no size run. Record the diagnosis as the reason.

- [~] **Step 4: Check run (only if Steps 2–3 changed anything from the defaults).** Run `scripts/run_experiment.sh tds/r07_check_40ep model=tds trainer.max_epochs=40 <chosen overrides>` and record it as the next run.
  - It becomes the TDS 40-epoch check run instead of Run 2.
  - If it's worse than Run 2 by ≥ 2.0, revert to the defaults and record why.

- [~] **Step 5: Research.** Search the web for TDS/CTC sEMG tuning practices. Add one sourced line per idea to the "Diagnosis / takeaway" of the relevant run. Don't apply anything new today; candidates go in `01_tds.md` under "Ideas not tried".

- [~] **Step 6: Commit** with the message `"TDS tuning runs and provisional configuration"`.

---

### Task 6: Overnight 150-epoch final and Mac comparison row

**Files:**
- Modify: `results/01_tds.md` (final run entry plus "Final configuration"), `results/comparison_mac.md` (TDS row)

**Interfaces:**
- Consumes: Task 5's chosen overrides.
- Produces: the TDS row in `comparison_mac.md`, and the exact final overrides that the GCP seed runs (Day 2+) reuse.

- [x] **Step 1: Launch before bed** (about 3.75 h). Keep the Mac plugged in and the lid open (or clamshell with external power).

  Run: `scripts/run_experiment.sh tds/final_150ep model=tds trainer.max_epochs=150 <chosen overrides>`

- [x] **Step 2: Next morning, verify** that `logs/tds/final_150ep/results.json` exists. If the run was interrupted, rerun the same command: it resumes from `last.ckpt`.

- [x] **Step 3: Record it.**
  - Add the final entry.
  - Fill "Final configuration" in `01_tds.md`: overrides, params, val/CER, test/CER, run directory.
  - Fill the TDS row in `comparison_mac.md`.

- [x] **Step 4: Commit** with the message `"TDS final 150-epoch run"`.

---

### Task 7: GCP setup within budget (start Day 1, finish Day 2)

**Files:**
- Create: `scripts/download_single_user.sh` (Box download, moved from the scratchpad script, with a final check that every file starts with the HDF5 signature)
- Create: `scripts/gcp/create_vm.sh`, `scripts/gcp/setup_vm.sh`
- Modify: `results/gcp_budget.md`, `results/project_plan.md` (section 7a: measured speed, change-log line)

**Interfaces:**
- Produces:
  - `scripts/gcp/create_vm.sh <name> <max_hours>`: creates a `g2-standard-4` VM in `us-central1-a` (falls back to `-b`, then `-c`) using a Deep Learning VM PyTorch image, with a 100 GB balanced disk, `--max-run-duration=<max_hours>h` and `--instance-termination-action=STOP`.
  - `scripts/gcp/setup_vm.sh`: runs on the VM. It installs Python 3.10, creates the venv from `requirements.txt` minus kenlm, clones the private repo, and runs `download_single_user.sh`.
  - The measured L4 seconds per epoch, written into section 7a.

- [~] **Step 1 (me):** install and sign in.
  ```
  ! brew install --cask google-cloud-sdk
  ! gcloud auth login
  ```
  Then redeem the course credit (Bruin Learn instructions), and confirm $50 under Billing → Credits.

- [~] **Step 2: Set guardrail 1.**
  - Set the project and enable the Compute Engine API.
  - Create a **$45 budget with alerts at 50/80/100%** in Billing → Budgets & alerts.
  - Check the L4 quota in us-central1 (`gcloud compute regions describe us-central1` → `NVIDIA_L4_GPUS`). If the quota is 0, request 1 (I submit the request).
  - Record the quota in `gcp_budget.md`.

- [~] **Step 3: Check the prices** in the console's pricing calculator: `g2-standard-4` on-demand and spot in us-central1. Record both in `gcp_budget.md`, and fix section 7a if they differ from $0.71 / $0.28.

- [~] **Step 4: Write and test the scripts.**
  - Write `scripts/download_single_user.sh` and test it locally into a temporary directory with only the first file.
  - Write `scripts/gcp/create_vm.sh` and `scripts/gcp/setup_vm.sh`.
  - Commit and push: the VM clones from GitHub.

- [~] **Step 5: Create the benchmark VM.** Add a ledger line *before* creating it: estimated 2 h ≈ $1.50, running total ≤ $45. Then run `scripts/gcp/create_vm.sh emg-bench 3`.

- [~] **Step 6: Set up the VM and run the benchmark.**
  - SSH in and run `setup_vm.sh`. I authenticate `gh` on the VM to clone the private repo.
  - Run a 2-epoch TDS benchmark:
    ```
    scripts/run_experiment.sh bench/l4_2ep model=tds trainer.max_epochs=2 && sudo shutdown -h now
    ```
  - Expected: `results.json` with `"hardware": "GCP NVIDIA L4"`.

- [~] **Step 7: Recompute the budget.**
  - From the benchmark epoch time, compute hours for 150 epochs, and replace the estimate in section 7a with measured numbers.
  - If the projected total is over $45, apply the cut order in section 7a (spot → 2 seeds → 40-epoch GCP finals) and record which cut is applied.

- [~] **Step 8: Close out.**
  - Confirm the VM is stopped. Delete it if it won't be reused within 2 days; a stopped VM still pays for its disk.
  - Run `gcloud compute instances list` and expect no `RUNNING` instances.
  - Add the actual hours and cost to the ledger.
  - Commit with the message `"GCP setup, L4 benchmark, measured budget"`.
