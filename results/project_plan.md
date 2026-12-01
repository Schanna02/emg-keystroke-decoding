# Final Project Plan: Keystroke Prediction from sEMG

- **Course:** UCLA ECE C147A/C247A, Fall 2026, Final Project (Handout #18)
- **Due:** Monday, Dec 7, 2026, 11:59 PM PST
- **Plan written:** Sunday, Nov 30, 2026
- **Subject:** #89335547 only, using the course splits in `config/user/single_user.yaml` (16 train / 1 val / 1 test session)
- **Status:** Agreed in brainstorming. Code structure decided (section 10).

This file records what we decided, why, and what we gave up. If something changes later, add a dated note under section 12 instead of rewriting history.

---

## 1. What we're doing and why

We're completing the course's required **architecture comparison (a)** plus two extra directions: **training data efficiency (d)** and **augmentation ablation (b)**. The aim is a strong grade on the four grading criteria:

| Criterion | Points | How this plan targets it |
|---|---|---|
| Creativity | 7 | 4 architecture families (convolutional, recurrent, hybrid, attention) and 2 extra directions |
| Insight | 7 | Every experiment tests a stated hypothesis (section 4), and (d) is designed to explain the results of (a) |
| Performance | 6 | Each architecture is tuned with a fixed loop (section 5) and compared on equal terms |
| Write-up | 4 | `results/` holds every number, change and concept, ready for the report |

**Goals**
- Train, tune and compare 4 architectures: TDS (baseline), LSTM or GRU (required recurrent), CNN+RNN hybrid, Transformer.
- Run (d) on TDS, the best RNN-type model, and the Transformer.
- Run (b) on the best model. Required by Samir's decision on Nov 30; no longer optional.
- Save every run in `results/` so the report can be written from it.
- Samir can explain every concept used in the code (`results/concepts.md`).

**Non-goals**
- Using other subjects or the full 108-user dataset.
- Language-model (kenlm) beam-search decoding. See compromise C8.
- Directions (c) channels, (e) sampling rate and (f) open exploration.

**Anti-goals** (would count as failure even if the code runs)
- Choosing settings or models based on **test** CER. The PDF requires validation for selection and test for final evaluation only.
- Claiming one model beats another when the gap is within seed noise.
- Mixing Mac and GCP numbers in the same comparison table.
- Results that can't be traced to an exact command, commit and log folder.

---

## 2. Constraints

- **Time:** 7 days including the write-up.
- **Compute:** Apple M4 Pro (20-core GPU, 24 GB RAM). It runs one training job at a time.
  - Measured on baseline TDS: about 1.7 train batches/s, 120 batches/epoch, so about 1.5 min/epoch. **40 epochs takes about 1 hour.**
  - CTC loss has no Apple GPU version and falls back to the CPU. Every run needs `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- **GCP:** course credits are available and used for the final comparison (section 7).
- **Data:** 16 train sessions (about 256 min), 1 val session (14.2 min), 1 test session (18.8 min), all in `data/` (gitignored).
- **Val and test are evaluated differently** (`emg2qwerty/lightning.py`):
  - val uses 4-second windows with padding, like training;
  - **test feeds each whole session (~19 min, ~140k spectrogram steps) in one pass.**
  
  This affects the RNN and Transformer (H1, H3) and requires chunked test-time inference for the Transformer.
- **Write-up:** NeurIPS 2024 template with `\usepackage[final]{neurips_2024}`, max 7 pages. The contribution statement, AI usage statement and references don't count toward the limit.
- **AI usage must be disclosed** in the write-up's AI Usage Statement, including this planning and Claude Code's role.

---

## 3. Schedule

| Day | Date | Work |
|---|---|---|
| 1 | Mon Dec 1 | **TDS baseline:** reproduce about 30% val CER at 40 epochs; light tuning. Start GCP setup. |
| 2 | Tue Dec 2 | **LSTM/GRU** (required recurrent). Finish the GCP setup with a short test run. |
| 3 | Wed Dec 3 | **CNN+RNN hybrid** |
| 4 | Thu Dec 4 | **Transformer**, including chunked test inference |
| 5 | Fri Dec 5 | On GCP in parallel: remaining **(d) data efficiency** runs, **(b) augmentation ablation** on the best model, and the **final comparison** (4 models × 3 seeds) |
| 6 | Sat Dec 6 | Write-up: figures, tables, draft |
| 7 | Sun Dec 7 | Finish the write-up, buffer for reruns, submit before 11:59 PM PST |

**Working mode:** while Claude builds, trains and records one architecture in the background, Samir plans the next one with Claude. Long runs go overnight where possible.

**Parallelism:** Samir has the time; the limit is the laptop, which runs **one training job at a time** (two concurrent jobs would share the same GPU and each run at about half speed). So:
- The **Mac** runs the day's architecture work (sequential tuning).
- **GCP** takes anything that can run in parallel once it's set up (day 2):
  - (d) TDS subsets from day 2;
  - (d) runs for the RNN-type model and the Transformer as each one is finalized;
  - (b) and the final comparison on day 5.

**If behind schedule:** first reduce GCP seeds from 3 to 2, then cut (d) to 3 points per curve (4 / 8 / 16 sessions). Never drop (a), (b) or (d).

---

## 4. Hypotheses

### (a) Architecture comparison

**H1: LSTM/GRU beats TDS on validation, but has a larger validation-to-test gap.**
- **Why it should win:** TDS sees about 1 s of context (4 layers × kernel 32 at 125 Hz). A bidirectional RNN sees the whole 4 s window, past and future, and keystroke muscle activity depends on neighboring keys.
- **Why the gap:** the RNN trains on 4 s clips but is tested on a ~19-minute sequence it has never seen anything like.
- **Measured by:** val CER, test CER, and the gap between them.

**H2: The CNN+RNN hybrid does best overall.**
- **Why:** the conv layers learn local muscle-activation patterns and shorten the sequence; the RNN models how keystrokes follow each other.
- **Measured by:** val/test CER at a similar parameter count.

**H3: The Transformer doesn't beat the others on this amount of data.**
- **Why:** attention has no built-in assumption that nearby moments are related, so it must learn that from data, and one subject's ~4 hours is little.
- **Constraint:** it needs chunked inference on the full test session.
- **Measured by:** val/test CER, and its curve in (d).

### (b) Augmentation ablation (on the best model)

**H4: Removing augmentation causes overfitting, with the effect ranked band rotation > SpecAugment > temporal jitter.**
- **Band rotation:** the band is put on fresh each session, so the electrodes sit slightly differently every time.
- **SpecAugment:** a general defense against memorizing a small dataset.
- **Temporal jitter:** only covers timing errors of up to 60 ms.
- **Runs:** all on / no rotation / no jitter / no SpecAugment / all off.
- **Measured by:** val CER, and the gap between train loss and val CER.

### (d) Training data efficiency (on TDS, best RNN-type model, Transformer)

**H5: CER improves with more data, with diminishing returns. The Transformer's curve is steepest at 100%; TDS's flattens earliest.**
- **Setup:** 4 / 8 / 12 / 16 **whole** training sessions, spread across recording dates, each subset contained in the next. Val and test are unchanged.
- **Measured by:** CER against minutes of training data, one curve per architecture. The 16-session points reuse the day 1–4 final runs.

---

## 5. Procedure for each architecture (days 1–4)

### Run budget: about 4–5 runs, about 3–5 hours of Mac time

| Run | Length | Purpose |
|---|---|---|
| Smoke test | 20 batches, about 1 min | Catch crashes and shape bugs before spending an hour |
| Tuning, 1–2 runs | about 15 epochs, about 20 min each | Learning rate first, then size (hidden units, layers) |
| Final | 40 epochs, about 1 hr | Same epochs and schedule as the baseline |
| Seed repeat, 1–2 runs | 40 epochs | Only for headline models, or to settle close calls |

### Improvement loop: diagnose before changing anything

1. Read the train loss and `val/CER` curves in TensorBoard (`tensorboard --logdir logs`).
2. Diagnose:
   - **Train loss still high, or still falling at the end** → *underfitting*. Train longer, try a higher learning rate, or make the model bigger.
   - **Train loss low but val CER high or rising** → *overfitting*. Add dropout, more augmentation, weight decay, or make the model smaller.
   - **Loss is NaN, jumps around, or barely moves** → *unstable optimization*. Lower the learning rate, add gradient clipping, or use a longer warmup.
3. Change **one thing at a time**, and research the fix (web search) before applying it.
4. Record the change, the reason for it, and the result in that architecture's results file. Explain any new concept in `concepts.md`.

### Decision rules

- **Choose only on `val/CER`.** Test CER is recorded automatically but must not influence any choice.
- **Gap of about 2+ CER points:** decide and move on.
- **Smaller gap:** rerun both with another seed, or pick the simpler option and record it as a tie.
- **Keep parameter counts roughly similar** across the final models (record them), so a win isn't just a bigger model.
- **Same training budget** for every final run: 40 epochs, same scheduler and batch size, unless a change is recorded and justified.

### Starting points to tune per architecture

These are proposals and will be refined with research on each day.
- **TDS:** learning rate, `block_channels`, `kernel_width`.
- **LSTM/GRU:** bidirectional; hidden size, layers, dropout; usually a lower learning rate plus gradient clipping.
- **Hybrid:** conv front-end depth and stride (downsampling), RNN size.
- **Transformer:**
  - model width, heads, layers;
  - positional encoding;
  - warmup length, dropout;
  - chunk length for test inference.

---

## 6. Results logging (`results/`)

```
results/
  project_plan.md          this file
  concepts.md              plain-language explanation of every concept used
  01_tds.md                one file per architecture, every run in order
  02_rnn.md
  03_hybrid.md
  04_transformer.md
  d_data_efficiency.md
  b_augmentation.md
  comparison_mac.md        final 4-model table, Mac
  comparison_gcp.md        final 4-model table, GCP, mean ± std over 3 seeds
```

### Entry format, one per run

```
### Run <n>: <short name>        (<date>)
- Change from previous run: ...
- Why: ... (diagnosis from the improvement loop)
- Hardware: Mac M4 Pro | GCP <GPU type>
- Commit: <git hash>    Log dir: logs/<...>
- Command: <exact command>
- Params: <count>    Epochs: <n>    Train time: <hh:mm>
- val/CER: <x>    test/CER: <x> (recorded, not used for decisions)
- Diagnosis / takeaway: ...
```

Each architecture file ends with a **"Final configuration"** block naming the chosen run.

**Metric:** character error rate (CER) = (substitutions + deletions + insertions) / number of characters. **Lower is better.** It can go above 100% early in training. The baseline target is about 30% val CER.

---

## 7. Hardware strategy: Mac for development, GCP for the final comparison

- **Days 1–4 on the Mac:** all building, tuning and final runs. This is free, already working, and fast to iterate on.
  - The 40-epoch final run of each architecture forms the **Mac comparison table**.
- **Day 5 on GCP:** all 4 final configurations × 3 seeds, run in parallel on identical hardware.
  - This forms the **GCP comparison table** (mean ± std).
- **Check across machines:** if the ranking matches on both, that's strong evidence it's real. If it differs, the models are within noise, and the report says so instead of naming a winner.
- **Expected difference** between machines: about 0.5–2 CER points, similar to changing the seed and not systematic. Settings tuned on the Mac carry over.
- **Training time** is compared only within one machine, never across.
- **GCP setup** is started on day 1–2, not day 5.

---

## 8. Working agreements

- **Concepts:** before or as any technique enters the code, Claude explains it in plain language in `results/concepts.md`:
  - what it is;
  - why it should help here;
  - where it is used in the code.

  Samir should be able to explain it in an oral check, which the course reserves the right to hold.
- **Research:** Claude uses web search to find improvement methods, and cites sources in `concepts.md` or the run entry.
- **Parallel work:** Claude trains and records in the background (workflow / background runs) while Samir and Claude plan the next architecture.
- **Version control:** results files and code changes are committed to the private repo `Schanna02/emg2qwerty`. `data/` is never committed.

---

## 9. Compromises and trade-offs

| # | Decision | What we gain | What we give up |
|---|---|---|---|
| C1 | One architecture per day | Fits 4 architectures plus extras into 7 days | Limited tuning per model, so results show "reasonably tuned" models, not their best possible |
| C2 | 40-epoch final runs (repo default is 150) | About 1 hr per run instead of 3.5–4 hrs; matches the course's reference (~30% CER) | Models that learn slowly (likely the Transformer) may be under-trained, so H3 must be discussed with this caveat |
| C3 | Mac for development, GCP for the final comparison | Fast free iteration plus a clean final comparison on one hardware type | Two sets of numbers to keep apart; GCP setup time and credits |
| C4 | Select on validation only (1 session, 14 min) | An honest test score | The val set is small and noisy, so close calls need seed repeats |
| C5 | 3 seeds only for final models | Affordable error bars on headline claims | Tuning decisions are single-seed, apart from close calls |
| C6 | (d) with whole-session subsets (4/8/12/16) | No leakage between sessions; realistic "fewer recording days" | Only 4 points per curve; date coverage varies by subset |
| C7 | (b) run only on the best model, using GCP for parallel runs | Keeps (b) in the plan without slowing Mac development | Results may not hold for other architectures; depends on GCP being set up by day 2 |
| C8 | Greedy CTC decoding only, no kenlm language model | Works now. kenlm can't be built until Xcode Command Line Tools are reinstalled. | Lower CER than an LM decoder could reach. Same for all models, so the comparison stays fair. |
| C9 | Chunked test inference for the Transformer | Makes full-session testing possible | Test conditions differ slightly from TDS/RNN, which must be stated in the report |
| C10 | Roughly matched parameter counts | Wins reflect architecture, not size | Some architectures may perform better at sizes we don't try |
| C11 | Directions (c), (e), (f) out of scope | Focus | Less breadth for creativity points, offset by doing two directions |

---

## 10. Decision: how the model code is built

**Decided Nov 30: option 2**, Claude's recommendation, accepted by Samir. The options considered:

1. **One Lightning module per architecture**, with its own config file in `config/model/`. Each is self-contained and easy to explain, but there is some duplicated training code.
2. **One generic CTC module with interchangeable encoders.** The shared front end (spectrogram normalization + rotation-invariant MLP) and CTC head are written once, and the encoder is picked in the config (`tds | lstm | gru | hybrid | transformer`).
   - All models get the identical front end, head, loss and training loop, which makes the comparison fairer.
   - Slightly more refactoring up front.
3. **Separate scripts outside the repo's training system.** Fastest to hack, but loses Hydra configs, logging and checkpointing. Not recommended.

**Why option 2:** only the encoder changes between models, which is exactly the claim the comparison makes. It's also the easiest structure to describe in the Methods section.

- **What it touches:** `emg2qwerty/lightning.py` (generalize `TDSConvCTCModule`), `emg2qwerty/modules.py` (new encoders), `config/model/` (one config per architecture).
- **Check:** the TDS run through the generic module must match the original module's results within seed noise, so the baseline stays valid.

---

## 11. Still open

- Exact GCP machine type, chosen during GCP setup.
- Uncommitted fix: `emg2qwerty/decoder.py` makes the kenlm import optional, which training needs on this Mac. It should be committed before day 1 runs so every run maps to a commit.

---

## 12. Change log

- 2026-11-30: Plan created from the brainstorming session.
- 2026-11-30:
  - Code structure decided: generic module with swappable encoders (section 10).
  - (b) is no longer optional.
  - Samir has time, so the constraint is laptop compute: parallel work moves to GCP from day 2, and the fallback order is updated.
