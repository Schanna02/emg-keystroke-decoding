# Final Project Plan: Keystroke Prediction from sEMG

- **Course:** UCLA ECE C147A/C247A, Fall 2026, Final Project (Handout #18)
- **Due:** Monday, Dec 7, 2026, 11:59 PM PST
- **Plan written:** Sunday, Nov 30, 2026
- **Subject:** #89335547 only, using the course splits in `config/user/single_user.yaml` (16 train / 1 val / 1 test session)
- **Status:** Approved Nov 30. **Complete (Dec 3):** all experiments run, report written. How the planning worked and how each plan turned out: [plans/README.md](plans/README.md).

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
- Run (b) on the best model. I decided on Nov 30 that it's required, not optional.
- Save every run in `results/` so the report can be written from it.
- I can explain every concept used in the code (`results/concepts.md`).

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
  - Measured on baseline TDS: about 1.7 train batches/s, 120 batches/epoch, so about 1.5 min/epoch. **40 epochs takes about 1 hour; 150 epochs about 3.75 hours** (run overnight).
  - CTC loss has no Apple GPU version and falls back to the CPU. Every run needs `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- **GCP:** **$250 ceiling on the $300 free-trial credit.** I want to use the credit fully, but none of my own money can be spent, so $50 of the credit stays as an untouched buffer. (Started Nov 30 as a $45 ceiling on a $50 course credit; raised the same day when the coupon couldn't be found and the trial was used instead.) See section 7a for the budget and guardrails, and `gcp_budget.md` for the ledger.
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
| 1 | Mon Dec 1 | **TDS baseline:** reproduce about 30% val CER at 40 epochs (the course's reference) to validate the pipeline; light tuning. Start GCP setup. **Overnight:** TDS final run at 150 epochs. |
| 2 | Tue Dec 2 | **LSTM/GRU** (required recurrent). Finish the GCP setup with a short test run. **Overnight:** final run at 150 epochs. |
| 3 | Wed Dec 3 | **CNN+RNN hybrid.** **Overnight:** final run at 150 epochs. |
| 4 | Thu Dec 4 | **Transformer**, including chunked test inference. **Overnight:** final run at 150 epochs. |
| 5 | Fri Dec 5 | On GCP: remaining **(d) data efficiency** runs, **(b) augmentation ablation** on the best model, and any **final-comparison seeds** not already run. Final seeds start as soon as each architecture is finalized (from day 2), so they don't all land on day 5 if the GPU quota is only 1. |
| 6 | Sat Dec 6 | Write-up: figures, tables, draft |
| 7 | Sun Dec 7 | Finish the write-up, buffer for reruns, submit before 11:59 PM PST |

**Working mode:** while Claude builds, trains and records one architecture in the background, I plan the next one with Claude. Long runs go overnight where possible.

**Parallelism:** I have the time; the limit is the laptop, which runs **one training job at a time** (two concurrent jobs would share the same GPU and each run at about half speed). So:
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
- **Runs:** all on / no rotation / no jitter / no SpecAugment / all off, all at **40 epochs**. "All on" reuses the best model's 40-epoch check run.
- **Measured by:** val CER, and the gap between train loss and val CER.

### (d) Training data efficiency (on TDS, best RNN-type model, Transformer)

**H5: CER improves with more data, with diminishing returns. The Transformer's curve is steepest at 100%; TDS's flattens earliest.**
- **Setup:** 4 / 8 / 12 / 16 **whole** training sessions, spread across recording dates, each subset contained in the next. Val and test are unchanged.
- **Epochs:** all (d) runs use **40 epochs**. The 16-session points reuse each architecture's 40-epoch check run (section 5), not the 150-epoch final, so every point on a curve has the same training length.
- **Measured by:** CER against minutes of training data, one curve per architecture.

---

## 5. Procedure for each architecture (days 1–4)

### Run budget: about 5 runs, about 3 hours of daytime plus one overnight run

| Run | Length | When | Purpose |
|---|---|---|---|
| Smoke test | 20 batches, about 1 min | Day | Catch crashes and shape bugs before spending an hour |
| Tuning, 1–2 runs | about 15 epochs, about 20 min each | Day | Learning rate first, then size (hidden units, layers) |
| Check run | 40 epochs, about 1 hr | Day | Confirms the chosen settings before committing overnight. Also the 100% point for (d), and the "all on" run for (b). |
| **Final** | **150 epochs, about 3.75 hrs** | **Overnight** | The run that goes in the Mac comparison table |
| Seed repeat | 40 epochs | Day, only if needed | Settle close tuning calls |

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
- **Same training budget** for every final run: 150 epochs, same scheduler and batch size, unless a change is recorded and justified. Within (b) and within (d), every run is 40 epochs.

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

- **Days 1–4 on the Mac:** all building and tuning during the day, plus the final run overnight. This is free, already working, and fast to iterate on.
  - The 150-epoch overnight final run of each architecture forms the **Mac comparison table**.
- **Day 5 on GCP:** all 4 final configurations × 3 seeds at 150 epochs, run in parallel on identical hardware. That's about 4× the credits of 40-epoch runs, so check the balance during GCP setup.
  - This forms the **GCP comparison table** (mean ± std).
- **Check across machines:** if the ranking matches on both, that's strong evidence it's real. If it differs, the models are within noise, and the report says so instead of naming a winner.
- **Expected difference** between machines: about 0.5–2 CER points, similar to changing the seed and not systematic. Settings tuned on the Mac carry over.
- **Training time** is compared only within one machine, never across.
- **GCP setup** is started on day 1–2, not day 5.

## 7a. GCP budget: $300 trial credit, hard ceiling $250

> **Updated Nov 30:** this section was written for the original $50 credit / $45 ceiling. The ceiling is now **$250** of the $300 free trial (see section 2 and the change log). The guardrails below still apply with $250 in place of $45; the live numbers are in `gcp_budget.md`.

**Prices (Nov 30, us-central1, `g2-standard-4` = 1× NVIDIA L4, 4 vCPU, 16 GB):** about **$0.71/hr on-demand** and about **$0.28/hr spot**, from Google's accelerator-optimized pricing table. The spot figure must be confirmed in the console during setup.

**Estimate** (assumes 150 epochs ≈ 2 h on an L4; replaced by the measured speed after the day 2 benchmark):

| Item | GPU-hours | Cost (on-demand) |
|---|---|---|
| Setup, smoke test, speed benchmark | ~2 | ~$1.50 |
| (d): 9 runs × 40 epochs on 4/8/12 sessions | ~3 | ~$2 |
| (b): 4 runs × 40 epochs | ~2.5 | ~$2 |
| Final comparison: 4 models × 3 seeds × 150 epochs | ~24 | ~$17 |
| Persistent disk, about 1 week | n/a | ~$2 |
| **Total** | **~31** | **~$25** |

**Guardrails** (all are required, not optional):

1. **Budget alerts:** a billing budget of $250 (originally $45) with email alerts at 20%, 50%, 80%, 90% and 100%. Alerts only notify; they don't stop spending, so guardrails 2–4 do the actual limiting.
2. **No VM can run forever:**
   - every VM is created with `--max-run-duration` (expected run length + 1 h) and `--instance-termination-action=STOP`;
   - every training job ends with the VM shutting itself down.
3. **Spending ledger, `results/gcp_budget.md`:**
   - one line per VM session: date, machine, hours, cost, running total;
   - before launching anything, add its estimated cost and check the total stays under $250 (originally $45).
4. **Recompute after the benchmark:** on day 2, measure real L4 epoch time, replace the estimate above, and confirm the plan fits before launching any final-comparison runs.
5. **Clean up:** delete VMs and disks when done; no static IPs and no snapshots; the console's billing page must show $0/day afterwards.

**If the budget gets tight,** cut in this order:
1. Run final seeds as **spot** VMs (about 60% cheaper; `train.py` resumes from `last.ckpt` if a run is preempted and restarted in the same run directory).
2. Reduce to **2 seeds**.
3. Run the GCP comparison at **40 epochs** (Mac finals stay at 150).

**GPU quota:** new projects often get only 1 L4 per region. If so, runs go one after another, which costs the same but takes longer. Final seeds are therefore started as each architecture is finalized (days 2–5) instead of all on day 5. If the measured speed allows, 2 runs can share one L4 on a `g2-standard-8` (more CPUs for data loading).

Sources: [GCP accelerator-optimized pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized?hl=en), [GCP GPU pricing](https://cloud.google.com/products/compute/gpus-pricing), [Holori g2-standard-4 calculator](https://calculator.holori.com/gcp/vm/g2-standard-4).

---

## 8. Working agreements

- **Concepts:** before or as any technique enters the code, Claude explains it in plain language in `results/concepts.md`:
  - what it is;
  - why it should help here;
  - where it is used in the code.

  I need to be able to explain it in an oral check, which the course reserves the right to hold.
- **Research:** Claude uses web search to find improvement methods, and cites sources in `concepts.md` or the run entry.
- **Parallel work:** Claude trains and records in the background (workflow / background runs) while I plan the next architecture with Claude.
- **Version control:** results files and code changes are committed to the private repo `Schanna02/emg-keystroke-decoding` (renamed from `emg2qwerty` on Dec 3). `data/` is never committed.

---

## 9. Compromises and trade-offs

| # | Decision | What we gain | What we give up |
|---|---|---|---|
| C1 | One architecture per day | Fits 4 architectures plus extras into 7 days | Limited tuning per model, so results show "reasonably tuned" models, not their best possible |
| C2 | Tune short (15–40 epochs), final runs at 150 epochs (overnight on the Mac, parallel on GCP) | Lower CER; slow learners (the Transformer) aren't cut off early, so H3 is fairer; costs no extra days | Settings tuned on short runs may not be best at 150, because the learning-rate decay stretches with the run length. Uses about 4× the GCP credits. **Fallback if credits are tight:** GCP comparison at 40 epochs; Mac finals stay at 150. |
| C3 | Mac for development, GCP for the final comparison | Fast free iteration plus a clean final comparison on one hardware type | Two sets of numbers to keep apart; GCP setup time and credits |
| C4 | Select on validation only (1 session, 14 min) | An honest test score | The val set is small and noisy, so close calls need seed repeats |
| C5 | 3 seeds only for final models | Affordable error bars on headline claims | Tuning decisions are single-seed, apart from close calls |
| C6 | (d) with whole-session subsets (4/8/12/16), at 40 epochs | No leakage between sessions; realistic "fewer recording days"; affordable | Only 4 points per curve; date coverage varies by subset; absolute CER is higher than the 150-epoch finals, so curves are compared to each other, not to the final table |
| C7 | (b) run only on the best model, using GCP for parallel runs | Keeps (b) in the plan without slowing Mac development | Results may not hold for other architectures; depends on GCP being set up by day 2 |
| C8 | Greedy CTC decoding only, no kenlm language model | Works now. kenlm can't be built until Xcode Command Line Tools are reinstalled. | Lower CER than an LM decoder could reach. Same for all models, so the comparison stays fair. |
| C9 | Chunked test inference for the Transformer | Makes full-session testing possible | Test conditions differ slightly from TDS/RNN, which must be stated in the report |
| C10 | Roughly matched parameter counts | Wins reflect architecture, not size | Some architectures may perform better at sizes we don't try |
| C11 | Directions (c), (e), (f) out of scope | Focus | Less breadth for creativity points, offset by doing two directions |
| C12 | GCP capped at $250 of the $300 trial credit (originally $45 of $50), on-demand by default | Never exceed the credit; simpler than spot (no preemptions) | If the L4 turns out slow, we fall back to spot, fewer seeds, or 40-epoch GCP finals (section 7a) |

---

## 10. Decision: how the model code is built

**Decided Nov 30: option 2.** Claude recommended it and I accepted. The options considered:

1. **One Lightning module per architecture**, with its own config file in `config/model/`. Each is self-contained and easy to explain, but there is some duplicated training code.
2. **One generic CTC module with interchangeable encoders.** The shared front end (spectrogram normalization + rotation-invariant MLP) and CTC head are written once, and the encoder is picked in the config (`tds | lstm | gru | hybrid | transformer`).
   - All models get the identical front end, head, loss and training loop, which makes the comparison fairer.
   - Slightly more refactoring up front.
3. **Separate scripts outside the repo's training system.** Fastest to hack, but loses Hydra configs, logging and checkpointing. Not recommended.

**Why option 2:** only the encoder changes between models, which is exactly the claim the comparison makes. It's also the easiest structure to describe in the Methods section.

- **What it touches:** `emg2qwerty/lightning.py` (generalize `TDSConvCTCModule`), `emg2qwerty/modules.py` (new encoders), `config/model/` (one config per architecture).
- **Check:** the TDS run through the generic module must match the original module's results within seed noise, so the baseline stays valid.

---

## 11. Resolved decisions (Nov 30)

Nothing is open.

| Item | Decision |
|---|---|
| kenlm decoder fix | Committed. The `emg2qwerty/decoder.py` kenlm import is optional; training uses greedy decoding. |
| GCP machine | `g2-standard-4` (1× NVIDIA L4, 24 GB), us-central1, on-demand. Budget: $300 trial credit, hard ceiling $250 (originally $50 / $45), guardrails in section 7a. Changed to `g2-standard-8` after the CPU-count test (see `gcp_budget.md`). |
| LSTM vs GRU | Decided on day 2 from data: both are tried in the short tuning runs, and the one with lower val CER is kept. The loser is recorded in `02_rnn.md`. |
| RNN inside the hybrid | Whichever won on day 2, so the hybrid differs from the plain RNN only by its conv front end. |
| (d) session subsets | Chosen by Claude before any (d) run: spread across recording dates, each subset contained in the next, listed in `d_data_efficiency.md`. |
| Transformer test chunks | 4 s chunks (matching the training windows) with overlap, finalized and recorded on day 4. |

### Day 1 order

1. Commit the decoder fix (done).
2. Create the `results/` files and `concepts.md`.
3. Run the TDS baseline at 40 epochs on the **original** module and check it reproduces about 30% val CER.
4. Build the shared module with swappable encoders.
5. Check that TDS through the new module matches step 3 within seed noise.
6. Light TDS tuning.
7. Overnight: TDS final run at 150 epochs.

---

## 12. Change log

- 2026-11-30: Plan created from the brainstorming session.
- 2026-11-30:
  - Code structure decided: generic module with swappable encoders (section 10).
  - (b) is no longer optional.
  - I have time, so the constraint is laptop compute: parallel work moves to GCP from day 2, and the fallback order is updated.
- 2026-11-30: Final runs move from 40 to 150 epochs (my decision):
  - overnight on the Mac, parallel on GCP;
  - tuning stays short;
  - (b) and (d) stay at 40 epochs (Claude's call) so each experiment is internally consistent and GCP credits are spent on the final comparison;
  - C2 and C6 updated.
- 2026-11-30:
  - Decoder fix committed.
  - GCP machine set to L4.
  - LSTM/GRU, hybrid RNN, (d) subsets and Transformer chunking decided (section 11).
  - Plan approved.
- 2026-11-30: I set the GCP budget to the $50 credit with a $45 hard ceiling (superseded later that day, see below).
  - Added section 7a: prices, estimate, guardrails, cut order.
  - Final seeds staggered from day 2 in case of a 1-GPU quota.
  - Added C12.
- 2026-11-30: GCP credit source changed to the **$300 free trial** (upgraded to paid so GPUs work), because the $50 coupon link couldn't be found.
  - The $45 cap and all guardrails are unchanged.
  - The budget excludes credits, so alerts fire on real usage.
- 2026-11-30: Found that the Apple GPU (MPS) gives wrong results on the full-session test pass (test CER 457% vs 28.4% on CPU).
  - The test pass now runs on CPU for Mac runs (see `01_tds.md` Run 1b).
- 2026-11-30: **GCP cap raised from $45 to $250.** I decided to use the $300 trial up to $250, and never any of my own money.
  - Budget alerts at 20/50/80/90/100% of $250, credits excluded.
  - GPU quota approved (1).
  - L4 benchmark: about 43 s/epoch on g2-standard-4, no faster than the Mac, because the 4 vCPUs are the bottleneck.
  - Details in `gcp_budget.md`. Next steps waited on my decision.
- 2026-11-30: GCP findings:
  - g2-standard-8 is the sweet spot (29 s/epoch; 150 epochs ≈ 1.3 h).
  - The 2-GPU quota request was denied.
  - **GPUs (L4 and T4) are often sold out in every zone tried.**
  - So the **Mac stays the primary machine** for everything on the critical path, including the Mac comparison table. GCP is an **opportunistic second worker**: queued runs (seeds, (b), (d), extra sweeps) start whenever capacity exists.
  - Claude proposed an automatic retry loop, and I agreed.
- 2026-11-30: **GCP bonus worker set up** (my decision).
  - `scripts/gcp/retry_queue.sh` retries every 15 min for up to 48 h: first the existing VM, then a fresh VM in other zones.
  - When it gets a GPU, it fetches the earlier test job's results (to confirm the auto-power-off flow) and starts queue 1: TDS learning rate 1e-3 / 2e-3 / 5e-4 at 40 epochs, plus (d) TDS on 4/8/12 sessions, all on GCP so they compare on one machine.
  - **(d) subsets:** `config/user/single_user_train{4,8,12}.yaml`, nested and spread over recording days; generated by `scripts/make_data_subsets.py` and checked by `emg2qwerty/tests/data_subsets_test.py`.
  - The Mac stays the main machine.
- 2026-11-30: **LSTM (day 2) design decided** (my call):
  - bidirectional LSTM, size-matched to TDS (3 layers × 256 per direction);
  - LSTM vs GRU tried at 40 epochs;
  - gradient clipping 1.0, dropout 0.2;
  - 40-epoch tuning runs;
  - **try a bigger LSTM only if the size-matched one underfits.**
- 2026-11-30 (evening): **MPS BatchNorm bug found and fixed** (commit 282c5d4).
  - Found because GCP TDS (Run G1, val 21.95) beat the identical Mac run (Run 2, 27.94) by 6 points.
  - Apple GPU `BatchNorm2d` gave wrong weight/bias gradients; `MpsSafeBatchNorm2d` replaces it. TDS final rerun with the fix (`01_tds.md` Run F2).
- 2026-11-30 (night): **Overnight plan, agreed before I went to sleep:** email me when the TDS final finishes; then start Day 2 straight away; retry failed runs until they succeed; then the LSTM track (40 ep → lr check → 150-ep final). Update emails go from my iCloud address to my Gmail at every step start and finish. Battery guard added after the Mac dropped to 7% (pause training on battery < 10%).
- 2026-12-01 01:07: **GCP got a GPU** after ~2 h of retries (every zone sold out from ~23:00). The retry loop created a fresh VM `emg-alt` in us-central1-a; queue 2 started 01:13 and ran every job with exit 0.
- 2026-12-01 ~04:30: **Second Apple GPU bug: MPS LSTM ignores inter-layer dropout** (commit 812dd0c).
  - Symptom: Mac LSTM 40 ep val 59.9 vs GCP 19.4 for the identical run. The Mac's 150-ep LSTM (22.84) was worse than GCP's 40-ep one.
  - Investigation (systematic, one piece at a time): LSTM forward/gradients on MPS vs CPU match (≤ 2.5e-6); gradient clipping matches; a full training step (real data, CTC, Adam, clipping) from identical weights gives identical losses for 25 steps with dropout off. Only remaining difference: on MPS, train-mode LSTM output = eval-mode output, i.e. dropout skipped. GRU on MPS is fine.
  - Fix: `RecurrentEncoder.layerwise_forward` runs one layer at a time on MPS during training and applies dropout itself, using the same weights (old checkpoints still load). Tests added; suite 76/76.
  - Confirmed: Mac LSTM 40 ep with the fix = 20.23 (GCP 19.38). Mac LSTM Runs 1–3 and F0 marked as affected; the 150-ep LSTM final rerun with the fix.
  - A dropout-off control (`rnn/gcp_lstm_nodropout_40ep`) queued on GCP to measure the effect of dropout directly.
  - Claude emailed me the finding.
- 2026-12-01 ~05:00: **Decisions by the 2-point rule (val only):**
  - **GRU beats LSTM** on GCP (16.77 vs 19.38) → GRU is the recurrent winner and the hybrid uses a GRU. GRU lr checks queued on GCP (GRU is ~12× slower on the Apple GPU, so GRU work stays on GCP).
  - **TDS lr 2e-3 beats 1e-3 by 2.01** at 40 ep on GCP (19.94 vs 21.95) → a 150-ep TDS final at lr 2e-3 queued on the Mac. Borderline: F2 (lr 1e-3, 18.54) stays unless the new final beats it by 2.
  - **Mac comparison row for "LSTM / GRU" uses the LSTM** (the fixed 150-ep LSTM final); the GCP comparison uses the winner. Reason: a 150-epoch GRU on the Mac would take more than a day.
- 2026-12-01 ~06:00: **Day 3 code written while runs finished** (I asked for the Day 3 code to start right away rather than wait for the runs; commit afa2d81).
  - `HybridEncoder(downsample=d)`: average-pool time by d between the conv blocks and the RNN, so the GRU runs on 1/d as many steps (faster; standard in speech models). No new parameters; d = 1 is unchanged.
  - `CTCModule.emission_lengths`: encoders can report `output_lengths()`, so CTC gets correct lengths with downsampling (the old code assumed no downsampling).
  - CTC feasibility checked over all 4,047 train/val windows: minimum slack 223 steps at d = 2, 149 at d = 3.
  - `config/model/hybrid_gru.yaml` (2 TDS blocks → 2 × 224 BiGRU, dropout 0.2, clip 1.0). Suite 85/85.
  - Code pushed to the GCP VM; the queue reordered so Day 3 runs go right after the GCP TDS final: hybrid-GRU lr 2e-3 / 5e-4, downsample 2 / 3 (40 ep each), then the GRU lr checks and the dropout control.
  - The GCP VM has a 10-hour hard stop (11:07 PST) that can't be changed while it runs; anything unfinished resumes from its checkpoint when it's restarted.
- 2026-12-01 ~06:15: Before leaving for work, I asked for email updates and for everything to be documented, including the discussions about fixes and changes, not only the results. GCP queue emails added (`gcp_watch.sh`, polls every 10 min) alongside the Mac run emails.
- 2026-12-01 ~09:00: **TDS stays at lr 1e-3.** The 150-ep Mac final at lr 2e-3 (Run F3) got 19.32 vs F2's 18.54: the borderline 40-epoch edge didn't hold. GCP's 150-ep TDS final (19.36) agrees with the Mac within 0.8, so the Mac numbers are trustworthy after the BN fix.
- 2026-12-01 ~09:00: **Mail.app hung (~07:00–09:00);** 4 update emails didn't send. Restarted Mail; `email.sh` now times out after 90 s, retries 3×, restarts Mail if it's hung, and logs failures. Claude sent me a catch-up email.
- 2026-12-01 ~09:20: **Hybrid GRU keeps lr 1e-3** (5e-4: 17.19, 2e-3: 20.07, 1e-3: 16.39). **(d) attempt 2 done:** 4/8/12/16 sessions → 30.93/24.61/22.60/21.95 with equal steps (`d_data_efficiency.md`).
- 2026-12-01 ~09:30: **Mac speed check for the hybrid:** GRU on MPS is ~6× slower than LSTM (2.13 vs 0.34 s/step), but downsampling by 2 or 3 brings a 150-ep GRU hybrid to ~6 or ~4.5 h, feasible overnight. GRU on MPS verified correct (identical training steps to CPU). So the **Mac hybrid row can use the winning GRU hybrid** instead of an LSTM stand-in, if downsampling doesn't hurt (GCP d = 2/3 results due ~10:15 / ~10:50). `hybrid.yaml` now also exposes `downsample` (commit cb10fef).
- 2026-12-01 ~09:45: **Hybrid downsample 2 chosen** (GCP 40 ep: 15.11 vs 16.39 without). A tie by the 2-point rule, but it's not worse and it halves the GRU cost on the Mac, so it's used for both hybrid finals (ruling in `03_hybrid.md` Run H3). The Mac hybrid GRU 150-ep final started 09:43 (~7.8 h). The GCP hybrid final was inserted into the queue right after the d = 3 run; the GRU lr checks follow.
- 2026-12-01 ~10:15: **Day 4 planned.** I wanted to try all three Transformer variants so nothing reasonable was left untested, so it's a ladder: A plain, B conv + Transformer, C conv + Conformer. Only the winner of the 40-epoch screens gets the 150-epoch finals; I saw no reason to spend 150-epoch runs on variants the screens had already ruled out. **Every model is tested both ways** (full session and chunked), so the Transformer's test conditions match. Design and plan in `results/plans/2026-12-01-day4-transformer*.md`. Branch `day1-tds` pushed to GitHub (private) as a backup; plan: merge to main after today's review, then push at the end of each day.
- 2026-12-01 ~10:30: **Day 4 code done** (commits 368a590, 40a25a6, a609239): chunked test pass; `TransformerEncoder` (A/B/C configs, all within 4% of TDS size); MPS checks pass for all three (including Conformer's BatchNorm1d). Suite 110/110.
- 2026-12-01 ~10:30: **Found and fixed a launcher hazard** (commit 96ada20). `run_experiment.sh` used one shared code folder for all runs, so starting a second run after a new commit would have switched the code under the running hybrid final (and recorded the wrong commit). Now there's one folder per commit. Caught before it happened.
- 2026-12-01 ~10:35: **Chunk settings fixed by measurement** (commit c2378c4). Window 625 / stride 500 inflated the LSTM's test CER from 15.24 to 23.00 (extra insertions near window edges). Stride 250 (1.5 s margins) gives 15.19. TDS: chunked = full exactly (21.44). Details in `04_transformer.md`.
- 2026-12-01 ~10:37: **GCP login expired** (gcloud needs an interactive `gcloud auth login`). The VM keeps running and still stops itself at 11:07 (Google-side limit), so no cost risk, but it can't be restarted until I log in again; Claude emailed me. Queue 3 is ready (`scripts/gcp/queues/q3_day4_and_rest.txt`).
- 2026-12-01 ~10:38: **Transformer screens moved to the Mac** (B, then C, then A, 40 epochs each) so Day 4 isn't blocked by GCP and the ladder is compared on one machine. They share the GPU with the hybrid final (hybrid 1.31 → 1.93 s/step; its finish moves to about 7 PM).
- 2026-12-01 ~11:55: **Transformer screens B and C done** (Mac, 40 ep): conv + Transformer 15.95, **conv + Conformer 13.07** (best 40-epoch result so far; chunked test 14.50). Hybrid GRU d = 3 on GCP: 14.82, a tie with d = 2, so the finals keep d = 2 (ruling in `03_hybrid.md` Run H4).
- 2026-12-01 ~11:53: **GCP queue 3 started on a fresh VM** (emg-alt2, us-central1-c) after emg-alt hit its 10 h stop and every zone was out of L4s for ~25 min. The hybrid GCP final restarted from epoch 0 (its checkpoint is on emg-alt's disk).
- 2026-12-01 ~14:00: **Plain Transformer (A) is very slow on the Mac** (~15 min/epoch, epoch 5/40, still at the 100% plateau) and slows the hybrid final (now epoch 76/150, finish ~6:15 PM). I chose to keep everything running as is. Branch pushed to GitHub at 13:45 (Days 1–4 so far); merge to main after the hybrid final is recorded tonight.
- 2026-12-01 ~15:35: **GCP queue 3 finished** (emg-alt2 stopped itself). Hybrid GRU GCP final: **val 13.20, test 14.33 full / 14.26 chunked**, best finished model so far. GRU lr 5e-4: 16.24; lr 2e-3: 25.68 (too high). LSTM no-dropout control finished; its numbers are on the VM's disk (fetch later).
- 2026-12-01 ~15:45: I asked about a software update. Nothing was installed; only Command Line Tools 27.2 is pending. Decided not to restart until the hybrid final is recorded and pushed (~7:45 PM).
- 2026-12-01 ~18:04: **GCP queue 4 launched** (Conformer lr 5e-4 / 2e-3 at 40 ep, then its 150-ep GCP final) after I asked why GCP was off (queue 3 had finished and the VM powers itself off). Every zone was out of L4s; the retry loop keeps trying every 10 min.
- 2026-12-01 ~18:30: **Day 3 done.** Mac hybrid GRU final (d = 2): val **14.13**, test **15.11** full / **15.02** chunked, best epoch 93, 8.8 h. A tie with the Mac LSTM (14.33 / 15.24) by the 2-point rule; GCP copy 13.20 / 14.33. Hybrid row of `comparison_mac.md` filled. Suite 110/110; branch merged into main (fast-forward) and pushed.
- 2026-12-01 ~19:22: **GCP queue 4 running** on fresh VM emg-alt3 (us-central1-b) after ~70 min of no L4s.
- 2026-12-01 ~20:50: **Conformer keeps lr 1e-3** (GCP 40 ep: 5e-4 → 14.11, 2e-3 → 14.33; Mac 1e-3 → 13.07). GCP Conformer final started 20:23. Mac Conformer final at epoch 98/150 (best val 13.42 so far). Plain Transformer A at epoch 28/40 (best 29.51), crawling while it shares the GPU.
- 2026-12-01 ~21:00: GCP had a free slot, so I asked for it to be kept busy with more testing. **Appended to the live GCP queue** (`scripts/gcp/queues/q4_additions.txt`): (b) augmentation ablation on the Conformer (all on / no rotation / no jitter / no SpecAugment / all off, 40 ep; a GCP all-on run so (b) is on one machine) and (d) Conformer at 4/8/12 sessions (4800 steps each). Override syntax checked locally (`--cfg job`). Whatever the 6 h stop (~01:14) cuts off resumes in the next queue.

- 2026-12-01 ~21:05: **Mac overnight: (d) for the hybrid GRU (d = 2)** at 4/8/12 sessions (4800 steps each), starting automatically once the Conformer final and the plain Transformer screen finish. Ruling: the hybrid is the "best RNN-type model" for (d) (Mac final 14.13 vs LSTM 14.33, a tie; the hybrid is the stronger GCP model, 13.20, and its 16-session point is H3). Cost if wrong: the LSTM curve would need 3 more runs.
- 2026-12-01 ~22:05: **Mac Conformer final: val 12.78, test 13.14 (chunked)**, the best Mac model; all four rows of `comparison_mac.md` now filled. Ranking on the Mac: Conformer 12.78 < hybrid GRU 14.13 ≈ LSTM 14.33 < TDS 18.54.
- 2026-12-01 ~22:19: **Plain Transformer (A) screen: val 24.04** (chunked test 24.92). Ladder: A 24.04 → B 15.95 → C 13.07; each step (conv front end, then conv inside attention) is a real improvement. Mac (d) hybrid runs started automatically (4 sessions first).
- 2026-12-02 ~00:56: **GCP Conformer final: val 12.07, test 13.49 (chunked)**, best GCP model. **(b) ablation done** (`b_augmentation.md`): all on 13.74, no rotation 13.20, no jitter 15.75, no SpecAugment 12.96, all off 13.87 (val); only jitter removal reaches the 2-point bar, so H4's ranking isn't supported at 40 epochs. (d) Conformer 4-session run started on GCP; it will be cut off by the 01:14 stop and resume in the next queue. Mac (d) hybrid: 4 sessions → val 24.30, test 24.88; 8 sessions running. Day 4 merged into main and pushed.
- 2026-12-02 ~01:26: **GCP queue 5 launched on fresh VM emg-alt4 (europe-west4-b)**: us-central1 had no L4 when emg-alt3 stopped. Fresh VM, so the (d) Conformer 4-session run restarts from 0.
- 2026-12-02 ~03:37: **Mac (d) hybrid curve done:** 4/8/12 sessions → val 24.30 / 19.05 / 16.57 (16 = H3, 15.11). Better than TDS at every size, by the most at the smallest size.
- 2026-12-02 ~03:40: **gcloud login expired again** (re-auth needed every ~16 h for this account). Queue 5 is unaffected (runs on the VM, stops itself by ~11:26), but it can't be checked or fetched until I run `gcloud auth login`.

- 2026-12-02 ~03:50: **Mac (idle) runs a (b) follow-up:** Conformer 150 epochs with **all augmentation off** (`aug/mac_conformer_all_off_150ep`), to compare with the Mac final (all on, 12.78). The 40-epoch ablation may be too short for overfitting to show; this tests that directly. Cost if not useful: ~3 h of otherwise idle Mac time.
- 2026-12-02 ~05:25: **(b) 150-epoch follow-up:** Conformer with all augmentation off: val 13.85, test 15.67 (chunked), vs all on 12.78 / 13.14. Augmentation helps test by 2.5 points at 150 epochs; the 40-epoch ablation understated it. Mac idle until the next decision.
- 2026-12-02 ~05:30: **Mac runs a second (b) follow-up:** Conformer 150 epochs **without temporal jitter** (`aug/mac_conformer_no_jitter_150ep`), the only single augmentation that mattered at 40 epochs (15.75 vs 13.74). Tests whether that holds with full training. ~1.8 h.
- 2026-12-02 ~07:15: **(b) no-jitter 150-ep follow-up: val 14.98, test 15.97** vs all on 12.78 / 13.14. Jitter matters most (reproduces the 40-epoch result); H4's ranking is reversed. Mac idle; gcloud login still expired (waiting on me).
- 2026-12-02 ~07:30: I asked whether the Mac had anything left to run. Required Mac work (one 150-ep final per architecture) is done. **Mac now runs extra seeds for the top two** so the Mac table also gets error bars and the Conformer-vs-hybrid gap (1.35 val) can be judged against seed noise: Conformer s1502, s1503 (~1.8 h each), then hybrid GRU s1502 (~5–6 h with the GPU to itself). GCP seeds stay the headline table.
- 2026-12-02 ~09:45: I re-logged in to gcloud from my phone (`gcloud auth login --no-launch-browser`, code pasted into the session; the first attempt picked my personal account and was rejected, second used the UCLA account).
- 2026-12-02 ~09:47: **Queue 5 results:** (d) Conformer 4/8/12 → 22.40 / 17.41 / 16.06 (best at every size; recorded in `d_data_efficiency.md` with all three curves). GCP seeds: Conformer s1502 12.18 / 14.52, s1503 12.38 / 13.70; hybrid s1502 13.82 / 14.65; hybrid s1503 running (done ~10:35, VM stops itself).
- 2026-12-02 ~12:55: **Hybrid GCP seed 1503: 13.58 / 14.93** (chunked 15.15). GCP 3-seed means so far: **Conformer val 12.21 ± 0.16, test 13.90 ± 0.55; hybrid val 13.53 ± 0.31, test 14.65 ± 0.30 (full; chunked 14.69 ± 0.45).** Every Conformer seed beats every hybrid seed on val. Queue 5 done; queue 6 (GRU ×3, TDS ×2) restarted emg-alt4 at 12:18 and is running (done ~21:00–22:00). Mac Conformer seed 1502: 12.21 / 13.75; seed 1503 running.

- 2026-12-02 ~13:50: **comparison_gcp.md created** (Conformer, hybrid complete; TDS 1/3, GRU 0/3 pending queue 6). **Figures** in `results/figures/` (`make_figures.py` → fig1 architectures (GCP seeds), fig2 Mac training curves, fig3 data efficiency, fig4 augmentation; PDF + PNG). Colors: reference palette slots 1–4 in fixed order, one color per model across all figures; the palette validator could not be run (no Node.js on the Mac), so every figure also has a legend and direct labels. Re-run the script when the queue 6 seeds land.
- 2026-12-02 ~14:10: **Report skeleton** `report/main.tex` (NeurIPS 2024 preprint style; needs `neurips_2024.sty` from the NeurIPS site to build). Abstract, methods and results drafted from `results/` with a source comment per section; `\todo{}` marks pending numbers (TDS/GRU seeds) and the parts I still had to provide (intro, discussion, conclusion, name). Hypotheses scored: H1 half-supported (RNN beats TDS, but its val→test gap is smaller, not larger), H2 not supported, H3 supported for plain attention but refuted for the Conformer, H4 ranking reversed, H5 diminishing returns supported.
- 2026-12-02 ~14:30: I approved (1) recovering the TDS chunked re-test and the LSTM no-dropout control from the stopped VMs' disks, and (2) more seeds for the (b) finding. **Ruling on (2):** the seeds run on GCP as **3 seeds each** (1501–1503) of no-jitter and all-off at 150 epochs, not 2 extra seeds next to the Mac singletons, because the "all on" baseline with 3 seeds is the GCP Conformer finals, and Mac and GCP numbers aren't mixed in one comparison. 6 runs (~$10.50) instead of the 4 (~$6) discussed. Cost if wrong: ~$4.50 of credit. Queue 7 starts when queue 6's VM stops.
- 2026-12-02 ~14:45: **Recovered the stopped VMs' logs** (emg-alt, emg-alt2, emg-alt3 → `logs/fetched/<vm>/`) by attaching each disk read-only to a temporary e2-small VM (deleted after; disks reattached as boot). Also copied the GCP TDS final's best checkpoint for the chunked re-test (running on the Mac CPU).
- 2026-12-02 ~14:55: **Correction to the MPS LSTM bug.** The recovered no-dropout control (20.65 vs 19.38 with dropout) showed missing dropout can't explain the Mac's 59.9. Re-tested: with gradients on, PyTorch 2.3's MPS LSTM with dropout > 0 computes corrupted outputs (390% off, 4× norm, deterministic), not merely "no dropout"; the first diagnosis had been measured with gradients off. The fix (`layerwise_forward`) is unaffected and re-verified. `02_rnn.md` and `concepts.md` corrected (the "dropout helps escape the plateau" claim was withdrawn).
- 2026-12-02 ~15:10: GCP TDS final re-tested chunked on the Mac CPU: 21.22 = full session = the original CUDA test. Items (1) done; (2) queued as queue 7.
- 2026-12-02 ~15:40: I asked Claude to draft the introduction and discussion; drafts written into `report/main.tex` (with `report/refs.bib`, 6 references to verify before submitting). Every number in them traces to results/; the jitter explanation is marked as an untested hypothesis, with a TODO to update after the queue 7 seeds.
- 2026-12-02 ~16:30: **Report front/back matter.** I gave my name (Samir Hanna); solo project; course ECE C247A (I wrote it as "ECE 247/C247"; handout #18 says C147A/C247A, so the graduate number C247A is used); Prof. Suhas Diggavi, no TA help. Switched `neurips_2024` to the `[final]` option the handout requires (was `preprint`). Added Acknowledgments, Contribution Statement (solo) and a drafted AI Usage Statement (handout requires it; I'll confirm the wording). From here on I give Claude the information and Claude makes the report edits.
- 2026-12-02 ~18:40: Queue 6 status: GRU s1501 val 14.24 / test 14.37 full / 14.48 chunked; GRU s1502 15.11 / 15.76 / 15.39; TDS s1502 19.32 / 21.29 / 21.29. TDS s1503 running, GRU s1503 last; VM hard stop ~22:20 PST may cut GRU s1503, in which case queue 7 reruns it first (run_queue skips finished runs). Mac: queued hybrid seed 1503 (150 ep) after hybrid s1502, so the Mac table has 3 seeds for the top two models (keeps the Mac busy overnight, ~02:30 finish).
- 2026-12-02 ~19:00: **Documentation voice and budget cleanup (my request).** The constraints section still said "$50 credit, $45 ceiling"; updated to the $250 ceiling on the $300 trial everywhere it is stated as current (section 2, 7a, C12, section 11), keeping the original $45 as history. I asked that my quoted remarks stay in the records but be written in my own voice, so the results files and plans now state my decisions in the first person ("I decided ...") instead of quoting chat messages; what Claude did is still attributed to Claude. AI Usage Statement rewritten to give a fuller account of my role (questions, decisions, setup, review) alongside what Claude Code did.
- 2026-12-02 ~19:10: Recorded the finished queue 6 runs in `comparison_gcp.md` (BiGRU s1501/s1502, TDS s1502; commit 39221e9 on the VM) and the Mac Conformer seeds 1502/1503 in `comparison_mac.md` (Mac Conformer mean 12.16 ± 0.65 val, matching GCP 12.21). Pushing results to GitHub as each one finishes, at my request.
- 2026-12-02 ~19:25: Mac hybrid seed 1502 done: val 13.54, test 14.72 full / 15.09 chunked (6.2 h). Mac hybrid seed 1503 starts next (~01:45 finish).
- 2026-12-02 ~20:15: GCP TDS seed 1503 done (val 18.61, test 21.79; best epoch 128). **TDS 3-seed: 19.10 ± 0.42 val, 21.43 ± 0.31 test.** Filled into comparison_gcp.md, the report (abstract, Table 1, conclusion; GCP val→test gap now 2.3 from the 3-seed means) and fig 1 (BiGRU shown with its 2 seeds until s1503 lands). BiGRU s1503 started 20:10 on emg-alt4.
- 2026-12-02 ~22:15: **GCP BiGRU seed 1503 done** (val 14.98, test 15.30 full / 14.11 chunked, best epoch 139). **The 3-seed table is complete:** Conformer 12.21 < hybrid 13.53 < BiGRU 14.78 ± 0.47 < TDS 19.10 (val); BiGRU test 14.66 ± 0.66 chunked. BiGRU total params 5.64 M (counted from the config). This seed's chunked-vs-full difference (1.19) is larger than any earlier run, so the report's "at most 0.25" claim was corrected to "0.3 on average, at most 1.2" (methods + limitations), and the H2 bullet now uses the GCP hybrid-vs-BiGRU comparison. Fig 1 regenerated.
- 2026-12-02 ~22:25: Queue 6's VM stopped at its 10 h limit after all 5 runs finished (~$9.50, ledger updated). Queue 7 (augmentation seeds) launcher started its retry loop at 22:21; no L4 free in any zone yet, retrying every 10 min (fresh VM emg-alt5 allowed).
- 2026-12-02 ~22:55: **Queue 7 started on a fresh VM (emg-alt5, us-central1-c)** after ~25 min of no L4s. Problem: queue 7 began with the queue 6 lines as a safety net, and `run_queue` only skips runs whose results are on *the same disk*; on a fresh VM it started re-training BiGRU s1501, which would have used ~10 of the 12 hours before the augmentation runs. Fix: rewrote the queue file on the VM to keep only the augmentation lines and stopped the duplicate run (4 min lost). Lesson: leftover lines must be checked against where the finished results actually live. Also: my first `pkill -f` matched its own SSH command line and killed the session; retried with the `[r]nn` pattern trick. 6 Conformer runs × ~1.8 h ≈ 10.8 h, inside the 12 h stop (~10:45 Dec 3). The partial BiGRU dir on emg-alt5 must not be fetched.
- 2026-12-03 ~00:50: First augmentation seed on GCP: no jitter s1501 val 14.69, test 16.21 (vs all-on 12.21 / 13.90), reproducing the Mac no-jitter result (14.98 / 15.97).
- 2026-12-03 ~01:40: Mac hybrid seed 1503 done (val 13.80, test 14.46 full / 14.52 chunked, 6.3 h). **Mac 3-seed means: hybrid 13.82 ± 0.30, Conformer 12.16 ± 0.65 val**, both matching GCP (13.53, 12.21); every Mac Conformer seed beats every Mac hybrid seed. Report caption and methods updated. The Mac is now idle; nothing required is left for it.
- 2026-12-03 ~02:20: GCP all-off s1501: val 13.45, test 15.69 (Mac all-off 13.85 / 15.67). Same pattern as on the Mac: removing only jitter hurts val more than removing everything (14.69 vs 13.45), while on test both are ~2 points worse than all on.
- 2026-12-03 ~04:10: GCP no-jitter s1502: val 14.42, test 15.73.
- 2026-12-03 ~05:40: GCP all-off s1502: val 13.03, test 15.65. Note the run finished 1.5 h after the previous one: the Conformer runs on emg-alt5 take ~1.5 h each, so queue 7 should end ~08:40.
- 2026-12-03 ~07:30: GCP no-jitter s1503: val 14.18, test 16.79. No-jitter 3 seeds done: val 14.43 ± 0.26, test 16.24 ± 0.53. Last run (all off s1503) ends ~09:15.
- 2026-12-03 ~09:05: **Queue 7 complete.** All off s1503: val 13.91, test 16.25. 3-seed (b): no jitter 14.43 ± 0.26 / 16.24 ± 0.53, all off 13.46 ± 0.44 / 15.86 ± 0.34, vs all on 12.21 / 13.90. Removing jitter alone is worse on val than removing all three (every seed, both machines). Report: augmentation results paragraph rewritten with the 3-seed numbers, the discussion TODO replaced by the interaction observation, the test-vs-val claim updated to the GCP 3-seed numbers (2.0 vs 1.3); fig 4 right panel now GCP 3 seeds with seed dots. Logs fetched (aug only; emg-alt5's partial BiGRU dir deliberately not fetched). The VM powers itself off ~15 min after its queue empties.
- 2026-12-03 ~09:10: **Report finished (no TODOs left).** Wrote the Results discussion as prose (hypotheses H1–H3 with the 3-seed numbers), the correctness-checks lesson, and the Conformer-literature tie-in; cited SpecAugment. References checked (emg2qwerty against the README BibTeX, arXiv 2410.20081 added). Installed `tectonic` (Homebrew) to build the PDF locally and added the official `neurips_2024.sty` to report/. Build: no warnings, **main text ends at the top of page 6 (limit 7)**. Layout fixes after looking at the pages: the title's forced line break removed; Figure 1 now alone at 0.8 width; training curves and data efficiency share Figure 2; augmentation is its own Figure 3 at 0.9 width (it was unreadably small); training-curve end labels removed (they collided; the legend stays). Built PDF at report/main.pdf; Overleaf-ready zip at report/overleaf/report_overleaf.zip.
- 2026-12-03 ~09:15: **Final review before merging to main.** Test suite: 110 passed (decoder_test excluded as always: needs kenlm, LM decoding out of scope). No secrets or data in the diff; code unchanged since the last merge (only results, report and queue files). Noted the fresh-VM caveat in q7's header. Merged `day1-tds` → `main` (fast-forward) and pushed.
- 2026-12-03 ~13:00: **Plans updated (my request).** I noticed the plan files still read as written: checkboxes unticked, the $45 ceiling, no record of how each task ended. Added an outcome section to each plan file (Day 1, Day 4 design, Day 4 plan), ticked the boxes (`[~]` where a task was done with changes), and wrote `plans/README.md`: how the project was planned (brainstorm → design → plan → execution), where each stage's planning lives, and planned vs actual.
- 2026-12-03 ~15:00: **Daily log written (my request):** `results/daily_log.md`, what we did each day (Nov 30 – Dec 3) in plain words, linking back to this change log. **emg-alt4 copied** to `logs/fetched/emg-alt4/` (1.43 GB incl. checkpoints, sha256 matched on both ends); its 5 queue 6 results.json files match comparison_gcp.md exactly. Every GCP run named in results/ now has a local results.json. Temporary VM emg-fetch4 deleted.
- 2026-12-03 ~16:00: **GCP cleaned up (my approval: copy everything first, then delete).** Copied each remaining disk's full logs incl. checkpoints to `logs/fetched/<vm>/full.tgz` (emg-alt 1.6 GB, emg-alt3 1.1 GB, emg-alt2 481 MB, emg-alt5 688 MB without the partial duplicate BiGRU run, emg-bench 1.3 GB, emg-worker empty), sha256 matched on both ends for every file. Then deleted all 7 VMs and their disks and the temporary helpers. `gcloud compute instances list` and `disks list` both return 0 items: nothing left on GCP that can cost money. Local only (logs/ is gitignored).
- 2026-12-03 ~16:15: Renamed the GitHub repo to `Schanna02/emg-keystroke-decoding` (my choice); GitHub redirects the old name. Local `origin` updated.
- 2026-12-03 ~16:30: Repo is public (my choice, for my résumé). Added a project README on top of the course README (results table, findings, repo map, how to reproduce), plus a GitHub description and topics. Checked the public repo for private info: no keys, coupon, credentials or personal email in the files.
- 2026-12-03 ~16:45: **Personal email removed from the public history (my request).** Rewrote the author/committer email on my 120 commits to my GitHub no-reply address; files unchanged (same tree hash), the 16 original Meta and course-staff commits untouched (same IDs as upstream). Old → new commit IDs in `results/commit_map.md`, because results files cite the commit each run used. Backup of the pre-rewrite repo: `../emg2qwerty-backup-2026-12-03.bundle` (outside the repo). Future commits use the no-reply address.
