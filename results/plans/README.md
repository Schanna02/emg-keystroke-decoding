# How this project was planned

This folder and [project_plan.md](../project_plan.md) are the planning record: what I discussed with Claude Code before building anything, what we decided, and how the plans held up. A day-by-day summary is in [daily_log.md](../daily_log.md). The results files (`01_tds.md` … `d_data_efficiency.md`) record what each run found; the change log (section 12 of `project_plan.md`) records every decision as it happened, with the date and the reason.

## The process

Each stage followed the same steps:

1. **Brainstorm.** Before any code, I talked the stage through with Claude: what I wanted out of it, the options, and what each would cost. Claude laid out two or three approaches with a recommendation; I picked.
2. **Design.** The decisions went into a written design that I approved.
3. **Implementation plan.** The design was broken into small tasks, each with its tests written first.
4. **Execution.** Claude implemented the tasks and ran the experiments. When reality disagreed with the plan, the change was recorded as a dated ruling rather than made silently.
5. **Outcome.** Each plan file now starts with an outcome section saying how each task actually ended.

## The documents, in order

| Date | Document | Stage | What was decided |
|---|---|---|---|
| Nov 30 | [project_plan.md](../project_plan.md) | Brainstorm → design for the whole project | Directions (a) + (b) + (d); hypotheses H1–H5; the per-architecture tuning loop; the 2-point decision rule; val-only selection; Mac for development and GCP for the final comparison; budget; schedule. Section 10: one shared CTC module with swappable encoders (Claude's recommendation, my choice). Section 9: trade-offs I accepted. |
| Nov 30 | [2026-11-30-day1-tds-baseline.md](2026-11-30-day1-tds-baseline.md) | Implementation plan | Run recording, baseline reproduction, the shared module refactor, TDS tuning, GCP setup. |
| Nov 30 | `project_plan.md` change log | Design (days 2–3) | LSTM/GRU design (size-matched, try bigger only if it underfits) and the hybrid code, planned in the change log and in `02_rnn.md` / `03_hybrid.md` ("Design" and "Run order" sections) rather than in separate files, because they reused the Day 1 machinery. |
| Dec 1 | [2026-12-01-day4-transformer-design.md](2026-12-01-day4-transformer-design.md) | Brainstorm → design | Transformer as a three-step ladder (plain → conv + Transformer → conv + Conformer) so nothing reasonable is left untested; only the winner gets finals; chunked testing for every model. |
| Dec 1 | [2026-12-01-day4-transformer.md](2026-12-01-day4-transformer.md) | Implementation plan | Chunked test pass, `TransformerEncoder`, MPS checks, re-tests. |
| Dec 1–2 | `project_plan.md` change log, `scripts/gcp/queues/*.txt` | Planning (b), (d) and seeds | Each GCP queue file says in its header what it runs and why (e.g. q7: 3 seeds for the augmentation finding, which I approved Dec 2). |

## Plan vs what happened

| Planned (Nov 30) | What happened |
|---|---|
| 7-day schedule, one architecture per day, Dec 1–4, write-up Dec 6–7 | All four architectures done by Dec 1 night (GCP ran in parallel with the Mac, and later days' code was written while earlier runs trained). Experiments finished Dec 3 morning; report done Dec 3. |
| Tuning runs at 15 epochs | Changed to 40 epochs after Day 1: 15 epochs never got past the CTC blank plateau. |
| GCP: $45 ceiling on the $50 course credit | Coupon not found; $300 free trial with a $250 ceiling. Spent ~$47. |
| 3 seeds on GCP for the final comparison | Done for all four models, plus 3 seeds for the two augmentation conditions, plus extra Mac seeds for the top two models. |
| (b) ablation at 40 epochs | Done, then extended: the 40-epoch result looked too short, so I added 150-epoch runs, then 3 seeds of them. |
| (d) at fixed epochs | First attempt confounded data with number of updates; redone with equal training steps. |
| H2 (hybrid best), H3 (Transformer doesn't win), H4 (rotation > SpecAugment > jitter) | All three not supported: the Conformer won, and jitter was the augmentation that mattered most. The report says so. |

Problems found along the way (three Apple GPU problems: the long test pass, BatchNorm gradients, LSTM dropout; the launcher hazard, a fresh VM re-running finished jobs, a wrong claim about chunked vs full testing) are each recorded in the change log with how they were found and fixed.
