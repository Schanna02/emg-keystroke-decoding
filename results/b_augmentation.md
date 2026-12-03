# (b) Augmentation ablation on the best model (conv + Conformer)

Hypothesis H4 (project_plan.md section 4): removing augmentation causes overfitting, ranked band rotation > SpecAugment > temporal jitter.

- All runs: GCP L4 (emg-alt3, queue 4 additions, `scripts/gcp/queues/q4_additions.txt`), `model=conformer`, lr 1e-3, 40 epochs, seed 1501, commit dec0783 (clean). Each run removes one transform from the training pipeline with a `transforms.train=[...]` override (checked locally with `--cfg job`). Test is chunked (window 625, stride 250).

| Run | Training transforms | val/CER | test/CER (chunked) | Best epoch | Train time |
|---|---|---|---|---|---|
| all on (`aug/gcp_conformer_all_on_40ep`) | rotation, jitter, logspec, SpecAugment | 13.74 | 14.31 | 34 | 30 min |
| no band rotation | jitter, logspec, SpecAugment | 13.20 | 14.42 | 38 | 29 min |
| no temporal jitter | rotation, logspec, SpecAugment | 15.75 | 15.73 | 39 | 29 min |
| no SpecAugment | rotation, jitter, logspec | 12.96 | 14.98 | 30 | 26 min |
| all off | logspec only | 13.87 | 15.54 | 38 | 24 min |

## First read (Dec 2, ~01:00; to be revisited with the train-loss curves)
- **At 40 epochs, no single augmentation is clearly needed.** Only "no jitter" is worse than "all on" by 2.0 val points (exactly at the bar); everything else is within ±0.8 on val.
- **H4's ranking is not supported** so far: removing band rotation didn't hurt (this is a single-user, single-band setup, so the rotation variety may matter less than across users), and jitter mattered most.
- On test, "all on" is best and "all off" worst (14.31 vs 15.54), a hint that augmentation helps generalization a little, but within noise.
- 40 epochs may be too short for overfitting to show (the "no SpecAugment" run peaked earliest, epoch 30, which is the expected overfitting sign). Next: compare train loss vs val CER curves; consider 150-epoch "all on" vs "all off" if the budget allows.

## Follow-up: 150 epochs, all on vs all off, Mac (Dec 2)

| Run | val/CER | test/CER (chunked) | Best epoch | Train time | Commit |
|---|---|---|---|---|---|
| all on = Mac Conformer final (`transformer/mac_conformer_final_150ep`) | 12.78 | 13.14 | 138 | 3.5 h (GPU shared) | 77376b9 |
| all off (`aug/mac_conformer_all_off_150ep`) | 13.85 | **15.67** | 134 | 1.8 h (GPU alone) | 9deec25 (clean) |
| no temporal jitter (`aug/mac_conformer_no_jitter_150ep`) | **14.98** | **15.97** | 135 | 1.8 h (GPU alone) | ec676fd (clean) |

- Command: `scripts/run_experiment.sh aug/mac_conformer_all_off_150ep model=conformer trainer.max_epochs=150 'transforms.train=[${to_tensor},${logspec}]'` (override confirmed in the run's saved config).
- **Takeaway:** with longer training, augmentation helps **test by 2.5 points** (13.14 vs 15.67) but val by only 1.1. Augmentation's main effect is on generalization to the unseen test session, which is what it's for. The val set (1 session) is too small and close to training to show it reliably — consistent with the 40-epoch results, where "all on" also had the best test CER.
- Caveat: one seed each; the test numbers aren't used for decisions, but here they are the point of the experiment (reported, not tuned on).
- **No-jitter follow-up** (command as above with `'transforms.train=[${to_tensor},${band_rotation},${logspec},${specaug}]'`): val 14.98, test 15.97. Removing jitter alone costs **2.2 val / 2.8 test** points vs all on, a real difference by the 2-point rule, and it reproduces the 40-epoch finding (+2.0). **Temporal jitter is the augmentation that matters most for this model**, the opposite of H4's predicted ranking.
- Odd detail: no-jitter is slightly worse than all-off on val (14.98 vs 13.85), i.e. rotation + SpecAugment without jitter didn't help. One seed each, so this ordering (a 1.1-point gap) is within noise and isn't claimed.
- Why jitter might matter here (hypothesis for the write-up): the Conformer has the finest time resolution of our models (attention over every step after 2× downsampling), so it can latch onto exact left/right-hand timing; jitter breaks that shortcut.


## 3 seeds at 150 epochs, GCP (queue 7, Dec 2–3)

Same configs as the Mac follow-ups, run on GCP (emg-alt5, L4) with seeds 1501–1503 so they compare against the GCP Conformer finals ("all on", 3 seeds, [comparison_gcp.md](comparison_gcp.md)).

| Setting | Seed | Run | val/CER | test/CER (chunked) | Best epoch | Commit |
|---|---|---|---|---|---|---|
| all on | 1501–1503 | GCP Conformer finals | 12.21 ± 0.16 | 13.90 ± 0.55 | | |
| no temporal jitter | 1501 | `aug/gcp_conformer_no_jitter_150ep_s1501` | 14.69 | 16.21 | 124 | 094766d |
| no temporal jitter | 1502 | `aug/gcp_conformer_no_jitter_150ep_s1502` | 14.42 | 15.73 | 131 | 094766d |
| no temporal jitter | 1503 | `aug/gcp_conformer_no_jitter_150ep_s1503` | 14.18 | 16.79 | 147 | 094766d |
| all off | 1501 | `aug/gcp_conformer_all_off_150ep_s1501` | 13.45 | 15.69 | 141 | 094766d |
| all off | 1502 | `aug/gcp_conformer_all_off_150ep_s1502` | 13.03 | 15.65 | 136 | 094766d |
| all off | 1503 | `aug/gcp_conformer_all_off_150ep_s1503` | 13.91 | 16.25 | 106 | 094766d |

| Setting (3 seeds) | val/CER | test/CER (chunked) |
|---|---|---|
| all on | **12.21 ± 0.16** | **13.90 ± 0.55** |
| no temporal jitter | 14.43 ± 0.26 | 16.24 ± 0.53 |
| all off | 13.46 ± 0.44 | 15.86 ± 0.34 |

**What the seeds show (Dec 3):**
- **Both ablations are clearly worse than all on,** on val and on test, on every seed (worst all-on seed 12.38 val < best ablation seed 13.03). The 150-ep single-seed Mac results are reproduced.
- **Removing jitter alone is worse on val than removing everything** (14.43 vs 13.46; every no-jitter seed is worse than every all-off seed, and the Mac shows the same, 14.98 vs 13.85). On test the two overlap (16.24 vs 15.86). So the augmentations interact: rotation + SpecAugment *without* jitter seem to hurt. Explaining it would need the other combinations (e.g. jitter only), which were not run.
- **All off costs more on test than on val** (+1.96 vs +1.25), so augmentation mostly buys generalization to the unseen test session.
- H4's predicted ranking (rotation > SpecAugment > jitter) stays reversed: jitter is the one that matters.

All 6 runs: commit 094766d, emg-alt5 (us-central1-c), ~1.5–1.8 h each. Logs (no checkpoints) fetched to `logs/fetched/emg-alt5/aug_logs.tgz`.
