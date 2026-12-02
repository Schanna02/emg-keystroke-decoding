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
