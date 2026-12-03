# GCP budget ledger

**Ceiling: $250 of the $300 free-trial credit** (my decision, Nov 30: use the trial credit up to $250, and make sure none of my own money is ever charged). $50 of credit is a buffer that's never planned to be spent. The rules are in [project_plan.md](project_plan.md) section 7a.

**Before every launch:** add a row with the *estimated* cost and check that the running total stays ≤ $250. After the VM stops, replace the estimate with the actual hours and cost.

| Date | VM | Hours | Rate | Cost | Running total | Purpose |
|---|---|---|---|---|---|---|
| 2026-11-30 | emg-bench (g2-standard-4, L4, on-demand, europe-west4-c) | 0.25 (19:17–19:32 PST) | ~$0.78 | ~$0.20 | ~$0.20 | Setup + L4 speed benchmark (done; VM stopped) |
| 2026-11-30 | emg-bench as g2-standard-8, then g2-standard-16 (L4) | ~0.35 (03:52–04:10 UTC) | ~$0.9–1.3 | ~$0.40 | ~$0.60 | CPU-count speed test + 2-jobs-on-1-GPU test |
| 2026-11-30 | emg-bench g2-standard-8, queue smoke test | ~0.1 (VM powered itself off) | ~$0.9 | ~$0.10 | ~$0.70 | Test of start → run → auto-power-off; result not yet fetched (zone out of L4s on restart) |
| 2026-11-30 | queue 1 (`scripts/gcp/queues/q1_tds_lr_and_d.txt`): 1 × 40-ep TDS (lr 1e-3) + 3 × (d) subsets, g2-standard-8 L4 | ~1.0 (21:34–22:30 PST, powered itself off) | ~$0.95 | ~$0.95 | ~$1.65 | Done: all 4 runs exit 0 |
| 2026-11-30 | emg-fetch (e2-small, CPU only) | ~0.05 | ~$0.02 | ~$0.01 | ~$1.66 | Read results off the stopped VM's disk while its zone had no L4s (disk detached, mounted read-only, reattached) |
| queued 2026-11-30 | queue 2 (`scripts/gcp/queues/q2_rnn_tds_lr_d2.txt`, live: more can be appended): LSTM + GRU, hybrid × 2, TDS lr 2e-3/5e-4, (d) attempt 2 × 3, TDS 150-ep GCP final | est. ~6 (hard stop 10) | ~$0.95 | **est. ~$6.00** | est. ~$7.70 | Starts automatically when an L4 frees up (retry every 10 min) |
| 2026-11-30 | emg-worker (g2-standard-8, L4, us-central1-b) | ~0.15 (22:53–23:02 PST) | ~$0.85 | ~$0.13 | ~$1.80 | Setup + data download OK, but every queued run failed instantly (no `logs/` dir on a fresh VM); then stopped by the retry loop's safety check after a self-inflicted SSH kill. Fixed in 6f63a03. Lost the GPU on restart (stockout). |
| 2026-12-01 | emg-alt (g2-standard-8, L4, us-central1-a, fresh VM created by the retry loop at 01:07 PST) | est. ~8 (hard stop 10, 01:07–~11:00 PST) | ~$0.85 | **est. ~$7–8.50** | est. ~$9–10.30 | Runs queue 2. First run (`rnn/gcp_lstm_40ep`) confirmed training at 01:15. |
| 2026-12-01 | queue 3 on **emg-alt2** (fresh g2-standard-8 L4, us-central1-c; created 11:34 PST after every zone was out of L4s for ~25 min; queue started 11:53) | ~4 (11:34–~15:35 PST, queue finished; VM stopped) | ~$0.85 | **~$3.40** | ~$14 | Fresh VM, so the hybrid GCP final restarts from epoch 0 (its checkpoint is on emg-alt's disk) and the TDS chunked re-test (needs emg-alt's checkpoint) fails fast; re-run it from emg-alt later |
| 2026-12-01 | queue 4 (`scripts/gcp/queues/q4_conformer.txt`) on **emg-alt3** (fresh g2-standard-8 L4, us-central1-b, created 19:14 PST after ~70 min of no L4s anywhere): Conformer lr 5e-4 / 2e-3 (40 ep) + Conformer 150-ep GCP final; ~21:00 appended (b) ablation × 5 + (d) Conformer × 3 (`q4_additions.txt`) to fill the VM until its 6 h stop (~01:14) | est. ~6 (hard stop 6) | ~$0.85 | **est. ~$5.10** (max) | est. ~$17 | Day 4 winner: lr check, then GCP final |
| 2026-12-02 | queue 5 (`scripts/gcp/queues/q5_d_and_seeds.txt`) on **emg-alt4** (fresh g2-standard-8 L4, **europe-west4-b**, created 01:18, queue launched 01:26; hard stop ~11:26; europe ~10% pricier): (d) Conformer × 3 + Conformer and hybrid seeds 1502/1503 (150 ep) | est. ~9 (hard stop 10) | ~$0.85 | **est. ~$7.70** (max ~$8.50) | est. ~$27 | Overnight, unattended; powers off when done |
| 2026-12-02 | queue 6 (`scripts/gcp/queues/q6_remaining_seeds.txt`) on emg-alt4 after queue 5 stops (~10:40), or a fresh VM: GRU seeds 1501–1503 + TDS seeds 1502–1503 (150 ep) | ~10 (≈12:20–22:20 PST, hit its 10 h stop just after the last run finished) | ~$0.95 (europe) | **~$9.50** | ~$38 | Done: all 5 runs finished (GRU s1501–1503, TDS s1502–1503); GCP 3-seed table complete |
| 2026-12-02 | queue 7 (`scripts/gcp/queues/q7_aug_seeds.txt`) on **emg-alt5** (fresh g2-standard-8 L4, us-central1-c, created 22:44 PST after ~25 min with no L4s; queue 6 had finished, so the leftovers were dropped): any queue 6 leftovers + (b) Conformer no-jitter / all-off at 150 ep × seeds 1501–1503 | ~10.5 (22:44–~09:15 PST, powered itself off after the queue) | ~$0.85 | **~$9** | ~$47 | Done: 6 Conformer (b) runs, all exit 0 |
| from 2026-11-30 | stopped VMs' boot disks: emg-bench (europe-west4-c), emg-worker (us-central1-b), emg-alt (us-central1-a, has queue 2 logs and checkpoints), emg-alt2 (us-central1-c, has queue 3 logs), emg-alt3 (us-central1-b, has queue 4 logs) | n/a | ~$0.33/day each | accrues | | Kept for data, venv and results; delete when GCP work ends (I approve deletions first) |

## Notes

- **Credit (Nov 30):** $300 Google Cloud free trial (expires 2027-03-01), upgraded to a paid account so GPUs are allowed. The $50 course coupon wasn't used because the request link couldn't be found. Cap raised to **$250** (see top).
- **Project:** `genial-diagram-516402-b6`. Compute Engine, Cloud Billing Budgets and Cloud Quotas APIs are enabled.
- **Budget alerts:** "emg2qwerty cap 250", $250/year on this project, alerts at 20/50/80/90/100%. **Credits are excluded**, so alerts track real usage even while the trial credit pays. Alerts only notify; the VM run-time limits are what actually stop spending.
- **GPU quota (Nov 30):**
  - L4 per region in us-central1: 1.
  - **GPUS_ALL_REGIONS: 1.** Requested with contact schanna@g.ucla.edu (I approved) and approved immediately (preference `gpus-all-regions-1`).
- **Prices:**
  - not confirmed in the console yet;
  - estimate for g2-standard-4: about $0.71/hr on-demand in us-central1, likely about 10% more in europe-west4.
- **L4 availability (Nov 30, ~7 PM PST):** every zone tried in us-central1, us-east4, us-west1, us-east1, us-west4 and asia-east1 was **out of L4s**. **europe-west4-c had one.** Expect to retry zones when creating VMs.
- **Measured L4 speed (Nov 30, TDS, batch 32, g2-standard-4):**
  - **about 43 s/epoch** (2.9 it/s), about the same as the Mac M4 Pro (about 48 s/epoch);
  - the full test pass on CUDA works (`test_device: CUDAAccelerator`).
- **Bottleneck: CPU, not GPU.**
  - During training, all 4 vCPUs are at 100% while the GPU sits at 0–57%.
  - Data loading (spectrograms, augmentation) and per-batch greedy decoding run on the CPU, so a VM with more vCPUs should go faster.
- **Projected cost of the planned GCP work at measured speed** (150 epochs ≈ 1.8 h):
  - final comparison, 4 × 3 × 150 epochs: about 21.5 h ≈ **$17**;
  - (b) + (d) at 40 epochs: about 6 h ≈ $5;
  - well under the $250 cap.
- **GPU quota is 1 in total (all regions),** so only one GPU VM can run at a time. A request for 2 (Nov 30) was **denied**; normal for a new account.

### CPU-count speed test (Nov 30, TDS, same L4)

| Machine | vCPUs | Data workers | s/epoch | it/s |
|---|---|---|---|---|
| g2-standard-4 | 4 | 4 | 43 | 2.9 |
| **g2-standard-8** | 8 | 8 | **29** | **4.35** |
| g2-standard-16 | 16 | 12 | 27 | 4.7 |
| g2-standard-16, **2 jobs at once** | 16 | 6 each | 50 each | 2.55 each (5.1 combined) |

- **Decision: g2-standard-8, one job at a time.** 16 vCPUs adds only ~7%, and 2 jobs on one GPU adds only ~9% combined throughput while each job runs half as fast.
- **The remaining bottleneck is the single main training process,** which does per-batch greedy decoding and metrics on the CPU.
- **A 150-epoch TDS run is about 1.3 h on GCP vs about 2.2 h on the Mac.**

### Availability problem (Nov 30, ~8 PM PST)

- After the speed test, **europe-west4-c ran out of L4s**, so the stopped VM couldn't be restarted.
- A T4 probe (n1-standard-8 + T4) also hit **resource_availability in all 10 zones tried** (us-central1-a/b/c/f, us-east1-c/d, us-west1-a/b, us-east4-c, europe-west4-a).
- **Takeaway: GCP GPU capacity is not reliable on demand.** It can't be the only path for anything on the critical path.

### Getting results off a stopped VM when its zone has no GPUs
- A stopped G2 VM can't restart without an L4, and its machine type can't be changed to CPU-only.
- What worked:
  1. Detach its boot disk.
  2. Attach it **read-only** to a tiny e2-small VM; mount it and copy `logs/` (no checkpoints).
  3. Delete the tiny VM and reattach the disk as boot.
- **Better for next time:** have the queue copy each finished run's results somewhere that doesn't need the VM (e.g., a Cloud Storage bucket) before powering off.

**Dec 3, ~16:00: all VMs and disks deleted** after their logs and checkpoints were copied to the Mac (`logs/fetched/`, checksums verified). The account has no compute resources left; final spend ~$47 of the $250 ceiling, all from the free-trial credit.
