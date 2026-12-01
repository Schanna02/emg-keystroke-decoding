# GCP budget ledger

**Ceiling: $250 of the $300 free-trial credit** (Samir, Nov 30: "use it until 250 ... make sure it doesn't take any of my money"). $50 of credit is a buffer that's never planned to be spent. The rules are in [project_plan.md](project_plan.md) section 7a.

**Before every launch:** add a row with the *estimated* cost and check that the running total stays ≤ $250. After the VM stops, replace the estimate with the actual hours and cost.

| Date | VM | Hours | Rate | Cost | Running total | Purpose |
|---|---|---|---|---|---|---|
| 2026-11-30 | emg-bench (g2-standard-4, L4, on-demand, europe-west4-c) | 0.25 (19:17–19:32 PST) | ~$0.78 | ~$0.20 | ~$0.20 | Setup + L4 speed benchmark (done; VM stopped) |
| 2026-11-30 | emg-bench resized to g2-standard-8, then g2-standard-16 (L4) | est. 0.6 total (hard stop 1 h each) | ~$0.9–1.3 | **est. ~$0.70** | est. ~$0.90 | CPU-count speed test |
| from 2026-11-30 | emg-bench boot disk, 100 GB balanced (VM stopped) | n/a | ~$0.33/day | accrues | | Kept so the data and venv can be reused; delete when GCP work ends |

## Notes

- **Credit (Nov 30):** $300 Google Cloud free trial (expires 2027-03-01), upgraded to a paid account so GPUs are allowed. The $50 course coupon wasn't used because the request link couldn't be found. Cap raised to **$250** (see top).
- **Project:** `genial-diagram-516402-b6`. Compute Engine, Cloud Billing Budgets and Cloud Quotas APIs are enabled.
- **Budget alerts:** "emg2qwerty cap 250", $250/year on this project, alerts at 20/50/80/90/100%. **Credits are excluded**, so alerts track real usage even while the trial credit pays. Alerts only notify; the VM run-time limits are what actually stop spending.
- **GPU quota (Nov 30):**
  - L4 per region in us-central1: 1.
  - **GPUS_ALL_REGIONS: 1.** Requested with contact schanna@g.ucla.edu (Samir approved) and approved immediately (preference `gpus-all-regions-1`).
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
