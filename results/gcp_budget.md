# GCP budget ledger

**Ceiling: $250 of the $300 free-trial credit** (Samir, Nov 30: "use it until 250 ... make sure it doesn't take any of my money"). $50 of credit is a buffer that's never planned to be spent. The rules are in [project_plan.md](project_plan.md) section 7a.

**Before every launch:** add a row with the *estimated* cost and check that the running total stays ≤ $250. After the VM stops, replace the estimate with the actual hours and cost.

| Date | VM | Hours | Rate | Cost | Running total | Purpose |
|---|---|---|---|---|---|---|
| 2026-11-30 | emg-bench (g2-standard-4, L4, on-demand) | est. 1.5 (hard stop 3) | ~$0.71 | **est. ~$1.10** | est. ~$1.10 | Setup + L4 speed benchmark |

## Notes

- **Credit (Nov 30):** $300 Google Cloud free trial (expires 2027-03-01), upgraded to a paid account so GPUs are allowed. The $50 course coupon wasn't used because the request link couldn't be found. Cap raised to **$250** (see top).
- **Project:** `genial-diagram-516402-b6`. Compute Engine, Cloud Billing Budgets and Cloud Quotas APIs are enabled.
- **Budget alerts:** "emg2qwerty cap 250", $250/year on this project, alerts at 20/50/80/90/100%. **Credits are excluded**, so alerts track real usage even while the trial credit pays. Alerts only notify; the VM run-time limits are what actually stop spending.
- **GPU quota (Nov 30):**
  - L4 per region in us-central1: 1.
  - **GPUS_ALL_REGIONS: 1.** Requested with contact schanna@g.ucla.edu (Samir approved) and approved immediately (preference `gpus-all-regions-1`).
- **Confirmed prices:** not checked yet. Estimate: g2-standard-4 $0.71/hr on-demand, $0.28/hr spot.
- **Measured L4 speed:** not measured yet
