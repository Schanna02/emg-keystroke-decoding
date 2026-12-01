# GCP budget ledger

**Ceiling: $45 of $50 credit.** The rules are in [project_plan.md](project_plan.md) section 7a.

**Before every launch:** add a row with the *estimated* cost and check that the running total stays ≤ $45. After the VM stops, replace the estimate with the actual hours and cost.

| Date | VM | Hours | Rate | Cost | Running total | Purpose |
|---|---|---|---|---|---|---|

## Notes

- **Credit (Nov 30):** $300 Google Cloud free trial (expires 2027-03-01), upgraded to a paid account so GPUs are allowed. The $50 course coupon wasn't used because the request link couldn't be found. The cap stays at **$45**.
- **Project:** `genial-diagram-516402-b6`. Compute Engine, Cloud Billing Budgets and Cloud Quotas APIs are enabled.
- **Budget alerts:** "emg2qwerty cap 45", $45/year on this project, alerts at 50/80/100%. **Credits are excluded**, so alerts track real usage even while the trial credit pays. Alerts only notify; the VM run-time limits are what actually stop spending.
- **GPU quota (Nov 30):**
  - L4 per region in us-central1: 1.
  - **GPUS_ALL_REGIONS: 0 (blocking).** An increase to 1 needs a contact email; pending Samir's OK.
- **Confirmed prices:** not checked yet. Estimate: g2-standard-4 $0.71/hr on-demand, $0.28/hr spot.
- **Measured L4 speed:** not measured yet
