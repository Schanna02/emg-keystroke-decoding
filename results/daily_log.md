# Daily log

What we did each day, in plain words. Every item has a dated entry with full details in the change log (section 12 of [project_plan.md](project_plan.md)); the numbers come from the results files. "We" is me working with Claude Code: I made the decisions, and Claude wrote the code and ran and monitored the jobs (see the AI Usage Statement in the report).

Results are val CER (used for every decision) unless marked test.

---

## Mon Nov 30: planning, pipeline, TDS baseline, cloud setup

**Planning**
- Brainstormed the whole project with Claude and wrote [project_plan.md](project_plan.md): directions (a) architecture comparison, (b) augmentation ablation, (d) data efficiency; hypotheses H1–H5; a 2-point rule for calling a difference real; validation-only selection.
- Chose one shared CTC module with swappable encoders, so only the encoder differs between models (section 10).
- Decided finals run 150 epochs; (b) and (d) stay at 40 epochs.
- Wrote the Day 1 implementation plan ([plans/2026-11-30-day1-tds-baseline.md](plans/2026-11-30-day1-tds-baseline.md)).

**Building and the TDS baseline**
- Built run recording: every run launches from a clean copy of a commit and writes `results.json`, so every number traces to exact code.
- Reproduced the course baseline: **27.38** (course reference ~30). Test CER on the Apple GPU came out at 457%; on CPU it was 28.40. **First Apple GPU problem:** Mac test passes run on CPU from then on.
- Refactored to the shared module; parity run 27.94, within the 2-point bar.
- Learning-rate sweep at 15 epochs was inconclusive (none got past the CTC blank plateau), so all later tuning used 40 epochs.

**Cloud (GCP)**
- The $50 course coupon couldn't be found, so I used the $300 free trial and set a **$250 ceiling** with budget alerts (never my own money).
- Benchmarked the L4 GPU: g2-standard-8 is the best value (~29 s/epoch). GPUs were often sold out, so Claude built a retry loop that grabs one whenever it frees up; the Mac stayed the main machine.
- Made the (d) data subsets (4/8/12 of the 16 sessions, nested).

**Problem found:** the GCP TDS run beat the identical Mac run by 6 points. Cause: **second Apple GPU problem**, wrong BatchNorm gradients. Fixed and the TDS final rerun with the fix.

**Day 2 design decided:** bidirectional LSTM size-matched to TDS, LSTM vs GRU compared, try bigger only if it underfits.

**Overnight:** TDS 150-epoch final on the Mac; email updates at every step start and finish (iCloud → Gmail). A battery guard was added after the Mac dropped to 7%.

---

## Tue Dec 1: RNN, hybrid and Transformer, all in one day

**Night/early morning**
- TDS Mac final (with the fix): **18.54**, test 21.44.
- GCP got a GPU at 01:07 after ~2 h of retries; queue 2 ran TDS lr checks, (d) TDS and the RNN comparisons.
- **Third Apple GPU problem:** the Mac LSTM scored 59.9 vs 19.4 for the identical GCP run. Claude tracked it down one piece at a time to the MPS LSTM with dropout; fixed with a layer-by-layer workaround (Mac LSTM then 20.23). Corrected on Dec 2: the MPS LSTM with dropout corrupts its outputs, not just skips dropout.
- **GRU beat LSTM** on GCP (16.77 vs 19.38), so the GCP table and the hybrid use the GRU. The Mac's recurrent row uses the LSTM because the GRU is ~6–12× slower on the Apple GPU.

**Morning**
- I asked for the Day 3 hybrid code to start right away instead of waiting; written while runs finished (hybrid with optional 2× time downsampling).
- I asked for everything to be documented, including the discussions behind fixes, plus email updates while I was at work.
- TDS keeps lr 1e-3 (a 150-epoch lr 2e-3 final got 19.32, worse). GCP TDS final 19.36, agreeing with the Mac.
- (d) redone with equal training steps (the first attempt confused less data with fewer updates): TDS 30.93 / 24.61 / 22.60 / 21.95 for 4 / 8 / 12 / 16 sessions.
- Hybrid: GRU, lr 1e-3, downsample 2 (15.11 at 40 epochs, half the compute). Mac and GCP hybrid finals started.

**Day 4 planned and built (~10:15–10:35)**
- I wanted every reasonable Transformer variant tried, so it became a ladder: A plain → B conv + Transformer → C conv + Conformer ([design](plans/2026-12-01-day4-transformer-design.md), [plan](plans/2026-12-01-day4-transformer.md)).
- Built chunked testing for every model (the 19-min test session doesn't fit through attention at once). The first chunk setting inflated LSTM test CER (23.0 vs 15.2); measured and fixed (stride 250).
- Claude found and fixed a launcher hazard: a new commit could have changed the code under a running job.

**Afternoon/evening**
- Transformer screens on the Mac (the GCP login had expired): **A 24.04 → B 15.95 → C 13.07**. The Conformer won.
- GCP hybrid final: 13.20, test 14.33. Mac hybrid final: 14.13, test 15.11. Day 3 done; branch merged to main.
- Conformer keeps lr 1e-3; finals started on both machines. GCP had a free slot, so I asked to keep it busy: queued the (b) augmentation ablation.
- Mac Conformer final: **12.78**, test 13.14. All four Mac rows filled.

**Overnight:** (d) hybrid curve on the Mac; (b) ablation and the GCP Conformer final on GCP.

---

## Wed Dec 2: seeds, (b) follow-ups, report draft

**Night/early morning**
- GCP Conformer final: **12.07**, test 13.49.
- (b) at 40 epochs: only removing temporal jitter mattered (15.75 vs 13.74). Since 40 epochs might be too short, the idle Mac ran 150-epoch follow-ups: all augmentation off 13.85 / test 15.67, no jitter 14.98 / 15.97, vs all on 12.78 / 13.14. Jitter mattered most, the opposite of H4's ranking.
- (d) hybrid curve: 24.30 / 19.05 / 16.57 at 4 / 8 / 12 sessions, better than TDS at every size.

**Morning**
- I asked if the Mac had anything left; it started extra seeds for the top two models so the Mac table gets error bars too.
- I re-logged in to gcloud from my phone. (d) Conformer: 22.40 / 17.41 / 16.06, best at every size.

**Afternoon**
- GCP 3 seeds done for the Conformer (**12.21 ± 0.16**) and hybrid (13.53 ± 0.31). Every Conformer seed beat every hybrid seed.
- Comparison table and figures made; report skeleton in the NeurIPS template.
- I approved recovering logs from the stopped VMs' disks and more seeds for the augmentation finding (3 seeds each of no-jitter and all-off on GCP, queue 7).
- I asked Claude to draft the introduction and discussion; I gave the front matter details (name, course, professor, solo).

**Evening**
- I asked for the docs to read in my voice and for the budget to say $250 everywhere; done.
- TDS 3 seeds: 19.10 ± 0.42. BiGRU 3 seeds: 14.78 ± 0.47. **Headline table complete.**
- Queue 7 started on a fresh VM. Claude caught it re-running already-finished jobs (the "skip finished runs" check only works on the same disk) and removed them; 4 minutes lost.

---

## Thu Dec 3: final seeds, report finished, cleanup

- Mac hybrid seeds done: Mac 3-seed means hybrid 13.82, Conformer 12.16, matching GCP.
- Queue 7 finished: no jitter **14.43 ± 0.26**, all off **13.46 ± 0.44** (vs all on 12.21). Removing jitter alone hurt more than removing all three augmentations, on every seed and both machines.
- Report finished: results discussion, references checked, figures laid out, built as a 6-page PDF with the official NeurIPS style. One wrong claim caught and fixed (chunked vs full test differ by up to 1.2, not 0.25).
- Final review (110 tests pass) and merge to main. The last VM shut itself off at 09:11.
- I read the report and approved it. I confirmed every comparison used only subject #89335547 (checked in all 83 saved run configs).
- Plans updated with how each one turned out; this daily log written.
- Cloud cleanup: copied every VM disk's logs and trained weights to the Mac (checksums verified), then deleted all 7 VMs and their disks. Nothing is left on GCP. Total cloud spend ~$47 of the $250 ceiling, all from the free-trial credit.
