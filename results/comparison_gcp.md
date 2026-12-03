# Final comparison: GCP (NVIDIA L4), 3 seeds

- **Settings:** 150-epoch final per architecture, seeds 1501 / 1502 / 1503. Each architecture uses the settings it chose in its results file (01–04). Hardware is identical for all runs (g2-standard-8 + L4, `num_workers=8`); VMs differ by zone only.
- **This is the headline table.** [comparison_mac.md](comparison_mac.md) (one seed per architecture, plus extra seeds for the top two) checks that the ranking holds on different hardware.
- **Numbers:** mean ± sample standard deviation over seeds. val/CER is what decisions use; test is reported, never tuned on.
- **Test columns:**
  - *full session* feeds the ~19-min test session in one pass;
  - *chunked* uses overlapping 5 s windows (stride 2 s, each output taken from the window where it is most central).
  - The Conformer can only be tested chunked (attention over 19 min doesn't fit in memory). For the RNN-type models, full and chunked differ by 0.3 on average (mean absolute difference over 9 runs on both machines), at most 1.2 (BiGRU s1503, chunked better), so the chunked column is the fair cross-model comparison.
- **Status (Dec 2, 22:15):** Conformer and hybrid complete. **All four models complete, 3 seeds each** (BiGRU s1503 finished 22:10).

## Summary

| Architecture | Params | Seeds | val/CER | test/CER (full session) | test/CER (chunked) | Train time / seed |
|---|---|---|---|---|---|---|
| TDS (baseline) | 5.29 M | 3 | 19.10 ± 0.42 | 21.43 ± 0.31 | 21.43 ± 0.31 | 1.9 h |
| BiGRU (RNN) | 5.64 M | 3 | 14.78 ± 0.47 | 15.14 ± 0.71 | 14.66 ± 0.66 | 2.0 h |
| CNN + BiGRU hybrid (2× downsample) | 5.10 M | 3 | 13.53 ± 0.31 | 14.65 ± 0.30 | 14.69 ± 0.45 | ~1.9 h |
| **Conv + Conformer** | 5.34 M | 3 | **12.21 ± 0.16** | n/a | **13.90 ± 0.55** | ~1.8 h |

## Per-seed results

| Architecture | Run | Seed | val/CER | test/CER full | test/CER chunked | Best epoch | Commit |
|---|---|---|---|---|---|---|---|
| TDS | `tds/gcp_final_150ep_s1501` (Run GF) | 1501 | 19.36 | 21.22 | 21.22 (`retest/gcp_tds_final_chunked`, Mac CPU, commit 0d849f0) | 129 | see 01_tds.md |
| TDS | `tds/gcp_final_150ep_s1502` | 1502 | 19.32 | 21.29 | 21.29 | 125 | 39221e9 |
| TDS | `tds/gcp_final_150ep_s1503` | 1503 | 18.61 | 21.79 | 21.79 | 128 | 39221e9 |
| BiGRU | `rnn/gcp_gru_final_150ep_s1501` | 1501 | 14.24 | 14.37 | 14.48 | 124 | 39221e9 |
| BiGRU | `rnn/gcp_gru_final_150ep_s1502` | 1502 | 15.11 | 15.76 | 15.39 | 125 | 39221e9 |
| BiGRU | `rnn/gcp_gru_final_150ep_s1503` | 1503 | 14.98 | 15.30 | 14.11 | 139 | 39221e9 |
| Hybrid | `hybrid/gcp_hgru_ds2_final_150ep` (HF-GCP) | 1501 | 13.20 | 14.33 | 14.26 | | a69376e |
| Hybrid | `hybrid/gcp_hgru_ds2_final_150ep_s1502` | 1502 | 13.82 | 14.70 | 14.65 | 129 | 1e11a84 |
| Hybrid | `hybrid/gcp_hgru_ds2_final_150ep_s1503` | 1503 | 13.58 | 14.93 | 15.15 | | 1e11a84 |
| Conformer | `transformer/gcp_conformer_final_150ep` (TF-GCP) | 1501 | 12.07 | n/a | 13.49 | 123 | dec0783 |
| Conformer | `transformer/gcp_conformer_final_150ep_s1502` | 1502 | 12.18 | n/a | 14.52 | 116 | 1e11a84 |
| Conformer | `transformer/gcp_conformer_final_150ep_s1503` | 1503 | 12.38 | n/a | 13.70 | 119 | 1e11a84 |

## Reading so far
- **Conformer vs hybrid:** the mean gap is 1.3 val / 0.8 test (chunked), under the 2-point bar for a single run, but **every Conformer seed beats every hybrid seed on val** (worst Conformer 12.38 < best hybrid 13.20), and the gap is ~5 seed standard deviations. With 3 seeds each that is a consistent, if modest, win for the Conformer.
- Seed spread is small (val std 0.16–0.31), so the 2-point rule used for single-seed tuning decisions was conservative.
- **BiGRU (3 seeds): 14.78 ± 0.47 val.** Much closer to the hybrid (13.53) than to TDS (19.10). Every hybrid seed beats every BiGRU seed on val (worst hybrid 13.82 < best BiGRU 14.24), a 1.25-point mean gap, under the 2-point bar for a single run: the CNN front end gives a consistent but modest gain, like the Conformer over the hybrid.
- **Final ranking (val, every seed consistent):** Conformer 12.21 < hybrid 13.53 < BiGRU 14.78 < TDS 19.10. On chunked test the BiGRU (14.66) and hybrid (14.69) tie; the BiGRU's s1503 chunked test (14.11) is its outlier.
- **TDS seeds agree closely** (val 18.61–19.36, test 21.22–21.79); TDS is ~5.6 val points behind the next-worst model.
- The RNN row on GCP is the BiGRU (it beat the BiLSTM on GCP, G2 16.77 vs G1 19.38); the Mac table's RNN row is the LSTM because the GRU is ~6× slower on MPS (see 02_rnn.md).
