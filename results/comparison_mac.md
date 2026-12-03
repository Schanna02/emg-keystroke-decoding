# Final comparison: Mac (M4 Pro, MPS)

- **Settings:** 150-epoch final run per architecture, seed 1501, chosen settings from each architecture's results file.
- **Use:** compare against [comparison_gcp.md](comparison_gcp.md) to check that the ranking holds on different hardware.
- **Train time:** comparable only within this table.

| Architecture | Params | Final run | val/CER | test/CER (full session) | test/CER (chunked) | Train time |
|---|---|---|---|---|---|---|
| TDS (baseline) | 5.29 M | tds/final_150ep_bnfix (F2) | 18.54 | 21.44 | 21.44 | 2.0 h |
| LSTM (Mac; GRU too slow on MPS) | 5.71 M | rnn/mac_lstm_dropfix_final_150ep (F1) | 14.33 | 15.24 | 15.19 | 2.0 h |
| CNN + RNN hybrid (GRU, 2× downsample) | 5.10 M | hybrid/mac_hgru_ds2_final_150ep (HF-Mac) | 14.13 | 15.11 | 15.02 | 8.8 h (GPU shared) |
| Transformer (conv + Conformer) | 5.34 M | transformer/mac_conformer_final_150ep (TF-Mac) | **12.78** | n/a (too long) | **13.14** | 3.5 h (GPU shared) |

- **Test columns:** "full session" feeds the ~19-min test session in one pass (the original setup); "chunked" uses overlapping 5 s windows (stride 2 s, keeping the middle 2.5 s), the only option for the Transformer. Chunked = full for TDS exactly; for the LSTM they differ by 0.05, for the hybrid by 0.09.

## Extra Mac seeds (top two models)

Added Dec 2 so the Mac table also has seed error bars for the two closest models. Same configs as the finals above, seeds 1502 / 1503.

| Model | Seed | val/CER | test/CER (chunked) | Train time |
|---|---|---|---|---|
| Conv + Conformer | 1501 (TF-Mac, above) | 12.78 | 13.14 | 3.5 h (GPU shared) |
| Conv + Conformer | 1502 (`transformer/mac_conformer_final_150ep_s1502`) | 12.21 | 13.75 | 1.8 h |
| Conv + Conformer | 1503 (`transformer/mac_conformer_final_150ep_s1503`) | 11.48 | 13.81 | 1.8 h |
| **Conformer mean ± std** | | **12.16 ± 0.65** | **13.57 ± 0.37** | |
| Hybrid (GRU, d=2) | 1501 (HF-Mac, above) | 14.13 | 15.02 | 8.8 h |
| Hybrid (GRU, d=2) | 1502 (`hybrid/mac_hgru_ds2_final_150ep_s1502`, commit a012fa1, best epoch 124) | 13.54 | 15.09 (full session 14.72) | 6.2 h |
| Hybrid (GRU, d=2) | 1503 (`hybrid/mac_hgru_ds2_final_150ep_s1503`, commit 3de4bd9, best epoch 142) | 13.80 | 14.52 (full session 14.46) | 6.3 h |
| **Hybrid mean ± std** | | **13.82 ± 0.30** | **14.88 ± 0.31** (full 14.76 ± 0.33) | |

The Mac means match the GCP means for both models: Conformer 12.16 vs 12.21 val, hybrid 13.82 vs 13.53 val. So the hardware replication holds across seeds, not just for seed 1501, and the Conformer beats the hybrid on every Mac seed too (worst Conformer 12.78 < best hybrid 13.54).

