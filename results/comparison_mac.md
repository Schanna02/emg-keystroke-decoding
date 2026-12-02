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
