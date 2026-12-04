# Commit ID map (Dec 3, 2026)

On Dec 3 I replaced my personal email with my GitHub no-reply address in this repo's history, which gave each of my commits a new ID. The files are byte-for-byte unchanged, and the 16 original commits by Meta and the course staff were not touched. The results files cite the **old** IDs (each run records the commit it ran from); this table maps them to the new ones.

| Old ID (cited in results/) | New ID | Commit |
|---|---|---|
| `b7dc6a7` | `99ccfbf` | Add final project plan |
| `e712bde` | `e851d02` | Plan: decide code structure, keep (b), move parallel runs to GCP |
| `2fb53a6` | `c854cb1` | Plan: final runs at 150 epochs overnight; tuning, (b) and (d) at 40 |
| `b57c8da` | `b9feb3d` | Make kenlm import optional in decoder |
| `a4fa428` | `de3c5f4` | Plan: record resolved decisions and day 1 order |
| `4770152` | `b0847a0` | Plan: GCP budget of $50 with $45 ceiling and guardrails |
| `d68e04c` | `8d5e1d9` | Add Day 1 implementation plan (TDS baseline, run recording, GCP setup) |
| `d4456cd` | `9771d51` | Add run launcher and results.json recording |
| `17b4d69` | `e3b97e5` | Write results.json and resume checkpoints in Hydra's output dir |
| `8683ab5` | `6244a64` | Add results files and concepts; omit launcher-added dataset.root from entries |
| `9dd4fd3` | `a363575` | Add CTCModule with swappable encoders; TDS as first encoder |
| `40ff432` | `a929476` | Add dataset download and GCP VM scripts with run-time limits |
| `34c1512` | `da622fa` | Run the full-session test pass on CPU when training on MPS |
| `44275de` | `a21cbdb` | Record TDS run 1: baseline reproduction and MPS test bug |
| `44991a6` | `033bad7` | Record GCP setup state and MPS test finding |
| `fb106c3` | `7107b47` | GCP: $250 cap on $300 trial, bundle-based VM setup, ledger estimate for benchmark |
| `f56a210` | `27ed7c7` | Fix empty-array expansion for bash 3.2 in create_vm.sh |
| `a102161` | `5358544` | Record GCP benchmark: L4 is CPU-bound on g2-standard-4; cap raised to $250 |
| `523fc58` | `818cf0e` | Record TDS run 2: CTCModule parity passes (27.94 vs 27.38) |
| `60b9f66` | `4437877` | Ledger: estimate for CPU-count speed test; 2-GPU request denied |
| `cfa325a` | `4caf06e` | GCP worker scripts: queue runner that powers off, starter, results fetcher |
| `adf87cb` | `13d3b0e` | Document GCP CPU-count test and GPU stockouts; Mac stays primary |
| `94da295` | `5597a16` | Record TDS runs 3-5: 15-epoch lr sweep inconclusive (CTC blank plateau); keep lr 1e-3 |
| `d0e0600` | `51cf990` | Add (d) session subsets, GCP retry loop, and bonus queue 1 (TDS lr + (d)) |
| `4cf9cf2` | `ba666c9` | Plan: GCP bonus worker with retry loop; day 2 LSTM design decided |
| `611164f` | `f2c4ccf` | Move TDS lr 2e-3/5e-4 checks from GCP queue to Mac (after the final) |
| `81ca52f` | `9b1e62c` | TDS ideas: schedule lr 2e-3/5e-4 at 40 ep on Mac; drop shorter-warmup idea |
| `08fd12d` | `2ad0cc1` | Add RecurrentEncoder (bidirectional LSTM/GRU) with size-matched configs |
| `f743930` | `f08c6f5` | Day 2: concepts for LSTM/GRU, bidirectional, clipping, dropout; results file |
| `b3c20d4` | `8e81f4c` | Add HybridEncoder (2 TDS blocks -> 2-layer BiRNN), size-matched config |
| `20a7998` | `25127c3` | Hybrid: concepts entry and results/03_hybrid.md |
| `60a41f1` | `dfeccc7` | Record GCP queue 1: 6-point Mac vs GCP gap; (d) attempt 1 confounded by fixed epochs |
| `282c5d4` | `6d55931` | Work around wrong MPS BatchNorm2d gradients in SpectrogramNorm |
| `bf506c3` | `b55fa7c` | GCP queue 2: LSTM/GRU, TDS lr checks, (d) attempt 2 with equal steps |
| `a630b68` | `ccd7790` | GCP: live queue (re-read each run, 15-min grace), add_to_queue.sh, extend queue 2 |
| `2b0e1e8` | `cd2dce4` | Record TDS run F1: 150-epoch Mac final (pre-BN-fix) val 19.76 |
| `6f63a03` | `d5727e1` | run_queue: create logs/ on fresh VMs; record the run's real exit status |
| `5533e48` | `fdfef96` | Ledger: emg-worker failed start (fixed), retry loop restarted on emg-worker |
| `401f541` | `4a0d397` | retry_queue: fresh VM in another zone gets its own name (emg-alt) |
| `34ac850` | `bbbda02` | start_queue: fully detach the queue (setsid) and confirm it is running |
| `fbf0298` | `f5dd661` | Record TDS run F2: 150-epoch Mac final with BN fix, val 18.54 / test 21.44 |
| `a8263df` | `973e3c9` | Ledger: queue 2 running on emg-alt (us-central1-a) |
| `3c08a5a` | `8c2cb12` | Record LSTM runs 1-3 (40 ep, lr 1e-3/5e-4/2e-3); keep lr 1e-3 |
| `812dd0c` | `5eb2735` | Apply LSTM inter-layer dropout on MPS (PyTorch 2.3 MPS LSTM ignores it) |
| `5d38137` | `dd1d0c9` | Record GCP LSTM/GRU/hybrid/TDS-lr runs, MPS LSTM dropout bug, fixed Mac LSTM run |
| `fcf6900` | `96e8f28` | concepts: MPS correctness bugs and how they were found; dropout evidence |
| `afa2d81` | `66846ae` | Day 3: hybrid time downsampling, encoder-reported CTC emission lengths, hybrid_gru config |
| `396a72e` | `ea57629` | Document Dec 1: overnight events, MPS dropout investigation, decisions, Day 3 code and plan |
| `6b1b547` | `df289c2` | concepts: time downsampling before the RNN |
| `1da19d6` | `e08d8c5` | Record LSTM run F1: 150-epoch Mac final with dropout fix, val 14.33 / test 15.24 |
| `cb10fef` | `3fda08c` | hybrid.yaml: expose downsample (default 1) so it can be overridden like hybrid_gru |
| `95a110e` | `70f1423` | Record (d) attempt 2, TDS F3/GF, hybrid GRU lr check, MPS hybrid speed; change log |
| `e6e69de` | `cb15c9b` | Record hybrid H3 (downsample 2, val 15.11); ruling: d=2 for hybrid finals |
| `4db1df4` | `18b6b82` | Day 4 design (agreed with Samir) and implementation plan: Transformer ladder + chunked testing |
| `368a590` | `af6d1a4` | Chunked test pass for every model (day 4 Task 1) |
| `40a25a6` | `4b4223f` | Transformer family: plain, conv+Transformer, conv+Conformer (day 4 Task 2) |
| `a609239` | `1bd7cb8` | MPS checks for the Transformer family (day 4 Task 3) |
| `96ada20` | `53f81bb` | run_experiment: one worktree per commit, so concurrent runs can't switch each other's code |
| `c2378c4` | `f581a26` | Chunked test: stride 250 (1.5 s margins); stride 500 inflated LSTM test CER 15.2 -> 23.0 |
| `d2dc7cb` | `cf90a93` | GCP queue 3: hybrid GCP final (resume), TDS chunked re-test, GRU lr checks, dropout control |
| `a717a1c` | `c75b293` | Document Day 4: Transformer design, chunked-test findings and settings, re-tests, GCP login, Mac screens |
| `fb811d6` | `df001e6` | Ledger: queue 3 estimate (auto-restart of emg-alt after its 10 h stop) |
| `a69376e` | `4bfccbd` | concepts: self-attention, positional encoding, pre-LN, Conformer, chunked inference |
| `1dbe782` | `6476510` | Ledger: queue 3 running on fresh emg-alt2 (us-central1-c) |
| `9b96e48` | `66bb05d` | Record Transformer screens B and C, hybrid d=3, plain Transformer status |
| `0b6ab67` | `b3ad96c` | Record GCP queue 3: hybrid GCP final 13.20, GRU lr checks |
| `3af0aeb` | `06d4b53` | GCP queue 4: Conformer lr check + 150-ep GCP final; ledger estimate |
| `77376b9` | `12ebe78` | Day 3 done: Mac hybrid GRU final 14.13 / 15.11 (chunked 15.02) |
| `12f6dbf` | `249920e` | Day 4: Conformer wins the screens; Mac 150-ep final started (lr check on GCP) |
| `dec0783` | `8f282b3` | Ledger: queue 4 on fresh emg-alt3 (us-central1-b) |
| `07bb3d3` | `b80e053` | Conformer lr check: 1e-3 stays (5e-4 14.11, 2e-3 14.33) |
| `67bab95` | `8f35395` | GCP queue 4 additions: (b) augmentation ablation + (d) Conformer |
| `fc60915` | `d275d34` | Plan log: Mac overnight (d) hybrid runs |
| `c016f5b` | `11ea069` | Mac Conformer final: val 12.78, chunked test 13.14; Mac table complete |
| `cad4117` | `8f5514d` | Plain Transformer screen: val 24.04; ladder A 24.04 / B 15.95 / C 13.07 |
| `ff4d3fd` | `1762d77` | GCP Conformer final 12.07 / 13.49; (b) augmentation ablation results |
| `1e11a84` | `279f504` | GCP queue 5: (d) Conformer + seeds 1502/1503 for Conformer and hybrid; ledger estimate |
| `f61295c` | `2a97cdf` | (d) hybrid GRU curve (Mac): 24.30 / 19.05 / 16.57; queue 5 on emg-alt4 |
| `9deec25` | `ebda8d0` | Plan log: Mac 150-ep all-augmentation-off Conformer |
| `961507e` | `4542008` | (b) follow-up: 150-ep Conformer all-off 13.85 / 15.67 vs all-on 12.78 / 13.14 |
| `ec676fd` | `611ebc6` | Plan log: Mac 150-ep no-jitter Conformer |
| `df83521` | `c815ddf` | (b) follow-up: 150-ep no-jitter Conformer 14.98 / 15.97; jitter matters most |
| `c56c84a` | `ec8583b` | Plan log: Mac seeds for Conformer and hybrid |
| `930c9ee` | `42b5c7a` | (d) Conformer curve 22.40/17.41/16.06; all three (d) curves; GCP seeds so far |
| `39221e9` | `4f3296e` | GCP queue 6: GRU seeds 1501-1503, TDS seeds 1502-1503; ledger estimate |
| `a4228e8` | `37c927d` | GCP hybrid seed 1503; seed means so far |
| `604b141` | `84938fa` | comparison_gcp.md: 3-seed table (Conformer, hybrid complete; TDS, GRU pending) |
| `18d7b9c` | `09f8f5a` | Report figures: architectures, training curves, data efficiency, augmentation |
| `a012fa1` | `e218db4` | Report skeleton (NeurIPS format) drafted from results/ |
| `0d849f0` | `4cd42ce` | GCP queue 7: (b) seeds (Conformer no-jitter / all-off, 150 ep x 3 seeds); ledger |
| `f79d869` | `29fe282` | Correct the MPS LSTM bug diagnosis (corrupted forward, not skipped dropout); LSTM no-dropout control 20.65 |
| `9b45a63` | `5730762` | Report: corrected MPS LSTM bug description |
| `4e684f1` | `750d1bc` | GCP TDS final chunked re-test: 21.22 (= full) |
| `accf01f` | `57f09d9` | Report: draft introduction, discussion and references |
| `907a980` | `ad40f72` | Report: draft conclusion |
| `131d7e6` | `b36dd65` | Report: author, course, acknowledgments, contribution and AI usage statements; final option |
| `f2c8892` | `e499cde` | Plan log: queue 6 partial results; Mac hybrid s1503 queued |
| `ac27910` | `16828c3` | Docs in my voice; budget constraint updated to $250; fuller AI usage statement |
| `03f693f` | `8ac949c` | q7 queue comment in my voice |
| `3de4bd9` | `3ab7196` | Record queue 6 results so far (BiGRU s1501-1502, TDS s1502) and Mac Conformer seeds |
| `2d15ddd` | `a6891c6` | Mac hybrid seed 1502: val 13.54, test 14.72 / 15.09 chunked |
| `5251f68` | `f2d34cf` | TDS 3-seed GCP result (19.10 ± 0.42 / 21.43 ± 0.31) in tables, report and fig 1 |
| `d031813` | `ea30d8e` | BiGRU 3 seeds (14.78 ± 0.47 val): GCP table complete; report Table 1, chunking claim corrected; fig 1 |
| `094766d` | `b6903c3` | Ledger: queue 6 actual (~$9.50); queue 7 waiting for an L4 |
| `460764a` | `830f16e` | Queue 7 on emg-alt5: dropped duplicate queue 6 runs; ledger |
| `02cacf7` | `ab6fa3e` | (b) GCP no-jitter seed 1501: val 14.69, test 16.21 |
| `e14de17` | `3d0a676` | Mac hybrid seed 1503 (13.80): Mac 3-seed means match GCP; report caption/methods |
| `6323a37` | `1f01f92` | (b) GCP all-off seed 1501: val 13.45, test 15.69 |
| `9a273f2` | `a19a7c6` | (b) GCP no-jitter seed 1502: val 14.42, test 15.73 |
| `d0a1f19` | `79c3ffc` | (b) GCP all-off seed 1502: val 13.03, test 15.65 |
| `12efc2a` | `8ac218d` | (b) GCP no-jitter seed 1503: val 14.18, test 16.79 |
| `5bcd890` | `bb1dcde` | (b) 3 seeds complete: no jitter 14.43/16.24, all off 13.46/15.86; report and fig 4 updated |
| `cf4d9cb` | `5b55bcb` | Report complete: prose for results discussion, refs checked, figure layout, NeurIPS style, built PDF and Overleaf zip |
| `dafea7f` | `49341fc` | Final review notes; q7 fresh-VM caveat |
| `cb81848` | `a26e3a1` | Plans: outcome sections, ticked tasks, planning README |
| `5481d4d` | `7e466d0` | Daily log; emg-alt4 logs recovered and checked |
| `d092299` | `0b23c56` | GCP cleaned up: all disks copied and verified, VMs and disks deleted |
| `f38f015` | `e62f2fe` | Repo renamed to emg-keystroke-decoding |
| `8196a51` | `721f427` | Project README for the public repo |
| `1b2f6bf` | `c3c6133` | README: credits for Meta's emg2qwerty and the course starter; license |
