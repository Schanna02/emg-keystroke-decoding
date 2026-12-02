# Concepts used in this project

Plain-language explanations of every technique in the code, so each can be explained if asked. Each entry covers **what** it is, **why** it helps here, and **where** it lives in the code. New entries are added whenever a technique enters the code.

---

## The task and how it's measured

### CER (character error rate), and how it differs from accuracy
- **What:** the minimum number of single-character edits (substitutions **S**, deletions **D**, insertions **I**) needed to turn the predicted text into the true text, divided by the number of true characters **N**:

  CER = (S + D + I) / N

  **Lower is better.** It can exceed 100% because a model can insert more junk than there are true characters, which is common early in training.
- **Not 100 − accuracy:** accuracy (homework) counts how often a fixed-length prediction is right. Here the predicted and true sequences can have different lengths, so we count edits instead. 30% CER means roughly 70% of characters are right.
- **Why here:** it's the metric the course grades on and the one used in the emg2qwerty paper.
- **Where:** `emg2qwerty/metrics.py` (`CharacterErrorRates`, using `Levenshtein.editops`). Logged as `val/CER` and `test/CER`.

### Validation vs test selection
- **What:**
  - **Validation (1 session, 14 min):** used for every decision (learning rate, model size, which architecture).
  - **Test (1 different session, 19 min):** looked at only to report the final models.
- **Why:** if you keep tweaking until the test score looks good, you've tuned to the test set and its score no longer measures how well the model generalizes. The PDF requires this split.
- **Where:** splits in `config/user/single_user.yaml`. Every run records both numbers, but entries mark test as "not used for decisions".
- **Detail:**
  - validation is scored on 4-second windows, the same as training;
  - **test feeds the whole 19-minute session in one pass** (`emg2qwerty/lightning.py`, `test_dataloader`).

  Models that only look at local context (TDS) don't care about this; models that carry long-range state (RNNs) might.

### Seeds and run-to-run noise
- **What:** a seed fixes the random choices: initial weights, data shuffling, augmentation. Two runs that differ only in seed still give different CERs.
- **Why it matters:** a 1-point CER difference between two settings may be just noise. Our rule: **≥ 2.0 points** counts as a real difference; anything smaller is a tie or gets rerun with another seed. The final comparison uses 3 seeds and reports mean ± std.
- **Where:** `seed: 1501` in `config/base.yaml`; `pl.seed_everything` in `emg2qwerty/train.py`.

---

## Input processing

### Log spectrogram
- **What:** the raw signal (2000 samples/s per electrode) is cut into short overlapping slices. For each slice, a Fourier transform measures how much energy there is at each frequency, and the result is put on a log scale.
- **Settings here:** `n_fft=64` gives 33 frequency bins; `hop_length=16` gives one slice every 8 ms, which reduces 2000 samples/s to 125 time steps/s.
- **Why:** muscle activity shows up as bursts of energy in particular frequency bands. A spectrogram exposes that directly, and the 16× reduction in time steps makes training much cheaper. The log scale tames the huge range of signal strengths.
- **Where:** `emg2qwerty/transforms.py` (`LogSpectrogram`), configured in `config/transforms/log_spectrogram.yaml`.

### SpectrogramNorm
- **What:** batch normalization applied separately to each of the 32 electrode channels (2 bands × 16). It rescales each channel's values to a standard range using statistics learned during training.
- **Why:** electrodes differ in contact quality and signal strength. Normalizing per channel stops a few loud electrodes from dominating.
- **Where:** `emg2qwerty/modules.py` (`SpectrogramNorm`), the first layer of the model.

### Rotation-invariant MLP
- **What:** a small fully-connected network applied to each wristband's 16 channels. It's applied to several rotated versions of the band (channels shifted by −1, 0, +1 positions), and the results are pooled.
- **Why:** each time the band is put on, it sits slightly rotated around the wrist, so "electrode 3" lands on a slightly different muscle. Pooling over shifted versions makes the features less sensitive to that.
- **Where:** `emg2qwerty/modules.py` (`RotationInvariantMLP`, `MultiBandRotationInvariantMLP`).

---

## The TDS model

### TDS convolution and receptive field
- **What:** TDS (time-depth separable) blocks split the work of a convolution in two:
  1. a convolution **across time only** (kernel width 32 steps);
  2. a fully-connected layer **across features only**.

  This uses far fewer parameters than a full 2-D convolution. Each block also has a residual (skip) connection and layer normalization.
- **Receptive field:** how much input time one output step can "see". Each block adds kernel_width − 1 = 31 steps, so 4 blocks see 4 × 31 + 1 = **125 steps ≈ 1 second** of signal.
- **Why:** a keystroke's muscle activity lasts well under a second, so about 1 s of context is enough to recognize one key, and convolutions are fast and stable to train. The limit is that the model can't use context from earlier or later keys beyond that 1 s window. That's what the RNN and Transformer (H1, H3) test.
- **Where:** `emg2qwerty/modules.py` (`TDSConv2dBlock`, `TDSFullyConnectedBlock`, `TDSConvEncoder`). Source: Hannun et al. 2019, https://arxiv.org/abs/1904.02619.

### Shared front end, swappable encoder, CTC head
- **What:** every model in this project has three parts:
  1. **Front end:** spectrogram normalization, then the rotation-invariant MLP. It turns each time step into a 768-number feature vector (2 bands × 384).
  2. **Encoder:** the part that models patterns over time. TDS, LSTM/GRU, hybrid or Transformer.
  3. **Head:** a linear layer giving a score for each of the 99 classes (98 characters + blank), followed by log-softmax for CTC.

  Only part 2 changes between architectures.
- **Why:** if each architecture also had its own front end or head, a difference in CER could come from those instead of the encoder. Holding everything else fixed makes "architecture X beats Y" a fair claim. It also makes the Methods section simple: one diagram, with the encoder box swapped.
- **Check that it's identical:** tests load Meta's pretrained TDS weights into the new shared module, and confirm it produces exactly the same outputs as the original code on a fixed input (`emg2qwerty/tests/lightning_test.py`).
- **Where:** `CTCModule` in `emg2qwerty/lightning.py`; encoder configs in `config/model/` (e.g. `tds.yaml`, selected with `model=tds`).

### CTC loss (Connectionist Temporal Classification)
- **What:** the model outputs, for every time step, a probability for each character **plus a special "blank"** meaning "nothing typed here". CTC sums the probability of **every possible alignment** that collapses to the true text. Collapsing means merging repeats, then removing blanks, so `h h _ e _ l _ l o` → "hello".
- **Why:** we know *what* was typed but not exactly which of the ~500 time steps in a 4 s window each key belongs to. CTC trains the model without needing that alignment.
- **Where:** `nn.CTCLoss` in `emg2qwerty/lightning.py`. Background: https://distill.pub/2017/ctc/.

### The CTC "blank plateau"
- **What:** early in training, a CTC model learns that predicting "blank" at every time step is a cheap way to lower the loss, because most time steps really are blank. The loss sits flat (≈ 3.2 here) and CER is about 100% because it outputs almost nothing. Later the model suddenly starts placing characters, and loss and CER drop quickly.
- **Why it matters here:**
  - **Short runs mislead.** Our 15-epoch learning-rate sweep (`01_tds.md`, Runs 3–5) mostly measured how fast each setting escapes the plateau, not how good it ends up. So tuning runs are now 40 epochs.
  - **It's normal, not a bug.** It's a common thing to point out when explaining a CTC training curve.
- **Where:** visible in the training loss curves (TensorBoard, `logs/<run>/lightning_logs`).

### Greedy CTC decoding
- **What:** to turn outputs into text, pick the most likely symbol at each time step, then merge repeats and drop blanks.
- **Alternative we don't use:** a beam search with a language model keeps several candidate texts and prefers likely English words, which usually lowers CER. It needs `kenlm`, which can't currently be built on this Mac (plan compromise C8). Greedy decoding is used for every model, so the comparison stays fair.
- **Where:** `emg2qwerty/decoder.py` (`CTCGreedyDecoder`), selected in `config/decoder/ctc_greedy.yaml`.

---

## Training

### Adam optimizer
- **What:** gradient descent where each parameter gets its own step size, adapted from running averages of its recent gradients (momentum plus a per-parameter scale).
- **Why:** robust default for deep networks; needs little tuning beyond the learning rate.
- **Where:** `config/optimizer/adam.yaml` (`lr: 1e-3`).

### Learning rate schedule: linear warmup + cosine annealing
- **What:**
  1. For the first 10 epochs, the learning rate climbs linearly from almost 0 up to the target (1e-3).
  2. Then it decays along half a cosine curve down to 1e-6 at the final epoch.
- **Why:**
  - **Warmup:** early on, the weights are random and gradients are large and erratic, so starting with small steps avoids blowing up.
  - **Cosine decay:** big steps mid-training explore; small steps at the end settle into a good minimum.
- **Watch out:** the schedule stretches to the run's length, so a 150-epoch run decays much more slowly than a 40-epoch one. Settings tuned on short runs are a starting point for long ones, not a guarantee.
- **Where:** `config/lr_scheduler/linear_warmup_cosine_annealing.yaml`.

### Checkpoint selection (best validation epoch)
- **What:** after each epoch, the model is saved if its `val/CER` is the best so far. After training, the **best** checkpoint (not the last one) is the one evaluated.
- **Why:** if the model starts overfitting late in a long run, later epochs can't make the reported result worse.
- **Where:** the `ModelCheckpoint` callback in `config/base.yaml`; loaded in `emg2qwerty/train.py`.

---

## Infrastructure

### Apple GPU (MPS) and the CPU fallback
- **What:** PyTorch runs on the Mac's GPU through MPS (Metal Performance Shaders). CTC loss has no MPS version yet, so `PYTORCH_ENABLE_MPS_FALLBACK=1` lets that one operation run on the CPU while everything else stays on the GPU.
- **Cost:** some speed, about 1.5 min per epoch for TDS.
- **Where:** set automatically by `scripts/run_experiment.sh`.

### Apple GPU (MPS) correctness bugs we found, and how
PyTorch's MPS backend (version 2.3) silently computed wrong results in three places. None raised an error; each showed up only as a worse CER than the same run on GCP's NVIDIA GPU.
1. **Long test input:** the test pass feeds a whole ~19-minute session at once; on MPS it gave 457% CER vs 28% on CPU. Fix: the test pass runs on the CPU (`utils.trainer_for_test`).
2. **BatchNorm gradients:** the weight/bias gradients of `BatchNorm2d` (the first layer of every model) were off by more than 100%. Found because GCP TDS got 21.95 vs Mac 27.94 for the same run. Fix: `MpsSafeBatchNorm2d` computes batch norm from basic operations whose gradients are correct.
3. **LSTM with dropout computed wrong on MPS (corrected Dec 2):** in PyTorch 2.3, the Apple-GPU LSTM with inter-layer dropout > 0 computes a *wrong* output whenever gradients are being tracked (i.e., in every training step): about 4× too large and 390% off the correct no-dropout output, and the same every call (no randomness). With gradients off it just skips dropout, which is what our first check measured, so we first thought the bug was "dropout ignored". The GCP no-dropout control (20.65 vs 19.38 with dropout) shows missing dropout costs only ~1 point, so the Mac's 59.9 came from training on corrupted activations. Fix (unchanged, verified again): `RecurrentEncoder.layerwise_forward` runs one layer at a time and applies dropout itself; on MPS it now matches CPU's behavior (output 19.6% off the no-dropout output vs 19.7% on CPU; norm ratio 1.02).
- **How they were found (the method):** run the identical config on both machines; when the results differ by more than the run-to-run noise (~0.5 points), compare the pieces one at a time on CPU vs MPS (forward output, gradients, a full training step from identical weights, train-vs-eval output) until one disagrees.
- **Lesson for the report:** cross-hardware checks aren't just about speed; they caught real bugs that would have biased the architecture comparison against the recurrent models.

### Reproducible runs
- **What:** `scripts/run_experiment.sh` runs training from a separate copy of the code pinned to the current commit. `results.json` records the commit, hardware, settings and results.
- **Why:** every number in the report can be traced back to the exact code that produced it, and editing code while a run trains can't change that run.

---

## Recurrent models (day 2)

### RNN, LSTM and GRU
- **What:** a recurrent neural network (RNN) reads a sequence one time step at a time and keeps a **hidden state**, a running summary of what it has seen so far. Each step combines the new input with that state.
  - **LSTM** (Long Short-Term Memory) adds a separate memory cell and three **gates** (input, forget, output). They are small learned switches deciding what to write, keep and read, which lets information survive over hundreds of steps.
  - **GRU** (Gated Recurrent Unit) is a lighter version with two gates and no separate cell. It has fewer parameters per unit and often works about as well.
- **Why here:** TDS sees about 1 s of signal at a time. An RNN's state can carry context across the whole 4-second window (500 steps at 125 Hz), for example how the previous key was pressed. That's hypothesis H1.
- **Where:** `RecurrentEncoder` in `emg2qwerty/modules.py` (wraps `nn.LSTM` / `nn.GRU`); configs `config/model/lstm.yaml` and `gru.yaml`.

### Bidirectional
- **What:** run one RNN forward in time and a second one backward, then concatenate their outputs at each step. Every output then sees both past and future context.
- **Why here:** we decode offline (whole recordings), so future context is allowed, and it helps because a key's muscle activity overlaps the next key's. A real-time keyboard would need a forward-only model.
- **Where:** `bidirectional: true` in the configs. The output size doubles (2 × 256 = 512 for the LSTM).

### Size matching
- **What:** the LSTM (3 layers × 256 per direction, 5.26M parameters) and GRU (3 × 300, 5.17M) encoders are sized within 10% of the TDS encoder (4.81M).
- **Why:** if the new model were simply bigger, a better CER could come from size, not architecture. A test enforces the match (`emg2qwerty/tests/modules_test.py`).

### Gradient clipping
- **What:** if the gradient's overall size (norm) exceeds a threshold (1.0), it's scaled down to that threshold before the update.
- **Why here:** RNNs multiply through many time steps, so gradients can occasionally "explode" to huge values and wreck the weights in one step. Clipping is the standard safeguard.
- **Where:** `trainer.gradient_clip_val: 1.0` in the LSTM/GRU configs.

### Dropout
- **What:** during training, randomly zero a fraction (20%) of the values passed between stacked layers. At test time nothing is dropped.
- **Why here:** with about 4 hours of data from one person, a 5M-parameter model can memorize the training sessions. Dropout forces it not to rely on any single unit, which reduces overfitting.
- **Where:** `dropout: 0.2` in the configs (applied between the 3 recurrent layers).
- **How much it matters here (measured):** on GCP, the 40-epoch BiLSTM gets 19.38 val CER with dropout 0.2 and **20.65 without** (`rnn/gcp_lstm_nodropout_40ep`): a small help (1.3 points, a tie by our 2-point rule).
- **Correction (Dec 2):** we first used the Mac's broken LSTM (59.9) as evidence that dropout matters a lot, and that its noise helps escape the blank plateau. The control disproves that: the Mac runs failed because of corrupted training computations (MPS bug 3 above), not because dropout was missing.

---

## Hybrid model (day 3)

### CNN + RNN hybrid
- **What:** two TDS convolution blocks first, then a 2-layer bidirectional RNN.
  - **Conv blocks:** each output step sees 2 × 31 + 1 = 63 input steps (about 0.5 s). They turn raw spectrogram frames into "what local muscle pattern is happening now" features.
  - **RNN:** reads those features across the whole 4-second window, in both directions, to model how keystrokes follow each other.
- **Why here:** it splits the work so each part does what it's good at. Convolutions are fast, stable and good at fixed-size local patterns; RNNs are good at longer-range order but must learn local patterns from scratch when used alone. Hybrids like this are common in speech recognition (e.g., CNN front ends for LSTM acoustic models). Hypothesis H2 predicts it does best overall.
- **Size:** 2 TDS blocks (2.41M) + BiLSTM 2 × 192 (2.37M) = 4.77M encoder parameters, −1% vs TDS. With a GRU, hidden size is 224 (4.65M, −3%).
- **Where:** `HybridEncoder` in `emg2qwerty/modules.py`, config `config/model/hybrid.yaml`. The RNN cell follows the day 2 winner.

### Time downsampling (pooling before the RNN)
- **What:** after the conv blocks, average every d consecutive time steps into one (d = 2 halves the sequence the RNN reads: 125 → 62.5 steps per second).
- **Why:** an RNN processes steps one after another, so its cost grows with sequence length; halving it roughly halves the RNN time. Speech models do the same (e.g. the pyramidal encoder in "Listen, Attend and Spell"). Keystrokes are slow compared to 62.5 Hz, so little information should be lost.
- **The CTC catch:** CTC needs at least as many output steps as characters (plus one extra between repeated characters). We checked every training/validation window: even at d = 3 there are at least 149 spare steps.
- **Code detail that matters:** the loss needs each sequence's valid output length. Without downsampling it's "input length minus a fixed trim"; with it, the encoder reports `output_lengths()` (otherwise the loss would silently use wrong lengths).
- **Where:** `HybridEncoder(downsample=d)` in `emg2qwerty/modules.py`, `CTCModule.emission_lengths` in `emg2qwerty/lightning.py`; config `config/model/hybrid_gru.yaml` (the GRU version, day 2 winner).


---

## Transformer models (day 4)

### Self-attention
- **What:** every time step looks at every other time step in the window and takes a weighted average of them, where the weights ("attention") are learned from how relevant each step is. Several "heads" do this in parallel, each free to focus on a different kind of relationship.
- **Contrast with the others:** a convolution only sees a fixed neighbourhood; an RNN passes information step by step. Attention connects any two steps directly, in one layer.
- **Cost:** compares every pair of steps, so cost grows with the square of the length. A 5 s window (625 steps) is cheap; the 19-min test session (141k steps) is impossible in one pass, hence chunked testing.
- **Why it may struggle here (H3):** it has no built-in idea that nearby moments are related, so it has to learn that from data, and one person's ~4 hours is little data for that.

### Positional encoding
- **What:** attention by itself treats the window as an unordered set of frames. Adding a fixed pattern of sines and cosines of different frequencies to each step tells the model where each step is, and how far apart two steps are.
- **Where:** `SinusoidalPositionalEncoding` in `emg2qwerty/modules.py` (as in "Attention Is All You Need", 2017).
- **Why chunk length matters:** the model learned positions on 5 s windows, so it's tested on 5 s windows too (longer ones would show it positions it never saw).

### Pre-LayerNorm (pre-LN) Transformer
- **What:** normalize each layer's input before attention / the feed-forward part, rather than after. Gradients flow more evenly, so it trains stably without a long warmup or a carefully tuned learning rate.
- **Why here:** all models share one optimizer and schedule (lr 1e-3, 10-epoch warmup); pre-LN is the variant most likely to work with that unchanged.

### Conformer
- **What:** a Transformer block with a convolution module added inside (Gulati et al., 2020, Google speech recognition). Attention captures long-range relationships, the convolution captures local patterns, in every layer.
- **Our ladder:** A plain Transformer → B adds a conv front end → C uses Conformer blocks too. Each step adds one kind of convolution, so the report can say what each one is worth.
- **Where:** `torchaudio.models.Conformer`, configured by `config/model/conformer.yaml`.

### Chunked inference (testing on overlapping windows)
- **What:** split the long test session into overlapping 5 s windows (one every 2 s), run the model on each, keep only each window's middle 2.5 s, and stitch those together before decoding.
- **Why the middle only:** near a window's edge, the model has seen almost no context on that side, so its outputs are unreliable. We measured it: keeping outputs 0.5 s from the edge made the LSTM's test CER jump from 15.2 to 23.0 (mostly extra inserted characters); 1.5 s margins brought it back to 15.2.
- **Fairness:** every model is tested both ways (whole session and chunked), so the Transformer's numbers are comparable. For TDS the two are identical by construction (each output only depends on a fixed window of inputs).
- **Where:** `CTCModule.chunked_emissions` in `emg2qwerty/lightning.py`; settings `test_chunking` in `config/base.yaml`.
