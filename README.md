# Decoding keystrokes from forearm muscle signals (sEMG)

**Samir Hanna, UCLA ECE C247A final project (Fall 2026).** Report: [report/main.pdf](report/main.pdf)

Given surface electromyography (sEMG) recorded from both wrists while a person types, predict the typed text. I compared four neural network architectures on one subject of Meta's [emg2qwerty](https://github.com/facebookresearch/emg2qwerty) dataset, all trained with CTC loss under identical conditions, then ran an augmentation ablation and a training-data-efficiency study.

### Credits and license

This project builds on other people's work:
- **Meta's emg2qwerty** ([Sivakumar et al., 2024](https://arxiv.org/abs/2410.20081); [original repo](https://github.com/facebookresearch/emg2qwerty)): the dataset, data loading, transforms, the TDS baseline model and the training/evaluation pipeline. Their README is kept unchanged at the bottom of this page.
- **The UCLA course staff** (C147/C247 starter repo): the single-subject setup and the starter README, also kept below.

**My work** (Nov 30 – Dec 3, 2026): the shared CTC module with swappable encoders; the GRU/LSTM, CNN+RNN hybrid and Transformer/Conformer encoders; chunked test-time inference; the fixes for the Apple GPU bugs; the experiment launcher, results records and cloud job queue; all experiments, the analysis and the report. The commit history shows exactly what I changed on top of the starter code.

Released under the same license as the original: **CC BY-NC-SA 4.0** (see [LICENSE](LICENSE)). Non-commercial use only.

![Character error rate by architecture](results/figures/fig1_architectures.png)

## Results

Character error rate (CER, lower is better), mean ± std over 3 seeds, 150 epochs on an NVIDIA L4. Models are size-matched (5.1–5.6 M parameters); selection used validation only, test was never tuned on.

| Architecture | val CER | test CER |
|---|---|---|
| TDS convolution (course baseline) | 19.10 ± 0.42 | 21.43 ± 0.31 |
| Bidirectional GRU | 14.78 ± 0.47 | 14.66 ± 0.66 |
| CNN + BiGRU hybrid | 13.53 ± 0.31 | 14.69 ± 0.45 |
| **Conv + Conformer** | **12.21 ± 0.16** | **13.90 ± 0.55** |

- **The Conformer wins on every seed** (its worst seed beats the hybrid's best), on both the GPU and an Apple-silicon Mac. Plain attention without convolution did badly (24.04 at 40 epochs): on this little data, attention needs convolution.
- **Augmentation:** temporal jitter matters most. Removing it alone (14.43) hurt more than removing all three augmentations (13.46), on every seed.
- **Data efficiency:** with equal training steps, the Conformer is the best model at every training-set size (4 to 16 sessions).
- **Engineering lessons:** found and worked around three Apple GPU (MPS) correctness bugs (long-sequence inference, BatchNorm gradients, LSTM dropout) by cross-checking against CUDA and CPU; built chunked inference so attention models can be tested on a 19-minute session.

## What's in this repo

| Path | Contents |
|---|---|
| [report/](report/) | The NeurIPS-format report (PDF, LaTeX source, Overleaf zip) |
| [results/](results/) | Every run with its command, commit and numbers; comparison tables; figures and the script that makes them |
| [results/daily_log.md](results/daily_log.md) | What was done each day, in plain words |
| [results/project_plan.md](results/project_plan.md), [results/plans/](results/plans/) | Hypotheses, decisions and how each plan turned out |
| [results/concepts.md](results/concepts.md) | Plain-language explanations of every technique used |
| `emg2qwerty/modules.py`, `lightning.py` | Encoders (TDS, LSTM/GRU, hybrid, Transformer/Conformer) behind one shared CTC module; chunked inference |
| `config/model/` | One config per architecture |
| `scripts/run_experiment.sh`, `scripts/gcp/` | Reproducible run launcher (each run pinned to a commit) and the Google Cloud job queue |

## Reproducing a result

Setup and data download are as in the original README below (only subject 89335547 is needed: `scripts/download_single_user.sh`). Then, for example, the Conformer final:

```shell
scripts/run_experiment.sh transformer/conformer_final model=conformer trainer.max_epochs=150 seed=1501
```

Other models: `model=tds`, `model=gru`, `model=hybrid_gru module.encoder.downsample=2`. Each run writes `logs/<name>/results.json` with val and test CER, the commit and the hardware. On a Mac, set `PYTORCH_ENABLE_MPS_FALLBACK=1`.

Built with help from Claude Code (Anthropic) as described in the report's AI Usage Statement.

---

*Below: the course's starter README and the original emg2qwerty README, unchanged.*

# C147/247 Final Project
### Fall 2026 

This course project is built upon the emg2qwerty work from Meta. The first section of this README provides some guidance for working with the repo and contains a running list of FAQs. **Note that the rest of the README is from the original repo and we encourage you to take a look at their work.**

## Guiding Tips + FAQs
_Last updated 2/13/2025_
- Read through the Project Guidelines to ensure that you have a clear understanding of what we expect
- Familiarize yourself with the prediction task and get a high-level understanding of their base architecture (it would be beneficial to read about CTC loss)
- Get comfortable with the codebase
  - ```lightning.py``` + ```modules.py``` - where most of your model architecture development will take place
  - ```data.py``` - defines PyTorch dataset (likely will not need to touch this much)
  - ```transforms.py``` - implement more data transforms and other preprocessing techniques
  - ```config/*.yaml``` - modify model hyperparameters and PyTorch Lightning training configuration
    - **Q: How do we update these configuration files?** A: Note the structure of YAML files include basic key-value pairs (i.e. ```<key>: <value>```) and hierarchical structure. So, for instance, if we wanted to update the ```mlp_features``` hyperparameter of the ```TDSConvCTCModule```, we would change the value at line 5 of ```config/model/tds_conv_ctc.yaml``` (under ```module```). _Read more details [here](https://pytorch-lightning.readthedocs.io/en/1.3.8/common/lightning_cli.html)._
    - **Q: Where do we configure data splitting?** A: Refer to ```config/user/single_user.yaml```. Be careful with your edits, so that you don't accidentally move the test data into your training set.

# emg2qwerty
[ [`Paper`](https://arxiv.org/abs/2410.20081) ] [ [`Dataset`](https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/emg2qwerty-data-2021-08.tar.gz) ] [ [`Blog`](https://ai.meta.com/blog/open-sourcing-surface-electromyography-datasets-neurips-2024/) ] [ [`BibTeX`](#citing-emg2qwerty) ]

A dataset of surface electromyography (sEMG) recordings while touch typing on a QWERTY keyboard with ground-truth, benchmarks and baselines.

<p align="center">
  <img src="https://github.com/user-attachments/assets/71a9f361-7685-4188-83c3-099a009b6b81" height="80%" width="80%" alt="alt="sEMG recording" >
</p>

## Setup

```shell
# Install [git-lfs](https://git-lfs.github.com/) (for pretrained checkpoints)
git lfs install

# Clone the repo, setup environment, and install local package
git clone git@github.com:joe-lin-tech/emg2qwerty.git ~/emg2qwerty 
cd ~/emg2qwerty
conda env create -f environment.yml
conda activate emg2qwerty
pip install -e .

# Download the dataset, extract, and symlink to ~/emg2qwerty/data
cd ~ && wget https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/emg2qwerty-data-2021-08.tar.gz
tar -xvzf emg2qwerty-data-2021-08.tar.gz
ln -s ~/emg2qwerty-data-2021-08 ~/emg2qwerty/data
```

## Data

The dataset consists of 1,136 files in total - 1,135 session files spanning 108 users and 346 hours of recording, and one `metadata.csv` file. Each session file is in a simple HDF5 format and includes the left and right sEMG signal data, prompted text, keylogger ground-truth, and their corresponding timestamps. `emg2qwerty.data.EMGSessionData` offers a programmatic read-only interface into the HDF5 session files.

To load the `metadata.csv` file and print dataset statistics,

```shell
python scripts/print_dataset_stats.py
```

<p align="center">
  <img src="https://user-images.githubusercontent.com/172884/131012947-66cab4c4-963c-4f1a-af12-47fea1681f09.png" alt="Dataset statistics" height="50%" width="50%">
</p>

To re-generate data splits,

```shell
python scripts/generate_splits.py
```

The following figure visualizes the dataset splits for training, validation and testing of generic and personalized user models. Refer to the paper for details of the benchmark setup and data splits.

<p align="center">
  <img src="https://user-images.githubusercontent.com/172884/131012465-504eccbf-8eac-4432-b8aa-0e453ad85b49.png" alt="Data splits">
</p>

To re-format data in [EEG BIDS format](https://bids-specification.readthedocs.io/en/stable/04-modality-specific-files/03-electroencephalography.html),

```shell
python scripts/convert_to_bids.py
```

## Training

Generic user model:

```shell
python -m emg2qwerty.train \
  user=generic \
  trainer.accelerator=gpu trainer.devices=8 \
  --multirun
```

Personalized user models:

```shell
python -m emg2qwerty.train \
  user="single_user" \
  trainer.accelerator=gpu trainer.devices=1
```

If you are using a Slurm cluster, include "cluster=slurm" override in the argument list of above commands to pick up `config/cluster/slurm.yaml`. This overrides the Hydra Launcher to use [Submitit plugin](https://hydra.cc/docs/plugins/submitit_launcher). Refer to Hydra documentation for the list of available launcher plugins if you are not using a Slurm cluster.

## Testing

Greedy decoding:

```shell
python -m emg2qwerty.train \
  user="glob(user*)" \
  checkpoint="${HOME}/emg2qwerty/models/personalized-finetuned/\${user}.ckpt" \
  train=False trainer.accelerator=cpu \
  decoder=ctc_greedy \
  hydra.launcher.mem_gb=64 \
  --multirun
```

Beam-search decoding with 6-gram character-level language model:

```shell
python -m emg2qwerty.train \
  user="glob(user*)" \
  checkpoint="${HOME}/emg2qwerty/models/personalized-finetuned/\${user}.ckpt" \
  train=False trainer.accelerator=cpu \
  decoder=ctc_beam \
  hydra.launcher.mem_gb=64 \
  --multirun
```

The 6-gram character-level language model, used by the first-pass beam-search decoder above, is generated from [WikiText-103 raw dataset](https://huggingface.co/datasets/wikitext), and built using [KenLM](https://github.com/kpu/kenlm). The LM is available under `models/lm/`, both in the binary format, and the human-readable [ARPA format](https://cmusphinx.github.io/wiki/arpaformat/). These can be regenerated as follows:

1. Build kenlm from source: <https://github.com/kpu/kenlm#compiling>
2. Run `./scripts/lm/build_char_lm.sh <ngram_order>`

## License

emg2qwerty is CC-BY-NC-4.0 licensed, as found in the LICENSE file.

## Citing emg2qwerty

```
@misc{sivakumar2024emg2qwertylargedatasetbaselines,
      title={emg2qwerty: A Large Dataset with Baselines for Touch Typing using Surface Electromyography},
      author={Viswanath Sivakumar and Jeffrey Seely and Alan Du and Sean R Bittner and Adam Berenzweig and Anuoluwapo Bolarinwa and Alexandre Gramfort and Michael I Mandel},
      year={2024},
      eprint={2410.20081},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2410.20081},
}
```
