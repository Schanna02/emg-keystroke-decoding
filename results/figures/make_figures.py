"""Make the report figures from the recorded results.

Run from the repo root:  .venv/bin/python results/figures/make_figures.py
Writes PDF (for the paper) and PNG (for quick viewing) next to this file.

Numbers are copied from the results files named in each block (some runs live
only on stopped GCP VMs, so they can't be read from logs/ here). Training
curves are read from the Mac runs' TensorBoard logs in logs/.
"""
from pathlib import Path
import glob
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent
ROOT = OUT.parent.parent

# Fixed categorical order (reference palette slots 1-4); color follows the model.
COLOR = {"TDS": "#257de0", "RNN": "#f47230", "Hybrid": "#00b894", "Conformer": "#f2a600"}
MARKER = {"TDS": "o", "RNN": "s", "Hybrid": "^", "Conformer": "D"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "savefig.dpi": 200,
    "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 1. architectures
# comparison_gcp.md (per-seed table). Test = chunked for every model (the only
# test the Conformer can run); TDS chunked = full exactly, so its full value is used.
GCP = {
    "TDS": {"val": [19.36, 19.32, 18.61], "test": [21.22, 21.29, 21.79]},
    "RNN": {"val": [14.24, 15.11, 14.98], "test": [14.48, 15.39, 14.11]},
    "Hybrid": {"val": [13.20, 13.82, 13.58], "test": [14.26, 14.65, 15.15]},
    "Conformer": {"val": [12.07, 12.18, 12.38], "test": [13.49, 14.52, 13.70]},
}
LABEL = {"TDS": "TDS\n(baseline)", "RNN": "BiGRU", "Hybrid": "CNN +\nBiGRU", "Conformer": "Conv +\nConformer"}


def fig_architectures():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.3), sharey=True)
    names = list(GCP)
    for ax, key, title in zip(axes, ["val", "test"], ["Validation CER", "Test CER (chunked)"]):
        for i, n in enumerate(names):
            vals = GCP[n][key]
            if not vals:
                ax.text(i, 2, "pending", ha="center", va="bottom", color=TEXT2, fontsize=6.5, rotation=90)
                continue
            m = st.mean(vals)
            ax.bar(i, m, width=0.6, color=COLOR[n], edgecolor="white", linewidth=2)
            ax.scatter([i] * len(vals), vals, s=10, color=TEXT, zorder=3, linewidths=0)
            ax.text(i, m + 0.6, f"{m:.1f}", ha="center", va="bottom", color=TEXT, fontsize=7)
        ax.set_xticks(range(len(names)), [LABEL[n] for n in names])
        ax.set_title(title, color=TEXT)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("CER (%)")
    axes[0].set_ylim(0, 25)
    fig.text(0.5, -0.06, "GCP L4, 150 epochs; bar = mean over seeds, dots = individual seeds",
             ha="center", color=TEXT2, fontsize=6.5)
    save(fig, "fig1_architectures")


# ---------------------------------------------------------------- 2. training curves
MAC_FINALS = {
    "TDS": "tds/final_150ep_bnfix",
    "RNN": "rnn/mac_lstm_dropfix_final_150ep",
    "Hybrid": "hybrid/mac_hgru_ds2_final_150ep",
    "Conformer": "transformer/mac_conformer_final_150ep",
}
CURVE_LABEL = {"TDS": "TDS", "RNN": "BiLSTM", "Hybrid": "CNN + BiGRU", "Conformer": "Conv + Conformer"}


def val_curve(run):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    d = sorted(glob.glob(str(ROOT / "logs" / run / "lightning_logs" / "version_*")))[-1]
    ea = EventAccumulator(d)
    ea.Reload()
    return [e.value for e in ea.Scalars("val/CER")][:150]   # last entry = re-validation of best ckpt


END_Y = {"TDS": 19.5, "RNN": 16.5, "Hybrid": 14.3, "Conformer": 12.0}


def fig_curves():
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for n, run in MAC_FINALS.items():
        v = val_curve(run)
        ax.plot(range(1, len(v) + 1), v, color=COLOR[n], label=CURVE_LABEL[n])
        # end labels at hand-set heights so the three close curves don't collide
        ax.annotate(CURVE_LABEL[n], (len(v), v[-1]), xytext=(153, END_Y[n]), textcoords="data",
                    va="center", fontsize=6.5, color=TEXT, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=COLOR[n], linewidth=0.6))
    ax.set_ylim(10, 60)
    ax.set_xlim(0, 150)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation CER (%)")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Training curves (Mac, 150 epochs, seed 1501)", color=TEXT)
    save(fig, "fig2_training_curves")


# ---------------------------------------------------------------- 3. data efficiency
# d_data_efficiency.md, "All three curves" (val/CER, equal ~4,800 steps per point).
MINUTES = [64, 128, 192, 256]
DEFF = {
    "TDS": [30.93, 24.61, 22.60, 21.95],
    "Hybrid": [24.30, 19.05, 16.57, 15.11],
    "Conformer": [22.40, 17.41, 16.06, 13.74],
}


def fig_data_efficiency():
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for n, ys in DEFF.items():
        ax.plot(MINUTES, ys, color=COLOR[n], marker=MARKER[n], markersize=5,
                markeredgecolor="white", markeredgewidth=1, label=CURVE_LABEL[n])
        ax.annotate(CURVE_LABEL[n], (MINUTES[-1], ys[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=6.5, color=TEXT)
    ax.set_xticks(MINUTES, ["4\n(~64)", "8\n(~128)", "12\n(~192)", "16\n(~256)"])
    ax.set_xlim(50, 300)
    ax.set_ylim(10, 35)
    ax.set_xlabel("Training sessions (minutes of data)")
    ax.set_ylabel("Validation CER (%)")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Data efficiency (40-epoch-equivalent steps)", color=TEXT)
    save(fig, "fig3_data_efficiency")


# ---------------------------------------------------------------- 4. augmentation
# b_augmentation.md. Left: 40-epoch ablation (val). Right: 150-epoch follow-ups (test, chunked).
ABL40 = [("All on", 13.74), ("No band rotation", 13.20), ("No time jitter", 15.75),
         ("No SpecAugment", 12.96), ("All off", 13.87)]
# 150 epochs, GCP, seeds 1501-1503 (b_augmentation.md "3 seeds"; all on = GCP Conformer finals): test chunked
ABL150 = [("All on", [13.49, 14.52, 13.70]), ("No time jitter", [16.21, 15.73, 16.79]), ("All off", [15.69, 15.65, 16.25])]


def fig_augmentation():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.0), gridspec_kw={"width_ratios": [5, 3]})
    c = COLOR["Conformer"]
    ax = axes[0]
    labels = [a for a, _ in ABL40][::-1]
    vals = [v for _, v in ABL40][::-1]
    ax.barh(range(len(vals)), vals, height=0.6, color=c, edgecolor="white", linewidth=2)
    ax.axvline(ABL40[0][1], color=TEXT2, linewidth=0.8, linestyle="--")
    for i, v in enumerate(vals):
        ax.text(v + 0.2, i, f"{v:.2f}", va="center", fontsize=6.5, color=TEXT)
    ax.set_yticks(range(len(vals)), labels)
    ax.set_xlim(0, 18)
    ax.set_xlabel("Validation CER (%)")
    ax.set_title("40 epochs (GCP): remove one at a time", color=TEXT)
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    labels = [a for a, _ in ABL150][::-1]
    seeds = [t for _, t in ABL150][::-1]
    tests = [st.mean(t) for t in seeds]
    ax.barh(range(len(tests)), tests, height=0.6, color=c, edgecolor="white", linewidth=2)
    for i, (v, ts) in enumerate(zip(tests, seeds)):
        ax.scatter(ts, [i] * len(ts), s=8, color=TEXT, zorder=3, linewidths=0)
        ax.text(max(ts) + 0.6, i, f"{v:.1f}", va="center", fontsize=6.5, color=TEXT)
    ax.set_yticks(range(len(tests)), labels)
    ax.set_xlim(0, 19)
    ax.set_xlabel("Test CER (%, chunked)")
    ax.set_title("150 epochs (GCP, 3 seeds)", color=TEXT)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig4_augmentation")


if __name__ == "__main__":
    fig_architectures()
    fig_curves()
    fig_data_efficiency()
    fig_augmentation()
    print("wrote", sorted(p.name for p in OUT.glob("fig*")))
