import argparse
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.ticker import FuncFormatter


def format_ratio(x, pos):
    return f"{x:.2f}"


# Measured layer-wise activation sparsity from trained FireFly-T models (Fig. 11 in paper)
MEASURED_SPARSITY = {
    "CIFAR-Net": np.array([
        0.66666543, 0.8980537, 0.8647287, 0.91715527,
        0.9148073, 0.9017711, 0.9383413, 0.9878963,
    ]),
    "Spikingformer-4-256": np.array([
        0.6622389, 0.7612191, 0.77869153, 0.85006577, 0.7951274, 0.72388285,
        0.81506884, 0.8064599, 0.60382295, 0.30277508, 0.7752076, 0.9424775,
        0.7646949, 0.7852765, 0.8383708, 0.85859036, 0.69388455, 0.65486676,
        0.7516791, 0.96802175, 0.77771175, 0.79065114, 0.81808424, 0.8763942,
        0.64036787, 0.6842553, 0.7169939, 0.96957934, 0.78465784, 0.87822104,
        0.8712404, 0.8985828, 0.51064354, 0.9012778, 0.74884367, 0.9500971,
    ]),
    "Spikingformer-8-512": np.array([
        0.66639555, 0.7810855, 0.8212745, 0.86786795, 0.75858676, 0.6606454,
        0.7528104, 0.8817796, 0.42246002, 0.44365492, 0.75096023, 0.95570064,
        0.74498594, 0.7335885, 0.80288386, 0.900375, 0.6012718, 0.68460137,
        0.72407526, 0.97159415, 0.7271828, 0.74440527, 0.84180355, 0.8978815,
        0.8728881, 0.7740737, 0.72973835, 0.9784402, 0.7436368, 0.7741276,
        0.8798193, 0.8993733, 0.846777, 0.7950194, 0.74580646, 0.98336446,
        0.7496256, 0.8067934, 0.9241184, 0.90302074, 0.94056207, 0.8490359,
        0.73795986, 0.98625475, 0.7462641, 0.7762572, 0.9139059, 0.9337103,
        0.9359712, 0.8175864, 0.7300581, 0.9860667, 0.75269866, 0.8097286,
        0.9279801, 0.93520075, 0.9355685, 0.7801075, 0.73469156, 0.9855982,
        0.7392959, 0.8991069, 0.95658875, 0.8911393, 0.95477223, 0.9421919,
        0.71561414, 0.97910345,
    ]),
}


def plot_sparsity(output_path="sparsity.pdf"):
    plt.style.use("seaborn-v0_8-whitegrid")
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.labelsize": 11,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.grid": True,
        "grid.alpha": 0.5,
        "grid.linestyle": "--",
        "lines.linewidth": 2.0,
    })

    network_names = list(MEASURED_SPARSITY.keys())
    data = [MEASURED_SPARSITY[k] for k in network_names]
    means = [np.mean(d) for d in data]
    colors = plt.cm.Set2.colors

    fig = plt.figure(figsize=(12, 2.5))
    gs = gridspec.GridSpec(1, 3, width_ratios=[len(data[0]) + 8, len(data[1]), len(data[2])], wspace=0)

    handles, labels = [], []
    for i, (d, name) in enumerate(zip(data, network_names)):
        ax = fig.add_subplot(gs[i])
        x = np.arange(len(d))
        h1, = ax.plot(x, d, color=colors[i], lw=2.2, label=name)
        ax.fill_between(x, d, color=colors[i], alpha=0.15)
        h2 = ax.axhline(means[i], color="gray", linestyle="--", lw=1.2, label=f"Mean = {means[i] * 100:.2f}%")
        handles.extend([h1, h2])
        labels.extend([h1.get_label(), h2.get_label()])

        ax.yaxis.set_major_formatter(FuncFormatter(format_ratio))
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0, len(d) - 1)
        if i == 0:
            ax.set_ylabel("Sparsity", fontsize=11.5)
            ax.set_xticks(np.arange(0, len(d), 2))
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", which="both", length=0)
            step = 5
            ax.set_xticks(np.arange(0, len(d) - (1 if i == 1 else 0), step))

    fig.text(0.5, 0.09, "Layer Index", ha="center", va="center", fontsize=11.5)
    fig.text(0.5, 0.95, "Sparsity Distribution Across Network Layers", ha="center", va="center",
             fontsize=12, fontweight="bold")
    fig.legend(handles, labels, loc="lower right", ncol=3, frameon=True, framealpha=0.9,
               bbox_to_anchor=(0.986, 0.23))
    plt.tight_layout(rect=[0, 0.09, 1, 0.95])
    plt.savefig(output_path, bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot layer-wise activation sparsity distribution (Paper Fig. 11)")
    parser.add_argument("--output", type=str, default="sparsity.pdf", help="Output figure path")
    args = parser.parse_args()
    plot_sparsity(args.output)
