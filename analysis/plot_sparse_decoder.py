import argparse
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import gridspec
from scipy.interpolate import make_interp_spline

from simulator import WorkloadBalancingSimulator

# Pre-simulated normalized cycle counts at 75% sparsity (FH=FW=32, KH=KW=3, CI=2048, PARALLEL=16)
DEFAULT_LENGTH_RANGE = [2, 4, 8, 16, 32, 64, 128, 256]
DEFAULT_DISPATCH_CYCLES = {
    2: [18874368, 9636384, 6531488, 5394976, 4977088, 4790304, 4694048, 4668736],
    4: [37748736, 18874368, 9437184, 5509568, 4976000, 4774016, 4699968, 4661504],
    6: [56623104, 28311552, 14155776, 7077888, 4965120, 4768896, 4678656, 4679808],
    8: [75497472, 37748736, 18874368, 9437184, 5030528, 4761984, 4702208, 4666496],
}


def run_simulation(sparsity: float = 0.75, ci: int = 2048):
    fh, fw, kh, kw = 32, 32, 3, 3
    bank, parallel, mux, fifo = 1, 16, 1, 1
    results = {}
    for g in [2, 4, 6, 8]:
        cycles_list = []
        for length in DEFAULT_LENGTH_RANGE:
            sim = WorkloadBalancingSimulator(fh, fw, kh, kw, ci, bank, parallel, length, g, mux, fifo, sparsity)
            cycles = sim.simulate_dispatch() * parallel * g * mux
            cycles_list.append(cycles)
            print(f"G={g}, P_Ci={length}: normalized_cycles={cycles}")
        results[g] = cycles_list
    return results


def plot_sparse_decoder(dispatch_cycles: dict, output_path: str = "fig12_sparse_decoder.pdf"):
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

    length_range = DEFAULT_LENGTH_RANGE
    g_values = [2, 4, 6, 8]
    colors = plt.cm.Set2.colors

    efficiencies = {}
    all_eff = []
    for g in g_values:
        d_list = dispatch_cycles[g]
        eff = [
            (d_list[0] / d) * ((d_list[0] * length_range[0]) / (d * length_range[idx]))
            for idx, d in enumerate(d_list)
        ]
        efficiencies[g] = eff
        all_eff.extend(eff)

    min_eff, max_eff = min(all_eff), max(all_eff)
    max_f_per_g, best_pci_per_g = [], []

    fig = plt.figure(figsize=(12, 2.5))
    gs = gridspec.GridSpec(1, len(g_values) + 1, width_ratios=[1] * (len(g_values) + 1), wspace=0.0)
    axes = [fig.add_subplot(gs[i]) for i in range(len(g_values))]
    handles, labels = [], []

    for i, g in enumerate(g_values):
        norm_eff = [(e - min_eff) / (1.3 * (max_eff - min_eff)) + 0.2 for e in efficiencies[g]]
        ax = axes[i]
        x_smooth = np.linspace(min(length_range), max(length_range), 600)
        y_smooth = make_interp_spline(length_range, norm_eff, k=2)(x_smooth)
        max_f_per_g.append(float(np.max(y_smooth)))
        best_pci_per_g.append(float(x_smooth[int(np.argmax(y_smooth))]))

        h1, = ax.plot(x_smooth, y_smooth, color=colors[i % len(colors)], label=f"G = {g}")
        ax.fill_between(x_smooth, y_smooth, alpha=0.15, color=colors[i % len(colors)])
        ax.scatter(length_range, norm_eff, color=colors[i % len(colors)], zorder=3)
        handles.append(h1)
        labels.append(f"G = {g}")

        ax.set_xticks(length_range[1:])
        ax.set_xlim(2, 70)
        ax.set_ylim(0, 1.02)
        if i == 0:
            ax.set_ylabel(r"Composite Performance ($F$)", fontsize=11.5)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", which="both", length=0)

    axes[0].legend(handles=handles, labels=labels, loc="upper left", fontsize=11, frameon=True, framealpha=0.9)
    fig.text(0.5, 0.09, r"Channel-In Parallelism ($P_{C_i}$)", ha="center", va="center", fontsize=11.5)
    fig.text(
        0.43, 0.95,
        r"Composite Performance $F$ vs. Channel-In Parallelism $P_{C_i}$ across Throughput $G$",
        ha="center", va="center", fontsize=12, fontweight="bold",
    )
    fig.text(0.89, 0.95, r"Maximum $F$ vs. $P_{C_i}$", ha="center", va="center", fontsize=12, fontweight="bold")

    ax_sum = fig.add_subplot(gs[-1])
    pci_arr = np.floor(np.array(best_pci_per_g))
    y_arr = np.array(max_f_per_g)
    slope, intercept = np.polyfit(pci_arr, y_arr, 1)
    y_pred = slope * pci_arr + intercept

    ax_sum.plot(pci_arr, y_pred, color=colors[7], linestyle="-", label=f"Coef. = {slope:.2f}")
    ax_sum.fill_between(pci_arr, y_pred, alpha=0.15, color=colors[7])
    ax_sum.scatter(pci_arr, y_arr, color=colors[7], zorder=3)
    ax_sum.set_xticks(pci_arr)
    ax_sum.set_xticklabels(["" for _ in pci_arr])
    for val in pci_arr[:-1]:
        ax_sum.text(val, -0.03, f"{int(val)}", ha="center", va="top", fontsize=10, transform=ax_sum.get_xaxis_transform())
    ax_sum.text(pci_arr[-1] - 1.25, -0.03, f"{int(pci_arr[-1])}", ha="center", va="top", fontsize=10,
                transform=ax_sum.get_xaxis_transform())
    ax_sum.set_ylim(0, 1.02)
    ax_sum.set_xlim(4.95, 37.05)
    ax_sum.tick_params(axis="y", which="both", length=0)
    ax_sum.set_yticklabels([])
    ax_sum.legend(loc="lower right", fontsize=11, frameon=True, framealpha=0.9)

    plt.tight_layout(rect=[0, 0.09, 1, 0.95])
    plt.savefig(output_path, bbox_inches="tight")
    print(f"Saved Fig. 12 to {output_path} (linear scaling slope = {slope:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce FireFly-T Paper Fig. 12 (Sparse Decoder Configuration)")
    parser.add_argument("--simulate", action="store_true", help="Re-run cycle-accurate architectural simulation")
    parser.add_argument("--sparsity", type=float, default=0.75, help="Input spike sparsity (default: 0.75)")
    parser.add_argument("--output", type=str, default="fig12_sparse_decoder.pdf", help="Output PDF path")
    args = parser.parse_args()

    data = run_simulation(sparsity=args.sparsity) if args.simulate else DEFAULT_DISPATCH_CYCLES
    plot_sparse_decoder(data, output_path=args.output)
