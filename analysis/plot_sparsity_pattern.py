import argparse
import csv
import os
import random
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import gridspec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from scipy.interpolate import PchipInterpolator

from simulator import WorkloadBalancingSimulator

PATTERNS = ["element-wise", "pixel-wise", "block-wise"]
PATTERN_TITLES = {
    "element-wise": "A) Element-wise",
    "pixel-wise": "B) Pixel-wise",
    "block-wise": "C) Block-wise",
}


def run_sweep(csv_path: str):
    fh, fw, kh, kw, ci = 32, 32, 3, 3, 512
    bank, parallel, length, worker, mux, fifo = 4, 16, 16, 4, 1, 1
    rows = []
    for pattern in ["element-wise", "channel-wise", "pixel-wise", "block-wise"]:
        for s_pct in range(50, 101, 1):
            sparsity = s_pct / 100.0
            random.seed(0)
            np.random.seed(0)
            sim = WorkloadBalancingSimulator(
                fh, fw, kh, kw, ci, bank, parallel, length, worker, mux, fifo, sparsity, pattern
            )
            random.seed(0); np.random.seed(0)
            cb = sim.simulate_crossbar(conflict=True) * parallel * mux
            random.seed(0); np.random.seed(0)
            dp = sim.simulate_dispatch() * parallel * worker * mux
            random.seed(0); np.random.seed(0)
            sp = sim.simulate_dispatch_spatial() * parallel * worker * mux
            rows.append({
                "Sparsity": sparsity,
                "Crossbar_Cycles": cb,
                "Dispatch_Cycles": dp,
                "Spatial_Cycles": sp,
                "Pattern": pattern,
            })
            print(f"pattern={pattern:12s} sparsity={sparsity:.2f} crossbar={cb} ours={dp} spatial={sp}")

    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Sparsity", "Crossbar_Cycles", "Dispatch_Cycles", "Spatial_Cycles", "Pattern"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved sweep data to {csv_path}")


def plot_sparsity_patterns(csv_path: str, output_path: str = "fig14_sparsity_pattern.pdf"):
    plt.style.use("seaborn-v0_8-whitegrid")
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.labelsize": 15,
        "axes.titlesize": 17,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.grid": True,
        "grid.alpha": 0.5,
        "grid.linestyle": "--",
        "lines.linewidth": 2.0,
    })

    with open(csv_path, "r") as f:
        existing_data = list(csv.DictReader(f))

    desired = {s / 100.0 for s in (list(range(50, 100, 3)) + [100])}
    all_data = {}
    for pattern in PATTERNS:
        p_rows = sorted(
            [r for r in existing_data if r.get("Pattern", "element-wise") == pattern],
            key=lambda x: float(x["Sparsity"]),
        )
        sp_list, cb_list, dp_list, sa_list = [], [], [], []
        for row in p_rows:
            s = float(row["Sparsity"])
            if any(abs(s - ds) < 1e-6 for ds in desired):
                c_cyc = int(row["Crossbar_Cycles"])
                d_cyc = int(row["Dispatch_Cycles"])
                s_cyc = int(row.get("Spatial_Cycles", 0))
                sp_list.append(s)
                cb_list.append(1.0 / c_cyc if c_cyc > 0 else 0.0)
                dp_list.append(1.0 / d_cyc if d_cyc > 0 else 0.0)
                sa_list.append(1.0 / s_cyc if s_cyc > 0 else 0.0)
        all_data[pattern] = {
            "sparsity": np.array(sp_list),
            "crossbar": np.array(cb_list),
            "dispatch": np.array(dp_list),
            "spatial": np.array(sa_list),
        }

    colors = plt.cm.Set2.colors
    fig = plt.figure(figsize=(8, 3.1))
    outer = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.0)

    ratios_summary = []
    for i, pattern in enumerate(PATTERNS):
        ax = fig.add_subplot(outer[i])
        d = all_data[pattern]
        sparsity, cb, dp, sa = d["sparsity"], d["crossbar"], d["dispatch"], d["spatial"]
        max_perf = max(np.max(cb), np.max(dp), np.max(sa))
        n_cb, n_dp, n_sa = cb / max_perf, dp / max_perf, sa / max_perf

        xs = np.linspace(sparsity.min(), sparsity.max(), 300)
        cb_i = PchipInterpolator(sparsity, n_cb)
        dp_i = PchipInterpolator(sparsity, n_dp)
        sa_i = PchipInterpolator(sparsity, n_sa)
        cb_s, dp_s, sa_s = cb_i(xs), dp_i(xs), sa_i(xs)

        ax.plot(xs, cb_s, label="Crossbar", color=colors[0], zorder=2)
        ax.fill_between(
            xs, cb_s, 0 if pattern == "element-wise" else dp_s, color=colors[0], alpha=0.15, zorder=1
        )
        ax.scatter(sparsity, n_cb, color=colors[0], zorder=2, s=20)

        ax.plot(xs, dp_s, label="Ours", color=colors[1], zorder=3)
        ax.fill_between(
            xs, dp_s, cb_s if pattern == "element-wise" else 0, color=colors[1], alpha=0.15, zorder=1
        )
        ax.scatter(sparsity, n_dp, color=colors[1], zorder=3, s=20)

        ax.plot(xs, sa_s, label="Ours-Spatial", linestyle="--", color=colors[2], zorder=4)
        ax.fill_between(
            xs, sa_s, dp_s if pattern == "element-wise" else cb_s, color=colors[2], alpha=0.3, zorder=1
        )
        ax.scatter(sparsity, n_sa, color=colors[2], zorder=4, s=20)

        target_s = 0.75
        cb_v, dp_v, sa_v = float(cb_i(target_s)), float(dp_i(target_s)), float(sa_i(target_s))
        ratio = dp_v / cb_v
        ratios_summary.append(f"{pattern}: Ours/Crossbar={ratio:.2f}x, Spatial/Crossbar={sa_v / cb_v:.2f}x")

        axins = inset_axes(
            ax, width="28%", height="35%", loc="center left",
            bbox_to_anchor=(0.01, 0, 1, 0.82), bbox_transform=ax.transAxes,
        )
        axins.plot(xs, cb_s, color=colors[0], linewidth=1.5, zorder=2)
        axins.plot(xs, dp_s, color=colors[1], linewidth=1.5, zorder=3)
        axins.plot(xs, sa_s, color=colors[2], linestyle="--", linewidth=1.5, zorder=4)
        axins.scatter([target_s], [cb_v], color=colors[0], zorder=2, s=30)
        axins.scatter([target_s], [dp_v], color=colors[1], zorder=3, s=30)
        axins.scatter([target_s], [sa_v], color=colors[2], zorder=4, s=30)
        axins.plot([target_s, target_s], [cb_v, dp_v], color="gray", linewidth=2, zorder=5)

        zm_x = 0.0375
        zm_y = zm_x * (1.1 / 0.5)
        cy = (max(cb_v, dp_v, sa_v) + min(cb_v, dp_v, sa_v)) / 2.0
        axins.set_xlim(target_s - zm_x, target_s + zm_x)
        axins.set_ylim(cy - zm_y, cy + zm_y)
        xlim, ylim = axins.get_xlim(), axins.get_ylim()
        axins.text(
            xlim[0] + 0.105, ylim[1] - 0.015, f"{ratio:.2f}x",
            color="gray", fontsize=14, fontweight="bold", va="top", ha="left", zorder=5,
        )
        axins.set_xticks([])
        axins.set_yticks([])
        axins.patch.set_alpha(0.9)
        for spine in axins.spines.values():
            spine.set_linewidth(1.5)
            spine.set_color("gray")

        patch, c1, c2 = mark_inset(ax, axins, loc1=3, loc2=1, fc="none", ec="gray", lw=1.5)
        patch.set_zorder(5)
        for conn in (c1, c2):
            conn.set_linestyle("--")
            conn.set_linewidth(1.0)
            conn.set_zorder(5)

        ax.set_xlim(0.50, 1.0)
        ax.set_ylim(0.0, 1.05)
        if i == 0:
            ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
            ax.set_xticklabels(["0.5", "0.6", "0.7", "0.8", "0.9", "1.0|0.5"])
            ax.set_ylabel(r"Performance ($R$)", fontsize=15)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_yticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])
            for lbl in ax.yaxis.get_ticklabels():
                lbl.set_verticalalignment("bottom")
        elif i == len(PATTERNS) - 1:
            ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
            ax.set_xticklabels(["0.6", "0.7", "0.8", "0.9", "1.0"])
            ax.set_yticklabels([])
            ax.tick_params(axis="y", which="both", length=0)
        else:
            ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
            ax.set_xticklabels(["0.6", "0.7", "0.8", "0.9", "1.0|0.5"])
            ax.set_yticklabels([])
            ax.tick_params(axis="y", which="both", length=0)

        ax.set_title(PATTERN_TITLES[pattern], fontsize=15.5, fontweight="bold")
        if i == 0:
            ax.legend(loc="upper left", fontsize=12, frameon=True, framealpha=0.9)

    fig.text(0.5, 0.0375, "Sparsity", ha="center", fontsize=15)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(output_path, bbox_inches="tight")
    print(f"Saved Fig. 14 to {output_path} | " + " ; ".join(ratios_summary))


if __name__ == "__main__":
    default_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sparsity_pattern.csv")
    parser = argparse.ArgumentParser(description="Reproduce FireFly-T Paper Fig. 14 (Sparsity Pattern Sensitivity)")
    parser.add_argument("--simulate", action="store_true", help="Re-run full sparsity sweep from scratch")
    parser.add_argument("--csv", type=str, default=default_csv, help="Path to sweep CSV file")
    parser.add_argument("--output", type=str, default="fig14_sparsity_pattern.pdf", help="Output PDF path")
    args = parser.parse_args()

    if args.simulate or not os.path.exists(args.csv):
        run_sweep(args.csv)
    plot_sparsity_patterns(args.csv, output_path=args.output)
