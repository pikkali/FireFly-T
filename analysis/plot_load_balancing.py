import argparse
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib import gridspec
from scipy.interpolate import make_interp_spline, interp1d

from simulator import WorkloadBalancingSimulator

# Pre-simulated cycle counts matching Paper Fig. 13 (Sections 5.2 & 5.3)
DEFAULT_WORKER_CYCLES = {
    4: {1: 7786048, 2: 6369408, 4: 5506880},
    8: {1: 7809280, 2: 6250112, 4: 5481344, 8: 5020544},
}
DEFAULT_BANK_DATA = {
    "bank_range": np.array([1, 2, 4, 8, 16, 32]),
    "crossbar": np.array([19209664, 10927360, 6496064, 5231120, 4883584, 4766368]),
    "dispatch": np.array([5510656, 4955968, 4759104, 4688320, 4671424, 4652416]),
    "theoretical": np.array([4675328, 4656672, 4648800, 4635728, 4643952, 4643232]),
}
DEFAULT_SCALABILITY_DATA = {
    "parallel_range": np.array([1, 2, 4, 8, 16, 32, 64, 128]),
    "crossbar": np.array([18549642, 18745014, 18997568, 19502952, 21002304, 25598016, 41068288, 65449856]),
    "theoretical_crossbar": np.array([18396722, 18397026, 18488316, 18503928, 18564304, 18533920, 18643456, 18645760]),
    "dispatch": np.array([19910556, 20429960, 20983776, 21514048, 22074432, 22527872, 23012096, 23483904]),
    "theoretical_dispatch": np.array([18549642, 18549830, 18619688, 18636976, 18695152, 18665312, 18773376, 18785152]),
}


def run_bank_sweep(sparsity: float = 0.75):
    fh, fw, kh, kw, ci = 32, 32, 3, 3, 2048
    parallel, length, worker, mux, fifo = 16, 16, 4, 1, 1
    bank_range = np.array([1, 2, 4, 8, 16, 32])
    cb_list, dp_list, th_list = [], [], []
    for bank in bank_range:
        sim = WorkloadBalancingSimulator(fh, fw, kh, kw, ci, int(bank), parallel, length, worker, mux, fifo, sparsity)
        cb = sim.simulate_crossbar(conflict=True) * parallel * mux
        dp = sim.simulate_dispatch() * parallel * worker * mux
        th = sim.simulate_theoretical() * parallel
        cb_list.append(cb)
        dp_list.append(dp)
        th_list.append(th)
        print(f"B_m={bank}: Crossbar={cb}, Ours={dp}, Theoretical={th}")
    return {
        "bank_range": bank_range,
        "crossbar": np.array(cb_list),
        "dispatch": np.array(dp_list),
        "theoretical": np.array(th_list),
    }


def run_parallel_sweep(sparsity: float = 0.75):
    fh, fw, kh, kw, ci = 32, 128, 3, 3, 2048
    length, worker, mux, fifo = 16, 4, 1, 1
    parallel_range = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    cb_list, th_cb_list, dp_list, th_dp_list = [], [], [], []
    for p in parallel_range:
        sim_cb = WorkloadBalancingSimulator(fh, fw, kh, kw, ci, 8, int(p), length, worker, mux, fifo, sparsity)
        sim_dp = WorkloadBalancingSimulator(fh, fw, kh, kw, ci, 1, int(p), length, worker, mux, fifo, sparsity)
        cb_list.append(sim_cb.simulate_crossbar(conflict=True) * int(p) * mux)
        th_cb_list.append(sim_cb.simulate_theoretical() * int(p))
        dp_list.append(sim_dp.simulate_dispatch() * int(p) * worker * mux)
        th_dp_list.append(sim_dp.simulate_theoretical() * int(p))
        print(f"Parallel={p}: Crossbar={cb_list[-1]}, Ours={dp_list[-1]}")
    return {
        "parallel_range": parallel_range,
        "crossbar": np.array(cb_list),
        "theoretical_crossbar": np.array(th_cb_list),
        "dispatch": np.array(dp_list),
        "theoretical_dispatch": np.array(th_dp_list),
    }


def plot_load_balancing(
    worker_data: dict,
    bank_data: dict,
    scalability_data: dict,
    output_path: str = "fig13_load_balancing.pdf",
):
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
    colors = plt.cm.Set2.colors

    fig = plt.figure(figsize=(12, 2.5))
    outer = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.0)

    # Subplot A: R vs. P_Wo (G=4, G=8)
    inner_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.0)
    handles, labels, axes_a = [], [], []
    for i, (g, d_map) in enumerate(worker_data.items()):
        ax = fig.add_subplot(inner_gs[i])
        axes_a.append(ax)
        workers = sorted(d_map.keys())
        max_r = max(1.0 / v for v in d_map.values())
        eff = [(1.0 / d_map[w]) / max_r for w in workers]
        xs = np.linspace(min(workers), max(workers), 600)
        ys = make_interp_spline(workers, eff, k=2)(xs)
        h1, = ax.plot(xs, ys, color=colors[i], label=f"G = {g}")
        ax.fill_between(xs, ys, alpha=0.15, color=colors[i])
        ax.scatter(workers, eff, color=colors[i], zorder=3)
        handles.append(h1)
        labels.append(f"G = {g}")
        if i == 0:
            ax.set_xticks(workers)
            ax.set_xticklabels([str(x) if x != 4 else "4|1" for x in workers])
            ax.set_ylabel(r"Performance ($R$)", fontsize=11.5)
        else:
            ax.set_xticks(workers[1:])
            ax.set_xticklabels([str(x) if x != 8 else "8|0" for x in workers[1:]])
            ax.set_yticklabels([])
            ax.tick_params(axis="y", which="both", length=0)
        ax.set_xlim(min(workers), max(workers))
        ax.set_ylim(0.0, 1.02)
        ax.axhline(0.8, color=colors[7], linestyle="--")

    handles.append(mlines.Line2D([], [], color=colors[7], linestyle="--", label=r"R = 0.8"))
    labels.append(r"R = 0.8")
    axes_a[0].legend(handles=handles, labels=labels, loc="lower left", fontsize=9, frameon=True, framealpha=0.9)
    fig.text(0.21, 0.09, r"Worker Dimension ($P_{W_o}$)", ha="center", fontsize=11.5)
    fig.text(0.21, 0.88, r"A) $R$ vs. $P_{W_o}$", ha="center", fontsize=11.5, fontweight="bold")

    # Subplot B: R vs. B_m
    ax1 = fig.add_subplot(outer[1])
    br = bank_data["bank_range"]
    cb_norm = bank_data["theoretical"] / bank_data["crossbar"]
    dp_norm = bank_data["theoretical"] / bank_data["dispatch"]
    speedup_bm1 = float(bank_data["crossbar"][0] / bank_data["dispatch"][0])

    xs = np.linspace(br.min(), br.max(), 300)
    cb_s = make_interp_spline(br, cb_norm, k=2)(xs)
    dp_s = make_interp_spline(br, dp_norm, k=2)(xs)
    inv_cb = interp1d(cb_s, xs, bounds_error=False, fill_value="extrapolate")
    eq1, eq2 = float(inv_cb(dp_norm[0])), float(inv_cb(dp_norm[1]))

    ax1.plot(xs, cb_s, label="Crossbar", color=colors[2])
    ax1.fill_between(xs, cb_s, color=colors[2], alpha=0.15)
    ax1.plot(xs, dp_s, label="Ours", color=colors[3])
    ax1.fill_between(xs, cb_s, dp_s, color=colors[3], alpha=0.15)
    ax1.scatter(br, cb_norm, color=colors[2], zorder=3)
    ax1.scatter(br, dp_norm, color=colors[3], zorder=3)
    ax1.plot([1, eq1], [dp_norm[0], dp_norm[0]], color=colors[7], linestyle="--")
    ax1.plot([eq1, eq1], [dp_norm[0], 0], color=colors[7], linestyle="--")
    ax1.plot([2, eq2], [dp_norm[1], dp_norm[1]], color=colors[7], linestyle="--")
    ax1.plot([eq2, eq2], [dp_norm[1], 0], color=colors[7], linestyle="--")
    ax1.text(eq1 + 0.2, 0.04, f"{eq1:.2f}", color="gray", fontsize=11, fontweight="bold")
    ax1.text(eq2 + 0.2, 0.04, f"{eq2:.2f}", color="gray", fontsize=11, fontweight="bold")
    ax1.set_xlim(1.0, 16.0)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_yticklabels([])
    ax1.set_xlabel(r"Memory Banks ($B_m$)", fontsize=11.5)
    ax1.set_xticks(br[1:-1])
    ax1.set_xticklabels([str(x) if x != 16 else "16|1  " for x in br[1:-1]])
    ax1.legend(loc="center", bbox_to_anchor=(0.175, 0.175), fontsize=9, frameon=True, framealpha=0.9)
    ax1.set_title(r"B) $R$ vs. $B_m$", fontsize=11.5, fontweight="bold")

    # Subplot C: Scalability vs. P_Ts x P_Fx
    ax2 = fig.add_subplot(outer[2])
    pr = scalability_data["parallel_range"]
    cb_p = scalability_data["theoretical_crossbar"] / scalability_data["crossbar"]
    dp_p = scalability_data["theoretical_dispatch"] / scalability_data["dispatch"]
    cb_drop = float((cb_p[0] - cb_p[-1]) * 100.0)
    dp_drop = float((dp_p[0] - dp_p[-1]) * 100.0)

    xs_p = np.linspace(pr.min(), pr.max(), 300)
    cb_ps = make_interp_spline(pr, cb_p, k=2)(xs_p)
    dp_ps = make_interp_spline(pr, dp_p, k=2)(xs_p)
    c_cb, c_dp = colors[4], "#77c0fe"
    ax2.plot(xs_p, cb_ps, label="Crossbar", color=c_cb)
    ax2.fill_between(xs_p, cb_ps, color=c_cb, alpha=0.15)
    ax2.scatter(pr, cb_p, color=c_cb, zorder=3)
    ax2.plot(xs_p, dp_ps, label="Ours", color=c_dp)
    ax2.fill_between(xs_p, cb_ps, dp_ps, color=c_dp, alpha=0.15)
    ax2.scatter(pr, dp_p, color=c_dp, zorder=3)
    ax2.set_xlim(1.0, 128.0)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_yticklabels([])
    ax2.set_xlabel(r"Spatial-Temporal Parallelism ($P_{T_s} \times P_{F_x}$)", fontsize=11.5)
    ax2.legend(loc="lower left", fontsize=9, frameon=True, framealpha=0.9)
    ax2.set_title(r"C) $R$ vs. $P_{T_s} \times P_{F_x}$", fontsize=11.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    print(
        f"Saved Fig. 13 to {output_path} | "
        f"B_m=1 speedup={speedup_bm1:.2f}x (equiv banks={eq1:.2f}), "
        f"scalability drop: Ours={dp_drop:.2f}% vs Crossbar={cb_drop:.2f}%"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce FireFly-T Paper Fig. 13 (Load Balancing & Scalability)")
    parser.add_argument("--simulate", action="store_true", help="Re-run bank & scalability sweeps from scratch")
    parser.add_argument("--sparsity", type=float, default=0.75, help="Input spike sparsity (default: 0.75)")
    parser.add_argument("--output", type=str, default="fig13_load_balancing.pdf", help="Output PDF path")
    args = parser.parse_args()

    bank_d = run_bank_sweep(args.sparsity) if args.simulate else DEFAULT_BANK_DATA
    scal_d = run_parallel_sweep(args.sparsity) if args.simulate else DEFAULT_SCALABILITY_DATA
    plot_load_balancing(DEFAULT_WORKER_CYCLES, bank_d, scal_d, output_path=args.output)
