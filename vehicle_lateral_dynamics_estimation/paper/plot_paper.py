"""The Ferrari 250 LM figures of the paper, into paper/figs/. Run from the case-study folder:

    python paper/plot_paper.py                  # all figures
    python paper/plot_paper.py results hd       # some of them: results, hd, data_efficiency

  vehicle_results.pdf          yaw angle and yaw rate of MSNN, MLP and ST Fiala over one 25 s test window
  vehicle_hd.pdf               handling diagram of the MSNN against the measured quasi-steady states
                               (needs runs/handling/, written by handling_diagram.py)
  vehicle_data_efficiency.pdf  mean R2 against the share of training data (MSNN, MLP, ST Fiala)
Style: paper template utils_matplot.py (LaTeX fonts, nnodely colour cycle).
"""
import os
import sys

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
os.environ.setdefault("KERAS_BACKEND", "jax")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import utils_matplot as utils

OUT = "paper/figs"
C = utils.NN_CYCLE_DEEP  # 0 blue: MSNN, 1 green: MLP, 2 yellow: ST Fiala


def style():
    plt.style.use(utils.get_style())
    plt.rcParams.update(utils.get_tex_fonts())
    plt.rcParams.update(utils.get_palette(use_deep_cycle=True))
    plt.rcParams.update(utils.get_plot_params())


def results(window=5, seeds={"MSNN": ("msnn", 0), "MLP": ("mlp", 6)}):
    """Window 5 of the test run; one seed per network (close to the mean Total of its 10 seeds)."""
    from models import common
    from models import single_track as st
    from train import load_trained
    import fit_single_track

    pred = {}
    for label, (tag, seed) in seeds.items():
        model, cfg, settings = load_trained(tag, seed)
        past = cfg[settings["model"]]["past"]
        df = common.test_data(cfg, past)
        first = window * cfg["horizon"]
        dl = common.test_loader(model, cfg, past, df.iloc[first:first + (past - 1) + cfg["horizon"] + 1])
        p, meas = common.predict(model, dl)
        pred[label] = (p["yaw_rate"][0], p["yaw_angle"][0])
    veh, _, test = fit_single_track.data()
    variant, P = fit_single_track.load_fitted("st_fiala_izz")
    p = st.predict([st.test_windows(test)[window]], veh, P, variant)
    pred["ST Fiala"] = (p["yaw_rate"][0], p["yaw_angle"][0])
    yaw0 = meas["yaw0"][0]
    t = np.arange(1, len(meas["yaw_rate"][0]) + 1) * 0.05

    fig, ax = plt.subplots(2, 1, figsize=utils.set_size(1, (2, 1)), sharex=True)
    for a, k in zip(ax, (1, 0)):
        ref = yaw0 if k == 1 else 0.0
        a.plot(t, (meas["yaw_angle"] if k == 1 else meas["yaw_rate"])[0] - ref, "-", color="k", lw=0.8, zorder=2,
               label="Ground truth (measured)")
        for i, (label, y) in enumerate(pred.items()):
            a.plot(t, y[k] - ref, "-", color=C[i], lw=1.2, alpha=0.7, zorder=5 - i, label=label)
    h, lab = ax[0].get_legend_handles_labels()
    ax[1].set_xlim(0, 25)
    ax[1].set_xticks([0, 5, 10, 15, 20, 25])
    ax[1].set_xlabel("Time (s)")
    ax[0].set_ylabel(r"$\psi-\psi_0$ (deg)")
    ax[1].set_ylabel(r"$\Omega$ (deg/s)")
    fig.align_ylabels(ax)
    fig.tight_layout()
    leg = fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(lab), frameon=False)
    for hl in leg.legend_handles:
        hl.set_linewidth(1.5)
    save(fig, "vehicle_results")


def hd(tag="msnn"):
    """Handling diagram per speed band: model curves (solid inside the data, dashed outside), measured medians and
    interquartile ranges per class of longitudinal acceleration."""
    curves = pd.read_csv(f"runs/handling/curves_{tag}.csv")
    med = pd.read_csv("runs/handling/measured_medians.csv")
    bands = list(dict.fromkeys(curves.band))
    col = {"brake": C[0], "coast": C[1], "trac": C[2]}
    name = {"brake": r"braking ($a_x<-1$ m/s$^2$)", "coast": r"$|a_x|\leq 1$ m/s$^2$",
            "trac": r"traction ($a_x>1$ m/s$^2$)"}
    fig, axs = plt.subplots(1, 4, figsize=(utils.pt_to_inch(468.33), 2.3), sharey=True)
    for ax, b in zip(axs, bands):
        ax.set_axisbelow(True)
        for cls in ("brake", "coast", "trac"):
            m = med[(med.band == b) & (med.cls == cls)]
            ax.errorbar(m.ay, m.hd, yerr=[m.hd - m.q25, m.q75 - m.hd], fmt="o", ms=2.5, color=col[cls], alpha=0.5,
                        elinewidth=0.6)
            c = curves[(curves.band == b) & (curves.cls == cls)]
            if len(c):
                ax.plot(c.ay.where(c.in_data), c.hd.where(c.in_data), color=col[cls], lw=1.2, label=name[cls])
                ext = ~c.in_data | c.in_data.shift(-1, fill_value=False)
                ax.plot(c.ay.where(ext), c.hd.where(ext), color=col[cls], lw=0.7, ls="--")
        lo, hi = b.split("-")
        ax.set_title(rf"$v_x$ = {lo}--{hi} m/s")
        ax.set_xlim(0, 12)
        ax.set_ylim(-0.5, 4.6)
        ax.set_xlabel(r"$a_y$ (m/s$^2$)")
    axs[0].set_ylabel(r"$\delta_{hw}/\tau - L\,\Omega/v_x$ (deg)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "vehicle_hd")


def data_efficiency():
    """Mean R2 (yaw rate, yaw angle) over 10 seeds, +-1 std; diverged fits (Total >= 20) left out."""
    from experiments import FRACTIONS
    from summarize import DIVERGED
    runs = pd.read_csv("runs/runs.csv")
    fig, ax = plt.subplots(figsize=(utils.pt_to_inch(336), utils.pt_to_inch(210.9)))
    for prefix, label, c, ls, z in (("eff_msnn", "MSNN", C[0], "-", 4), ("eff_mlp", "MLP", C[1], "-", 3),
                                    ("eff_st_fiala_izz", "ST Fiala", C[2], "--", 2)):
        rows = []
        for f in FRACTIONS:
            g = runs[(runs.tag == f"{prefix}_f{f:g}") & (runs.total < DIVERGED)]
            if len(g):
                rows.append((100 * f, g.r2_mean.mean(), g.r2_mean.std() if len(g) > 1 else 0.0))
        x, m, s = map(np.array, zip(*rows))
        ax.fill_between(x, m - s, m + s, color=c, alpha=0.2, lw=0, zorder=z - 1)
        ax.plot(x, m, ls, marker="*", lw=1, color=c, label=label, zorder=z)
    ax.set_xlim(0, 102)
    ax.set_ylim(0.86, 1.0)
    ax.set_xlabel(r"Training dataset (\%)")
    ax.set_ylabel(r"R$^2$ Score")
    ax.legend(loc="lower right")
    save(fig, "vehicle_data_efficiency")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("->", f"{OUT}/{name}.pdf")


FIGURES = {"results": results, "hd": hd, "data_efficiency": data_efficiency}

if __name__ == "__main__":
    style()
    for key in sys.argv[1:] or FIGURES:
        FIGURES[key]()
