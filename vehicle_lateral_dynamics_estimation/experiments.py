"""Every run of the Ferrari 250 LM case study, grouped by study. Runs the ones without results.

    python experiments.py --list                 # the studies and their runs
    python experiments.py main                   # main comparison: networks (10 seeds) and single-track models
    python experiments.py ablation sensitivity   # several studies
    python experiments.py all
    python experiments.py main --force           # train again also the runs that have results

Studies: main, ablation, sensitivity, handling, data_efficiency (see STUDIES below). A run is skipped when its
trained model (runs/models/<tag>/seed<k>.npz or runs/single_track/<tag>/seed<k>.json) exists.
"""
import argparse
import os

SEEDS10 = list(range(10))
SEEDS5 = list(range(5))
FRACTIONS = [0.05, 0.1, 0.125, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]


def net(model, label, *sets, seeds=SEEDS10, **kw):
    return dict(kind="network", model=model, label=label, set=list(sets), seeds=seeds, **kw)


def single_track(variant, label, optimizer="BFGS", starts=5, physical=False, seeds=(0,), **kw):
    return dict(kind="single_track", variant=variant, label=label, optimizer=optimizer, starts=starts,
                physical=physical, seeds=list(seeds), **kw)


# tag -> run. Networks: model and config.yaml overrides; nominal settings in config.yaml (MSNN with 3 steering centres)
STUDIES = {
    "main": {
        "st_linear": single_track("linear", "ST linear, Izz identified", optimizer="Powell", starts=1),
        "st_linear_izz": single_track("linear_izz", "ST linear, Izz = m Lf Lr"),
        "st_fiala_izz": single_track("fiala_izz", "ST Fiala tires, Izz = m Lf Lr"),
        "st_mlp": net("hybrid", "ST+MLP"),
        "mlp": net("mlp", "MLP"),
        "gru": net("gru", "GRU"),
        "msnn": net("msnn", "MSNN"),
    },
    "ablation": {
        "abl_no_scheduling": net("msnn", "no scheduling (one local model)",
                                 "msnn.centres.delta=1", "msnn.centres.vx=1", "msnn.centres.ax=1"),
        "abl_sched_delta": net("msnn", "scheduling on delta only", "msnn.centres.vx=1", "msnn.centres.ax=1"),
        "abl_sched_delta_vx": net("msnn", "scheduling on delta and vx", "msnn.centres.ax=1"),
        "abl_no_fir": net("msnn", "no FIR filters", "msnn.fir=false", "msnn.past=1"),
        "abl_residual_mlp": net("msnn", "with residual MLP (8 units)", "msnn.residual=8"),
    },
    "sensitivity": {
        "sens_past_2": net("msnn", "P = 2", "msnn.past=2", seeds=SEEDS5),
        "sens_past_5": net("msnn", "P = 5", "msnn.past=5", seeds=SEEDS5),
        "sens_past_15": net("msnn", "P = 15", "msnn.past=15", seeds=SEEDS5),
        "sens_past_20": net("msnn", "P = 20", "msnn.past=20", seeds=SEEDS5),
        "sens_delta_2": net("msnn", "2 steering centres", "msnn.centres.delta=2"),
        "sens_delta_4": net("msnn", "4 steering centres", "msnn.centres.delta=4"),
        "sens_delta_5": net("msnn", "5 steering centres", "msnn.centres.delta=5"),
        "sens_vx_3": net("msnn", "3 speed centres", "msnn.centres.vx=3", seeds=SEEDS5),
        "sens_vx_4": net("msnn", "4 speed centres", "msnn.centres.vx=4", seeds=SEEDS5),
        "sens_ax_3": net("msnn", "3 acceleration centres", "msnn.centres.ax=3", seeds=SEEDS5),
        "sens_quantile": net("msnn", "quantile placement", "msnn.placement=quantile", seeds=SEEDS5),
        "sens_fir_zeros": net("msnn", "FIR initialization: zeros", "msnn.fir_init=zeros", seeds=SEEDS5),
        "sens_fir_random": net("msnn", "FIR initialization: random", "msnn.fir_init=random", seeds=SEEDS5),
        "sens_horizon_100": net("msnn", "training horizon 5 s", "train_horizon=100", seeds=SEEDS5),
        "sens_horizon_250": net("msnn", "training horizon 12.5 s", "train_horizon=250", seeds=SEEDS5),
        "sens_one_step": net("msnn", "one-step training", "train_horizon=1"),
        "sens_delta_5_euler": net("msnn", "5 steering centres, Euler integration", "msnn.centres.delta=5",
                                  "msnn.method=euler", seeds=SEEDS5, compare="sens_delta_5"),
    },
    "handling": {
        "msnn_symmetric": net("msnn", "odd in the steering, with offsets delta0 and b",
                              "msnn.symmetric=true", "msnn.centres.delta=2"),
        "msnn_symmetric_no_offsets": net("msnn", "odd in the steering, no offsets", "msnn.symmetric=true",
                                         "msnn.centres.delta=2", "msnn.symmetric_offsets=false"),
        "st_fiala_izz_physical": single_track("fiala_izz", "ST Fiala, Izz = m Lf Lr, h bounded",
                                              optimizer="L-BFGS-B", physical=True),
        "st_fiala_physical": single_track("fiala", "ST Fiala, Izz identified, h bounded",
                                          optimizer="L-BFGS-B", physical=True),
    },
    # Training subsets: a contiguous share of the training rows drawn by the seed (the same window for every model);
    # centres and input scaling from the subset; validation windows every 50 samples
    "data_efficiency": {
        **{f"eff_{m}_f{f:g}": net(m, f"{label}, {f:.1%} of the data", "val_step=50", fraction=f, data_ranges=0.995)
           for m, label in (("msnn", "MSNN"), ("mlp", "MLP"), ("gru", "GRU")) for f in FRACTIONS},
        **{f"eff_st_fiala_izz_f{f:g}": single_track("fiala_izz", f"ST Fiala, {f:.1%} of the data", fraction=f,
                                                    seeds=SEEDS10 if f < 1 else (0,))
           for f in FRACTIONS},
    },
}
RUNS = {tag: r for study in STUDIES.values() for tag, r in study.items()}


def done(tag, r, seed):
    if r["kind"] == "network":
        return os.path.exists(f"runs/models/{tag}/seed{seed}.npz")
    return os.path.exists(f"runs/single_track/{tag}/seed{seed}.json")


def execute(tag, r, seed):
    if r["kind"] == "network":
        import train
        settings = {"model": r["model"], "set": r["set"], "fraction": r.get("fraction", 1.0),
                    "data_ranges": r.get("data_ranges")}
        row = train.run(settings, tag, seed, verbose=False)
    else:
        import fit_single_track
        row, _ = fit_single_track.run(r["variant"], tag, r["optimizer"], r["starts"], r["physical"],
                                      r.get("fraction", 1.0), seed)
    print(f"{tag} seed {seed}: Total {row['total']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("studies", nargs="*", help=f"{', '.join(STUDIES)} or all")
    ap.add_argument("--list", action="store_true", help="print the runs and whether they have results")
    ap.add_argument("--force", action="store_true", help="run also the runs that have results")
    args = ap.parse_args()
    if not args.studies and not args.list:
        ap.error("name the studies to run (or all), or use --list")
    studies = list(STUDIES) if "all" in args.studies or not args.studies else args.studies
    for s in studies:
        if s not in STUDIES:
            ap.error(f"unknown study '{s}'")

    for s in studies:
        print(f"== {s}")
        for tag, r in STUDIES[s].items():
            todo = [k for k in r["seeds"] if args.force or not done(tag, r, k)]
            if args.list:
                print(f"  {tag:28s} {r['label']:45s} seeds {len(r['seeds']) - len(todo)}/{len(r['seeds'])} done")
                continue
            for seed in todo:
                execute(tag, r, seed)


if __name__ == "__main__":
    main()
