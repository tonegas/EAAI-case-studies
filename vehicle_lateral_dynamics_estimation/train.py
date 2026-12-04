"""Train one network (MSNN, MLP, GRU or ST+MLP) for one or more seeds and evaluate it on the test windows.

    python train.py msnn --seeds 0                       # nominal MSNN, saved as runs/models/msnn/seed0.npz
    python train.py msnn --tag my_msnn --set msnn.past=5 train_horizon=100
    python train.py mlp --fraction 0.3 --data-ranges 0.995 --tag test_mlp

Each run writes runs/models/<tag>/seed<k>.npz (trained parameters), runs/models/<tag>/settings.yaml (what is needed
to build the model again) and one row of metrics in runs/runs.csv. Without --seeds, the seeds of config.yaml.
"""
import argparse
import os
import time

os.environ.setdefault("KERAS_BACKEND", "jax")
import numpy as np
import pandas as pd
import yaml
from nnodely import set_seed

from models import common, gru, hybrid, mlp, msnn

BUILDERS = {"msnn": msnn.build_step, "mlp": mlp.build_step, "gru": gru.build_step, "hybrid": hybrid.build_step}
MODELS = "runs/models"
RUNS = "runs/runs.csv"


def build(settings, seed):
    """Configuration, step model and training data of a run (the training subset and its ranges depend on the seed
    in the data-efficiency study)."""
    cfg = common.override(common.load_config(), settings.get("set", []))
    name, fraction, q = settings["model"], settings.get("fraction", 1.0), settings.get("data_ranges")
    runs = common.read_runs(cfg["data"]["train"])
    subset, start = common.train_subset(runs, fraction, seed)
    info = common.data_info(cfg)
    if q:  # centres and input scaling from the training subset instead of data_info.csv
        info = common.subset_ranges(info, subset, q)
    step = BUILDERS[name](cfg[name], info, cfg["data"]["dt"])
    return cfg, step, dict(runs=runs, subset=subset, start=start)


def load_trained(tag, seed, models=MODELS):
    """A trained network rolled out over the test horizon, and its configuration."""
    with open(f"{models}/{tag}/settings.yaml") as f:
        settings = yaml.safe_load(f)
    cfg, step, _ = build(settings, seed)
    model = common.load_params(common.rollout(step, cfg), f"{models}/{tag}/seed{seed}.npz")
    return model, cfg, settings


def run(settings, tag, seed, models=MODELS, runs_csv=RUNS, verbose=True):
    """Train, save and evaluate one seed; returns the row of metrics."""
    set_seed(seed)
    cfg, step, data = build(settings, seed)
    name, fraction = settings["model"], settings.get("fraction", 1.0)
    mcfg, H = cfg[name], cfg["horizon"]
    Ht = cfg["train_horizon"] or H  # training horizon; the test always uses `horizon`
    fit_model = common.rollout(step, cfg, Ht)
    train_dl = common.loader(fit_model, data["subset"], Ht, mcfg["loader_step"])
    val_dl = common.loader(fit_model, cfg["data"]["val"], Ht, cfg["val_step"] or mcfg["loader_step"])
    phases = mcfg["phases"]
    if fraction < 1:  # same number of updates as with the full training set
        full = len(common.loader(fit_model, data["runs"], Ht, mcfg["loader_step"]))
        scale = int(np.ceil(full / cfg["batch_size"])) / int(np.ceil(len(train_dl) / cfg["batch_size"]))
        phases = [dict(ph, epochs=int(round(ph["epochs"] * scale))) for ph in phases]

    t0 = time.time()
    hist = common.train(fit_model, phases, cfg, train_dl, val_dl, verbose=verbose)
    train_s = time.time() - t0
    model = fit_model if Ht == H else common.rollout(step, cfg)  # shares the trained weights
    common.save_params(model, f"{models}/{tag}/seed{seed}.npz")
    with open(f"{models}/{tag}/settings.yaml", "w") as f:
        yaml.safe_dump(settings, f, sort_keys=False)

    m = common.metrics(*common.predict(model, common.test_loader(model, cfg, mcfg["past"])))
    row = dict(tag=tag, model=name, seed=seed, **m, n_params=common.n_params(model), train_s=round(train_s, 1),
               epochs=sum(h["epochs"] for h in hist), fraction=fraction,
               train_rows=sum(map(len, data["subset"])), train_start=data["start"])
    if runs_csv:
        pd.DataFrame([row]).to_csv(runs_csv, mode="a", index=False, header=not os.path.exists(runs_csv))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=BUILDERS)
    ap.add_argument("--seeds", type=int, nargs="+", help="default: the seeds of config.yaml")
    ap.add_argument("--tag", help="name of the run (default: the model name)")
    ap.add_argument("--set", nargs="+", default=[], help="config overrides, e.g. msnn.past=5 train_horizon=100")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the training rows (contiguous window)")
    ap.add_argument("--data-ranges", type=float, metavar="Q", help="ranges from the training subset, quantile Q")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    settings = {"model": args.model, "set": args.set, "fraction": args.fraction, "data_ranges": args.data_ranges}
    seeds = args.seeds if args.seeds is not None else common.load_config()["seeds"]
    for seed in seeds:
        r = run(settings, args.tag or args.model, seed, verbose=not args.quiet)
        print(f"{r['tag']} seed {seed}: {r['n_params']} parameters, yaw rate {r['rmse_yaw_rate']:.3f} deg/s, "
              f"yaw angle {r['rmse_yaw_angle']:.3f} deg, Total {r['total']:.3f}", flush=True)


if __name__ == "__main__":
    main()
