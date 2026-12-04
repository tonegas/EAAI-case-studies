"""Evaluate trained models on the test windows, without training: recomputes the metrics of runs/runs.csv from the
models in runs/models/ and runs/single_track/.

    python evaluate.py msnn                 # every seed of one run
    python evaluate.py msnn mlp --seeds 0 1
    python evaluate.py main                 # every run of a study (see experiments.py)
"""
import argparse
import glob
import os

os.environ.setdefault("KERAS_BACKEND", "jax")
import pandas as pd

import fit_single_track
from experiments import RUNS, STUDIES
from models import common
from models import single_track as st
from train import load_trained


def seeds_of(tag):
    files = glob.glob(f"runs/models/{tag}/seed*.npz") + glob.glob(f"runs/single_track/{tag}/seed*.json")
    return sorted(int(os.path.basename(f)[4:].split(".")[0]) for f in files)


def evaluate(tag, seed):
    if os.path.exists(f"runs/single_track/{tag}/seed{seed}.json"):
        veh, _, test = fit_single_track.data()
        variant, P = fit_single_track.load_fitted(tag, seed)
        return st.evaluate(st.test_windows(test), veh, P, variant)
    model, cfg, settings = load_trained(tag, seed)
    return common.metrics(*common.predict(model, common.test_loader(model, cfg, cfg[settings["model"]]["past"])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run tags or study names")
    ap.add_argument("--seeds", type=int, nargs="+")
    args = ap.parse_args()
    tags = [t for r in args.runs for t in (STUDIES[r] if r in STUDIES else [r])]
    rows = []
    for tag in tags:
        for seed in args.seeds or seeds_of(tag):
            m = evaluate(tag, seed)
            rows.append(dict(tag=tag, seed=seed, **m))
            print(f"{tag} seed {seed}: yaw rate {m['rmse_yaw_rate']:.3f} deg/s, yaw angle {m['rmse_yaw_angle']:.3f} deg, "
                  f"Total {m['total']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    print("\nmean +- std [best] over the seeds:")
    for tag, g in res.groupby("tag", sort=False):
        label = RUNS[tag]["label"] if tag in RUNS else tag
        print(f"  {label:45s} Total {g.total.mean():.2f} +- {g.total.std() if len(g) > 1 else 0:.2f} "
              f"[{g.total.min():.2f}]  ({len(g)} seeds)")


if __name__ == "__main__":
    main()
