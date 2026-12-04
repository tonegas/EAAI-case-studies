"""Identify a single-track model on the training runs and evaluate it on the test windows.

    python fit_single_track.py fiala_izz --starts 5                      # -> runs/single_track/st_fiala_izz/seed0.json
    python fit_single_track.py linear --optimizer Powell --tag st_linear
    python fit_single_track.py fiala_izz --starts 5 --optimizer L-BFGS-B --physical --tag st_fiala_izz_physical
    python fit_single_track.py fiala_izz --starts 5 --fraction 0.3 --seed 2 --tag test_fiala

Variants: linear, linear_izz, fiala, fiala_izz (models/single_track.py). --physical bounds the height of the centre
of gravity to its plausible range. --fraction and --seed select a contiguous share of the training rows, as for the
networks. The identified parameters go to runs/single_track/<tag>/seed<k>.json, the metrics to runs/runs.csv.
"""
import argparse
import json
import os
import time

import pandas as pd

from models import common
from models import single_track as st

OUT = "runs/single_track"
RUNS = "runs/runs.csv"


def data():
    veh = pd.read_csv("parameters/params.csv").iloc[0]
    train = [st.load(f"telemetries/training/telemetry_train_{i}.csv") for i in (0, 1)]
    test = st.load("telemetries/test/telemetry_test_0.csv")
    return veh, train, test


def load_fitted(tag, seed=0):
    """Variant and identified parameters of a fit."""
    with open(f"{OUT}/{tag}/seed{seed}.json") as f:
        r = json.load(f)
    return r["variant"], [r["params"][n] for n in st.VARIANTS[r["variant"]][0]]


def run(variant, tag, optimizer="BFGS", starts=1, physical=False, fraction=1.0, seed=0, runs_csv=RUNS):
    veh, train, test = data()
    subset, start = common.train_subset(train, fraction, seed)
    t0 = time.time()
    res, P = st.fit(st.train_windows(subset), veh, variant, optimizer, starts, physical)
    train_s = time.time() - t0
    names = st.VARIANTS[variant][0]
    os.makedirs(f"{OUT}/{tag}", exist_ok=True)
    with open(f"{OUT}/{tag}/seed{seed}.json", "w") as f:
        json.dump({"variant": variant, "params": dict(zip(names, map(float, P))), "optimizer": optimizer,
                   "starts": starts, "physical": physical, "fraction": fraction, "train_loss": float(res.fun),
                   "converged": bool(res.success), "message": str(res.message)}, f, indent=1)
    m = st.evaluate(st.test_windows(test), veh, P, variant)
    row = dict(tag=tag, model="single_track", seed=seed, **m, n_params=len(P), train_s=round(train_s, 1),
               fraction=fraction, train_rows=sum(map(len, subset)), train_start=start)
    if runs_csv:
        pd.DataFrame([row]).to_csv(runs_csv, mode="a", index=False, header=not os.path.exists(runs_csv))
    return row, dict(zip(names, P))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variant", choices=st.VARIANTS)
    ap.add_argument("--tag", help="name of the run (default: st_<variant>)")
    ap.add_argument("--optimizer", default="BFGS", help="BFGS, Powell or L-BFGS-B (scipy.optimize.minimize)")
    ap.add_argument("--starts", type=int, default=1, help="starting points; the best training loss is kept")
    ap.add_argument("--physical", action="store_true", help="bound h to its plausible range")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0, help="selects the training window when --fraction < 1")
    args = ap.parse_args()
    row, P = run(args.variant, args.tag or f"st_{args.variant}", args.optimizer, args.starts, args.physical,
                 args.fraction, args.seed)
    print({k: round(v, 3) for k, v in P.items()})
    print(f"{row['tag']}: yaw rate {row['rmse_yaw_rate']:.3f} deg/s, yaw angle {row['rmse_yaw_angle']:.3f} deg, "
          f"Total {row['total']:.3f}")


if __name__ == "__main__":
    main()
