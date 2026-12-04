"""Tables of the studies from the metrics in runs/runs.csv: mean +- std over the seeds and best seed.

    python summarize.py                    # every study
    python summarize.py main sensitivity
    python summarize.py --runs other.csv main

Errors: RMSE of the yaw angle (deg) and of the yaw rate (deg/s) and Total = RMSE(yaw rate) + 0.1 RMSE(yaw angle),
over the 16 test windows of 25 s. Data efficiency: mean R2 of yaw rate and yaw angle; fits with Total >= 20
(diverged) are counted and left out of mean and std.
"""
import argparse

import pandas as pd

from experiments import FRACTIONS, RUNS, STUDIES

DIVERGED = 20.0


def fmt(x, digits=2):
    if len(x) == 1:
        return f"{x.iloc[0]:.{digits}f}"
    return f"{x.mean():.{digits}f} +- {x.std():.{digits}f} [{x.min():.{digits}f}]"


def errors_table(runs, tags, nominal=None):
    rows = []
    for tag in ([nominal] if nominal else []) + list(tags):
        g = runs[runs.tag == tag]
        if not len(g):
            continue
        label = "MSNN (nominal)" if tag == nominal else RUNS_LABEL[tag]
        rows.append({"run": tag, "model": label, "params": int(g.n_params.iloc[0]), "seeds": len(g),
                     "yaw angle": fmt(g.rmse_yaw_angle), "yaw rate": fmt(g.rmse_yaw_rate), "Total": fmt(g.total)})
        ref = RUNS.get(tag, {}).get("compare")
        if ref:  # the reference run on the same seeds
            g = runs[(runs.tag == ref) & runs.seed.isin(g.seed)]
            rows.append({"run": ref, "model": f"  reference: {RUNS_LABEL[ref]}, same seeds",
                         "params": int(g.n_params.iloc[0]), "seeds": len(g), "yaw angle": fmt(g.rmse_yaw_angle),
                         "yaw rate": fmt(g.rmse_yaw_rate), "Total": fmt(g.total)})
    return pd.DataFrame(rows)


def efficiency_table(runs):
    rows = []
    for model, prefix in (("MSNN", "eff_msnn"), ("MLP", "eff_mlp"), ("GRU", "eff_gru"), ("ST Fiala", "eff_st_fiala_izz")):
        for f in FRACTIONS:
            g = runs[runs.tag == f"{prefix}_f{f:g}"]
            if not len(g):
                continue
            ok = g[g.total < DIVERGED]
            r2 = f"{ok.r2_mean.mean():.4f}" + (f" +- {ok.r2_mean.std():.4f}" if len(ok) > 1 else "")
            rows.append({"model": model, "fraction": f"{f:.1%}", "seeds": len(g), "diverged": len(g) - len(ok),
                         "R2 mean": r2, "Total": fmt(ok.total)})
    return pd.DataFrame(rows)


RUNS_LABEL = {tag: r["label"] for study in STUDIES.values() for tag, r in study.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("studies", nargs="*", default=list(STUDIES))
    ap.add_argument("--runs", default="runs/runs.csv")
    args = ap.parse_args()
    runs = pd.read_csv(args.runs)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    for s in args.studies:
        print(f"\n== {s}")
        if s == "data_efficiency":
            t = efficiency_table(runs)
        else:
            t = errors_table(runs, STUDIES[s], nominal="msnn" if s in ("ablation", "sensitivity", "handling") else None)
        print(t.to_string(index=False) if len(t) else "no results")


if __name__ == "__main__":
    main()
