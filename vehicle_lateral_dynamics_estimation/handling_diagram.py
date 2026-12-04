"""Steady-state handling of the trained MSNN, compared with the measured quasi-steady states.

    python handling_diagram.py               # nominal MSNN (tag msnn), seeds 0-9
    python handling_diagram.py --tag sens_delta_5 --seeds 0

The yaw rate is the steady state of the model with the inputs held constant over the whole window. Prints:
  - RMSE of the handling diagram on the quasi-steady samples of the test run (seed 0);
  - understeer gradient Kus: least-squares fit of the linear single-track gain vx / ((L + Kus vx^2) tau) to the
    small-signal gain of the model (handwheel +-5 deg) for vx = 12.5-45 m/s, at ax = 0, -5 and 5 m/s^2, mean and
    spread over the seeds;
  - Kus of the linear single-track model, the parameters of the Fiala fits;
  - steering offset delta0 and yaw-rate bias b of the odd-symmetric MSNN (tag msnn_symmetric).
Writes runs/handling/curves_<tag>.csv (model curves, seed 0) and runs/handling/measured_medians.csv, used by
paper/plot_paper.py.
"""
import argparse
import glob
import json
import os

os.environ.setdefault("KERAS_BACKEND", "jax")
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from train import load_trained

DT, OUT = 0.05, "runs/handling"
VEH = pd.read_csv("parameters/params.csv").iloc[0]
L, TAU = VEH["Lf"] + VEH["Lr"], VEH["steer_tau"]
VB = [(10, 18), (18, 24), (24, 30), (30, 52)]                        # speed bands [m/s]
AB = [("brake", -9, -1), ("coast", -1, 1), ("trac", 1, 6)]          # ax classes [m/s^2]
DELTA = np.r_[np.linspace(1, 20, 20), np.linspace(22, 160, 70)]      # handwheel [deg], positive side
VX_KUS = np.arange(12.5, 45.01, 2.5)  # speeds of the Kus fit [m/s]; above 45 m/s the data hold only small steering


def steady_samples(split):
    """Quasi-steady samples: slow yaw rate and steering, steering above 5 deg."""
    rows = []
    for f in sorted(glob.glob(f"telemetries/{split}/*.csv")):
        d = pd.read_csv(f)
        ok = ((np.abs(np.gradient(d.yawRate, DT)) < 2) & (np.abs(np.gradient(d.handwheelAngle, DT)) < 10)
              & (d.handwheelAngle.abs() > 5))
        rows.append(d[ok])
    return pd.concat(rows, ignore_index=True)


def measured():
    """Quasi-steady samples of every run, folded to positive steering: lateral acceleration and understeer angle."""
    q = pd.concat([steady_samples(s) for s in ("training", "validation", "test", "extra")], ignore_index=True)
    s = np.sign(q.handwheelAngle)
    q["ay"] = q.ayCG * s
    q["hd"] = (q.handwheelAngle / TAU - L * q.yawRate / q.vxCG) * s
    return q[q.ay > 0.3]


def medians(q):
    """Median and quartiles of the measured understeer angle per 1 m/s^2 bin of ay, speed band and ax class."""
    rows = []
    for lo, hi in VB:
        for cls, a0, a1 in AB:
            g = q[(q.vxCG >= lo) & (q.vxCG < hi) & (q.axCG > a0) & (q.axCG <= a1)]
            for b0 in np.arange(0, 12):
                h = g[(g.ay > b0) & (g.ay <= b0 + 1)]
                if len(h) >= 8:
                    rows.append(dict(band=f"{lo}-{hi}", cls=cls, ay=b0 + 0.5, hd=float(h.hd.median()),
                                     q25=float(h.hd.quantile(0.25)), q75=float(h.hd.quantile(0.75)), n=len(h)))
    return pd.DataFrame(rows)


class Steady:
    """Steady-state yaw rate of a trained network: inputs constant over the whole rollout, last step."""

    def __init__(self, tag, seed):
        self.m, _, _ = load_trained(tag, seed)
        self.shapes = {n.name: (n.seq[0] if n.seq else 1, n.past + n.future if n.tw is not None else 1)
                       for n in self.m.inputs if not (n.seq and n.seq[0] is None)}  # targets are not needed

    def __call__(self, d, v, a, chunk=512):
        out = []
        for i in range(0, len(d), chunk):
            u = {"handwheelAngle": d[i:i + chunk], "vxCG": v[i:i + chunk], "axCG": a[i:i + chunk]}
            n = len(u["vxCG"])
            feed = {}
            for name, (H, T) in self.shapes.items():
                if name in u:
                    x = np.asarray(u[name], np.float32)
                    feed[name] = np.broadcast_to(x[:, None, None, None], (n, H, T, 1)).copy()
                else:  # initial states: zero
                    feed[name] = np.zeros((n, H, T, 1), np.float32)
            out.append(np.asarray(self.m(feed)["yaw_rate"]).reshape(n, -1)[:, -1])
        return np.concatenate(out)


def curves(model, q):
    """Model handling curves at the median vx and ax of each speed band and ax class of the measured samples."""
    rows = []
    for lo, hi in VB:
        for cls, a0, a1 in AB:
            g = q[(q.vxCG >= lo) & (q.vxCG < hi) & (q.axCG > a0) & (q.axCG <= a1)]
            if len(g) < 30:
                continue
            vx, ax = float(g.vxCG.median()), float(g.axCG.median())
            r = model(DELTA, np.full(len(DELTA), vx), np.full(len(DELTA), ax))
            rows.append(pd.DataFrame(dict(band=f"{lo}-{hi}", cls=cls, vx=vx, ax=ax, delta_hw=DELTA, yaw_rate=r,
                                          ay=vx * np.deg2rad(r), hd=DELTA / TAU - L * r / vx,
                                          in_data=DELTA <= float(g.handwheelAngle.abs().quantile(0.99)))))
    return pd.concat(rows, ignore_index=True)


def hd_rmse(model, test):
    """RMSE [deg] of the understeer angle of the model on the quasi-steady test samples (their own inputs)."""
    r = model(test.handwheelAngle.values, test.vxCG.values, test.axCG.values)
    e = L * (test.yawRate.values - r) / test.vxCG.values
    return float(np.sqrt(np.mean(e ** 2)))


def kus(model, ax, d=5.0):
    """Understeer gradient [rad s^2/m] that fits the linear single-track gain to the small-signal gain of the model
    (yaw rate per deg of handwheel, from +-d deg) over VX_KUS."""
    n = len(VX_KUS)
    gain = (model(np.full(n, d), VX_KUS, np.full(n, ax)) - model(np.full(n, -d), VX_KUS, np.full(n, ax))) / (2 * d)
    (k,), _ = curve_fit(lambda v, k: v / (k * v ** 2 + L) / TAU, VX_KUS, gain, p0=(3e-3,))
    return float(k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="msnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    q, test = measured(), steady_samples("test")
    medians(q).to_csv(f"{OUT}/measured_medians.csv", index=False)
    rows = []
    for seed in args.seeds:
        m = Steady(args.tag, seed)
        if seed == args.seeds[0]:
            curves(m, q).to_csv(f"{OUT}/curves_{args.tag}.csv", index=False)
            print(f"{args.tag} seed {seed}: handling-diagram RMSE on the quasi-steady test samples "
                  f"{hd_rmse(m, test):.3f} deg")
        rows.append({name: kus(m, ax) for name, ax in (("coast", 0.0), ("brake", -5.0), ("trac", 5.0))})
    k = pd.DataFrame(rows) * 1e3
    print(f"Kus [1e-3 rad s^2/m], {len(k)} seeds, mean +- std (std / mean):")
    for c, label in (("coast", "ax = 0"), ("brake", "ax = -5 m/s^2"), ("trac", "ax = +5 m/s^2")):
        print(f"  {label:14s} {k[c].mean():.2f} +- {k[c].std():.2f} ({k[c].std() / k[c].mean():.1%})")

    # Single-track references
    st = "runs/single_track"
    if os.path.exists(f"{st}/st_linear_izz/seed0.json"):
        p = json.load(open(f"{st}/st_linear_izz/seed0.json"))["params"]
        k_st = VEH["mass"] / L * (VEH["Lr"] / p["Caf"] - VEH["Lf"] / p["Car"])
        print(f"ST linear (Izz = m Lf Lr): Kus {k_st * 1e3:.2f}e-3 rad s^2/m")
    for tag in ("st_fiala_izz", "st_fiala_izz_physical", "st_fiala_physical"):
        if os.path.exists(f"{st}/{tag}/seed0.json"):
            p = json.load(open(f"{st}/{tag}/seed0.json"))["params"]
            extra = f", Izz = {p['Izz'] / (VEH['mass'] * VEH['Lf'] * VEH['Lr']):.1f} m Lf Lr" if "Izz" in p else ""
            print(f"{tag}: " + ", ".join(f"{n} {v:.3g}" for n, v in p.items() if n != "Izz") + extra)

    # Offsets of the odd-symmetric MSNN
    files = sorted(glob.glob("runs/models/msnn_symmetric/seed*.npz"))
    if files:
        off = pd.DataFrame([{n: float(np.load(f)[n].ravel()[0]) for n in ("delta0", "bias")} for f in files])
        print(f"Odd-symmetric MSNN, {len(off)} seeds: delta0 = {off.delta0.mean():.3f} +- {off.delta0.std():.3f} deg, "
              f"b = {off.bias.mean():.3f} +- {off.bias.std():.3f} deg/s")


if __name__ == "__main__":
    main()
