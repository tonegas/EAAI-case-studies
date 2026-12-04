"""MSNN of the Ferrari 250 LM: FIR filters of the inputs, fuzzy activations on the current inputs, local affine
models of the yaw rate, trapezoidal integration of the yaw angle. With the nominal settings of config.yaml it is the
model of the paper (78 parameters); the other settings are the variants of the ablation and sensitivity study."""
import glob

import numpy as np
import pandas as pd
from nnodely import Fir, Fuzzify, Input, LocalModel, Modely, Output, Parameter, ReLU, Select, TimeSelect, Triangular

from models.common import fir_values, integrate, residual_mlp, step_inputs

COLUMN = {"delta": "handwheelAngle", "vx": "vxCG", "ax": "axCG"}


def centres(cfg, info):
    """Centres of the activations: uniform over the data ranges (symmetric in delta and ax); one centre = no
    scheduling on that variable; placement 'quantile' keeps the outer centres and puts the inner ones at quantiles of
    the training data."""
    n = cfg["centres"]
    ax = min(-info["ax_min"], info["ax_max"])
    span = {"delta": (-info["delta_max"], info["delta_max"]), "vx": (info["vx_min"], info["vx_max"]), "ax": (-ax, ax)}
    out = {}
    for k, (lo, hi) in span.items():
        if n[k] == 1:
            out[k] = [0.5 * (lo + hi)]
        elif cfg["placement"] == "quantile":
            x = pd.concat(pd.read_csv(f) for f in sorted(glob.glob("telemetries/training/*.csv")))[COLUMN[k]]
            inner = np.quantile(x[(x > lo) & (x < hi)], np.linspace(0, 1, n[k])[1:-1])
            out[k] = [float(lo), *inner.tolist(), float(hi)]
        else:
            out[k] = np.linspace(lo, hi, n[k]).tolist()
    return out


def build_step(cfg, info, dt):
    """One prediction step: yaw rate from the input histories, yaw angle by integration."""
    P = cfg["past"]
    steer, vx, ax = step_inputs(P)
    c = centres(cfg, info)
    if cfg["symmetric"]:
        return build_symmetric(cfg, info, dt, steer, vx, ax, c)

    # Activations: triangular memberships of the current samples; beyond the outer centres they saturate
    mu = [Fuzzify(c[k], function=Triangular, bounds=True)(TimeSelect(-1)(s))
          for k, s in (("delta", steer), ("vx", vx), ("ax", ax))]

    # FIR filter of each input (fir: false -> current sample only)
    firs = [Fir(kernel=Parameter(f"Fir_{k}", value=fir_values(P, cfg["fir_init"])), bias=False)(s)
            if cfg["fir"] else TimeSelect(-1)(s) for k, s in (("steer", steer), ("vx", vx), ("ax", ax))]

    # Local affine yaw-rate model of cell (i_delta, i_vx, i_ax), written around the centre of the cell
    def cell(idx):
        i, j, l = idx
        d, v, a = Input("d", tw=1), Input("v", tw=1), Input("a", tw=1)
        k1, k2, k3, k4 = [Parameter(f"k{n}_{i}{j}{l}", value=[cfg["k_init"]]) for n in (1, 2, 3, 4)]
        y = k1 + k2 * (d - c["delta"][i]) + k3 * (v - c["vx"][j]) + k4 * (a - c["ax"][l])
        return Modely(f"cell_{i}{j}{l}", inputs=[d, v, a], outputs=[Output(f"r_{i}{j}{l}", y)])

    rate = LocalModel(input_function=cell, name="understeer")(firs, mu)
    if cfg["residual"]:
        rate = rate + residual_mlp(steer, vx, ax, cfg["residual"], "res")
    yaw, inits = integrate(rate, cfg["method"], dt)
    return Modely("msnn", inputs=[steer, vx, ax, *inits],
                  outputs=[Output("yaw_rate", rate), Output("yaw_angle", yaw)])


def build_symmetric(cfg, info, dt, steer, vx, ax, c):
    """MSNN odd in the steering, r(-delta') = -r(delta'), around a learned steering offset, plus a yaw-rate bias.

    delta' = delta - delta0. Activations on |delta'| with centres linspace(0, delta_max, centres.delta) (2 centres:
    0 and 85 deg, the 3-centre MSNN mirrored). Local model of centre i, cell (j, l), with s = sign(delta'):
      i = 0:  k2 * delta'^d
      i > 0:  s (k1 + k3 (vx^d - c_vx) + k4 (ax^d - c_ax)) + k2 (delta'^d - s c_i)
    delta0 is the steering offset [deg handwheel], b the yaw-rate sensor offset [deg/s].
    """
    P = cfg["past"]
    off = cfg["symmetric_offsets"]
    st = steer - Parameter("delta0", value=[0.0]) if off else steer
    now = TimeSelect(-1)(st)
    mag = ReLU()(now) + ReLU()(-now)
    sgn = now / (mag + 1e-3)
    dc = np.linspace(0.0, info["delta_max"], cfg["centres"]["delta"]).tolist()
    mu_d = Fuzzify(dc, function=Triangular, bounds=True)(mag)
    mu_v = Fuzzify(c["vx"], function=Triangular, bounds=True)(TimeSelect(-1)(vx))
    mu_a = Fuzzify(c["ax"], function=Triangular, bounds=True)(TimeSelect(-1)(ax))
    df, vf, af = [Fir(kernel=Parameter(f"Fir_{k}", value=fir_values(P, cfg["fir_init"])), bias=False)(sig)
                  for k, sig in (("steer", st), ("vx", vx), ("ax", ax))]
    kv = lambda n, i, j, l: Parameter(f"k{n}_{i}{j}{l}", value=[cfg["k_init"]])
    rate = Parameter("bias", value=[0.0]) if off else 0
    for j in range(len(c["vx"])):
        for l in range(len(c["ax"])):
            w = Select(j)(mu_v) * Select(l)(mu_a)
            y = Select(0)(mu_d) * kv(2, 0, j, l) * df
            for i in range(1, len(dc)):
                m = Select(i)(mu_d)
                y = y + m * sgn * (kv(1, i, j, l) + kv(3, i, j, l) * (vf - c["vx"][j]) + kv(4, i, j, l) * (af - c["ax"][l])) \
                    + m * kv(2, i, j, l) * (df - sgn * dc[i])
            rate = rate + w * y
    yaw, inits = integrate(rate, cfg["method"], dt)
    return Modely("msnn_sym", inputs=[steer, vx, ax, *inits],
                  outputs=[Output("yaw_rate", rate), Output("yaw_angle", yaw)])
