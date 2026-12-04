"""Shared pieces of the networks: inputs, yaw-angle integration, rollout and loss, data windows, training, metrics,
saving and loading of the trained parameters."""
import glob
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np
import pandas as pd
import yaml
from nnodely import DataLoader, Fir, Input, Integrate, Linear, ReLU

# Columns read by the extra Inputs: initial states (first step of a window) and next-sample targets.
# They are aliases of the csv columns (a model cannot have two Inputs with the same name).
FORMAT = {"yawAngle0": "yawAngle", "yawRate0": "yawRate", "yawRate_s": "yawRate",
          "yawAngle_next": "yawAngle", "yawRate_next": "yawRate"}


# ---------------------------------------------------------------------------------------------------------------------
# Configuration and data
# ---------------------------------------------------------------------------------------------------------------------
def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def override(cfg, items):
    """Apply 'key.subkey=value' overrides (YAML values) to the configuration."""
    for item in items:
        key, value = item.split("=", 1)
        *path, last = key.split(".")
        target = cfg
        for k in path:
            target = target[k]
        target[last] = yaml.safe_load(value)
    return cfg


def data_info(cfg):
    return pd.read_csv(cfg["data"]["data_info"]).iloc[0]


def read_runs(folder):
    return [pd.read_csv(f) for f in sorted(glob.glob(f"{folder}/*.csv"))]


def train_subset(dfs, fraction, seed):
    """Contiguous window of `fraction` of the training rows with a random start drawn from `seed` (data-efficiency
    study). Inside one run when it fits, otherwise across the runs, split at the boundary."""
    if fraction >= 1:
        return [d.reset_index(drop=True) for d in dfs], 0
    rng = np.random.default_rng(seed)
    lens = np.array([len(d) for d in dfs])
    n = int(round(fraction * lens.sum()))
    room = np.maximum(lens - n + 1, 0)
    if room.sum() > 0:
        i = rng.choice(len(dfs), p=room / room.sum())
        s = int(rng.integers(0, room[i]))
        return [dfs[i].iloc[s:s + n].reset_index(drop=True)], int(lens[:i].sum() + s)
    s = int(rng.integers(0, lens.sum() - n + 1))
    edges, out = np.r_[0, np.cumsum(lens)], []
    for i, d in enumerate(dfs):
        a, b = max(s, edges[i]) - edges[i], min(s + n, edges[i + 1]) - edges[i]
        if b > a:
            out.append(d.iloc[a:b].reset_index(drop=True))
    return out, s


def subset_ranges(info, subset, q):
    """Ranges of a training subset (quantile q) in place of data_info.csv: steering symmetric (|delta| quantile),
    vx [1-q, q], ax as the two tails. Used by the data-efficiency study, where the subset is all a model sees."""
    d = pd.concat(subset)
    out = info.copy()
    out["delta_max"] = float(d["handwheelAngle"].abs().quantile(q))
    out["vx_min"], out["vx_max"] = float(d["vxCG"].quantile(1 - q)), float(d["vxCG"].quantile(q))
    out["ax_min"], out["ax_max"] = float(d["axCG"].quantile(1 - q)), float(d["axCG"].quantile(q))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Building blocks of the networks
# ---------------------------------------------------------------------------------------------------------------------
def step_inputs(past):
    steer = Input("handwheelAngle", tw=past)  # [deg]
    vx = Input("vxCG", tw=past)               # [m/s]
    ax = Input("axCG", tw=past)               # [m/s^2]
    return steer, vx, ax


def fir_values(past, kind):
    if kind == "negexp":  # decaying exponential: newest sample 1, oldest exp(-3)
        return np.exp(-3 * (1 - np.arange(past) / (past - 1)))[:, None].tolist()
    if kind == "zeros":
        return np.zeros((past, 1)).tolist()
    if kind == "random":
        return np.random.normal(0, 0.1, (past, 1)).tolist()
    raise ValueError(f"Unknown FIR init '{kind}'")


def integrate(rate, method, dt):
    """Yaw angle from the predicted yaw rate, started from the measured yaw angle (and yaw rate, trapezoidal rule)
    at the first step of each window."""
    yaw0 = Input("yawAngle0", tw=1)
    if method == "trapezoidal":
        rate0 = Input("yawRate0", tw=1)
        return Integrate(dt=dt, method=method, init=yaw0, init_rate=rate0, name="yaw")(rate), [yaw0, rate0]
    return Integrate(dt=dt, method=method, init=yaw0, name="yaw")(rate), [yaw0]


def residual_mlp(steer, vx, ax, hidden, name):
    """One hidden layer on the 3 x P window samples (written as one FIR bank per input), output started at zero."""
    x = ReLU()(Fir(features=hidden, bias=False, name=f"{name}0_vx")(vx)
               + Fir(features=hidden, bias=False, name=f"{name}0_ax")(ax)
               + Fir(features=hidden, name=f"{name}0_steer")(steer))
    return Linear(features=1, kernel="zeros", name=f"{name}_out")(x)


# ---------------------------------------------------------------------------------------------------------------------
# Rollout, data windows, training
# ---------------------------------------------------------------------------------------------------------------------
def rollout(step, cfg, horizon=None):
    """Recurrent rollout of the step model with the loss MSE(yaw rate) + 0.1 MSE(yaw angle) on the next samples."""
    roll = step.loop(seq=horizon or cfg["horizon"])
    roll.minimize("yaw_rate", "yaw_rate", Input("yawRate_next", seq=-1, tw=(0, 1)), gain=cfg["gains"]["yaw_rate"])
    roll.minimize("yaw_angle", "yaw_angle", Input("yawAngle_next", seq=-1, tw=(0, 1)), gain=cfg["gains"]["yaw_angle"])
    return roll.build()


def loader(model, source, horizon, step):
    """Windows of `horizon` steps, one every `step` samples, within each run (folder or list of DataFrames)."""
    kw = {"csv_glob": "*.csv"} if isinstance(source, str) else {"on_short": "skip"}
    return DataLoader(model, source=source, format=FORMAT, step=step, seq_length=horizon, **kw)


def test_data(cfg, past):
    """Rows of the test run from the first window on (the past - 1 rows before it fill the input histories)."""
    return pd.read_csv(f"{cfg['data']['test']}/telemetry_test_0.csv").iloc[cfg["test_start"] - (past - 1):]


def test_loader(model, cfg, past, df=None):
    """The non-overlapping windows of the test run (the same rows for every model)."""
    df = test_data(cfg, past) if df is None else df
    return DataLoader(model, source=df, format=FORMAT, step=cfg["horizon"], seq_length=cfg["horizon"])


class BestEpoch(keras.callbacks.Callback):
    """Keeps the weights of the epoch with the lowest mean validation loss of yaw rate and yaw angle."""

    def __init__(self, names):
        super().__init__()
        self.keys, self.best, self.weights, self.epoch = [f"val_loss_{n}" for n in names], np.inf, None, None

    def on_epoch_end(self, epoch, logs=None):
        score = np.mean([logs[k] for k in self.keys])
        if score < self.best:
            self.best, self.weights, self.epoch = score, self.model.get_weights(), epoch

    def on_train_end(self, logs=None):
        if self.weights is not None:
            self.model.set_weights(self.weights)


def train(model, phases, cfg, train_dl, val_dl, verbose=True):
    """Adam, one call per phase; each phase keeps the weights of its best validation epoch."""
    history = []
    for ph in phases:
        best = BestEpoch(["yaw_rate", "yaw_angle"])
        res = model.train(train_dl, val_data=val_dl, epochs=ph["epochs"], batch_size=cfg["batch_size"],
                          optimizer="adam", lr=ph["lr"], early_stopping=best, verbose=verbose,
                          optimizer_kwargs={"epsilon": 1e-7})
        history.append({"epochs": res.epochs, "best_epoch": best.epoch, "best_val": best.best})
    return history


# ---------------------------------------------------------------------------------------------------------------------
# Predictions and metrics
# ---------------------------------------------------------------------------------------------------------------------
def predict(model, dl):
    """Predicted and measured yaw rate and yaw angle, arrays (windows, horizon); yaw0: angle at each window start."""
    data = dl.as_dict()
    out = model(data)
    pred = {k: keras.ops.convert_to_numpy(out[k])[..., 0, 0] for k in ("yaw_rate", "yaw_angle")}
    meas = {"yaw_rate": data["yawRate_next"][..., 0, 0], "yaw_angle": data["yawAngle_next"][..., 0, 0],
            "yaw0": data["yawAngle0"][:, 0, 0, 0]}
    return pred, meas


def metrics(pred, meas):
    """RMSE and R2 pooled over all windows (the yaw-angle R2 uses the angle relative to each window start);
    Total = RMSE(yaw rate) + 0.1 RMSE(yaw angle); r2_mean = mean of the two R2 (data-efficiency study)."""
    m = {}
    for k in ("yaw_rate", "yaw_angle"):
        e = pred[k] - meas[k]
        y = meas[k] - meas["yaw0"][:, None] if k == "yaw_angle" else meas[k]
        m[f"rmse_{k}"] = float(np.sqrt(np.mean(e ** 2)))
        m[f"r2_{k}"] = float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
    m["total"] = m["rmse_yaw_rate"] + 0.1 * m["rmse_yaw_angle"]
    m["r2_mean"] = 0.5 * (m["r2_yaw_rate"] + m["r2_yaw_angle"])
    return m


def n_params(model):
    return int(sum(np.size(p.value) for p in model.parameters))


# ---------------------------------------------------------------------------------------------------------------------
# Trained parameters: one .npz per model, {parameter name: value}
# ---------------------------------------------------------------------------------------------------------------------
def save_params(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **{p.name: np.asarray(p.value) for p in model.parameters})


def load_params(model, path):
    """Assign the parameters saved by save_params to a model built with the same settings."""
    params = {p.name: p for p in model.parameters}
    with np.load(path) as saved:
        assert set(saved.files) == set(params), f"{path}: parameters differ: {set(saved.files) ^ set(params)}"
        for name in saved.files:
            params[name].param.assign(np.asarray(saved[name], dtype=np.float32))
    return model
