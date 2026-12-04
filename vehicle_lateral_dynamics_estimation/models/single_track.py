"""Single-track (bicycle) model with linear or Fiala tires, identified with SciPy on the loss of the networks.

States: yaw rate, sideslip (from zero at the start of each window) and yaw angle; inputs: handwheel angle, vx, ax.
Integration: explicit Euler at dt = 0.05 s. Loss: MSE(yaw rate) + 0.1 MSE(yaw angle) in deg, over the
non-overlapping 25 s windows of the training runs.

Variants (identified parameters):
  linear      Caf, Car, Izz         cornering stiffnesses [N/rad], yaw inertia [kg m^2]
  linear_izz  Caf, Car              Izz = m Lf Lr
  fiala       cf, cr, mu, h, Izz    Fiala tires: C_alpha = c Fz, friction mu, height of the centre of gravity h [m]
  fiala_izz   cf, cr, mu, h         Izz = m Lf Lr
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

DT = 0.05
LEN_WIN = 500         # 25 s windows
TEST_START = 19       # first test window: the same rows as the networks
DEG_COLS = ["handwheelAngle", "yawRate", "yawAngle"]
G = 9.81

# Identified parameters and their scale P0 (the optimiser works on P / P0)
VARIANTS = {
    "linear":     (["Caf", "Car", "Izz"], [1e5, 1e5, 2500.0]),
    "linear_izz": (["Caf", "Car"], [1e5, 1e5]),
    "fiala":      (["cf", "cr", "mu", "h", "Izz"], [10.0, 20.0, 1.2, 0.4, 2500.0]),
    "fiala_izz":  (["cf", "cr", "mu", "h"], [10.0, 20.0, 1.2, 0.4]),
}
# Plausible range of the height of the centre of gravity [m], used as bound by the 'physical' fit
H_RANGE = (0.2, 0.8)


def izz(P, variant, veh):
    return P[-1] if variant in ("linear", "fiala") else veh["mass"] * veh["Lf"] * veh["Lr"]


def axle_loads(ax, veh, h):
    """Static loads plus longitudinal load transfer m h ax / L (front unloaded when accelerating); floor 5 % of mg."""
    lf, lr, m = veh["Lf"], veh["Lr"], veh["mass"]
    L, fmin = lf + lr, 0.05 * veh["mass"] * G
    return max(m * (G * lr - h * ax) / L, fmin), max(m * (G * lf + h * ax) / L, fmin)


def fiala(alpha, c_alpha, mu, fz):
    """Fiala brush tire: lateral force, linear for small slip angles, saturated at mu Fz."""
    t, fmax = np.tan(alpha), mu * fz
    if abs(t) >= 3 * fmax / c_alpha:
        return fmax * np.sign(t)
    return c_alpha * t - c_alpha**2 * abs(t) * t / (3 * fmax) + c_alpha**3 * t**3 / (27 * fmax**2)


def derivatives(omega, beta, delta_hw, vx, ax, veh, P, variant):
    """Yaw acceleration and sideslip rate (rad, s)."""
    lf, lr, m = veh["Lf"], veh["Lr"], veh["mass"]
    delta = delta_hw / veh["steer_tau"]
    if variant.startswith("fiala"):
        cf, cr, mu, h = P[:4]
        fzf, fzr = axle_loads(ax, veh, h)
        fyf = fiala(delta - beta - lf * omega / vx, cf * fzf, mu, fzf)
        fyr = fiala(-beta + lr * omega / vx, cr * fzr, mu, fzr)
        return np.array([(lf * fyf - lr * fyr) / izz(P, variant, veh), (fyf + fyr) / (m * vx) - omega])
    caf, car, i = P[0], P[1], izz(P, variant, veh)
    A = np.array([[-(caf * lf**2 + car * lr**2) / (vx * i), -(caf * lf - car * lr) / i],
                  [-1 - (caf * lf - car * lr) / (m * vx**2), -(caf + car) / (m * vx)]])
    B = np.array([caf * lf / i, caf / (m * vx)])
    return A @ np.array([omega, beta]) + B * delta


def simulate(win, veh, P, variant):
    """Rollout over one window from the measured yaw rate and yaw angle (sideslip 0); predictions of rows 1..end."""
    meas = win[["yawRate", "yawAngle"]].to_numpy()
    u = win[["handwheelAngle", "vxCG", "axCG"]].to_numpy()
    omega, beta, yaw = meas[0, 0], 0.0, meas[0, 1]
    out = np.zeros((len(win) - 1, 2))
    for k in range(len(win) - 1):
        omega_dot, beta_dot = derivatives(omega, beta, *u[k], veh, P, variant)
        omega, beta = omega + omega_dot * DT, beta + beta_dot * DT
        yaw = yaw + omega * DT  # yaw angle updated with the new yaw rate
        out[k] = omega, yaw
    return meas[1:], out


def load(path):
    df = pd.read_csv(path)
    df[DEG_COLS] = np.deg2rad(df[DEG_COLS])  # dataset in deg, model in rad
    return df


def train_windows(dfs):
    """Non-overlapping windows of LEN_WIN rows of each training run."""
    return [df.iloc[i * LEN_WIN:(i + 1) * LEN_WIN].reset_index(drop=True) for df in dfs for i in range(len(df) // LEN_WIN)]


def test_windows(df):
    """The 16 test windows of the networks: LEN_WIN steps from rows TEST_START + k LEN_WIN (LEN_WIN + 1 rows each)."""
    return [df.iloc[s:s + LEN_WIN + 1].reset_index(drop=True) for s in range(TEST_START, len(df) - LEN_WIN, LEN_WIN)]


def loss(P, wins, veh, variant):
    total, n = 0.0, 0
    for w in wins:
        meas, pred = simulate(w, veh, P, variant)
        err = (meas - pred) ** 2
        total += np.rad2deg(1) ** 2 * np.sum(err[:, 0] + 0.1 * err[:, 1])
        n += len(pred)
    return total / n if np.isfinite(total) else 1e12


def fit(wins, veh, variant, optimizer="BFGS", starts=1, physical=False):
    """Identify the parameters: best training loss over `starts` starting points (the first is P0, the others
    P0 x U(0.5, 2) in log scale). physical=True bounds h to H_RANGE (L-BFGS-B or Powell)."""
    names, P0 = VARIANTS[variant]
    P0 = np.array(P0)
    bounds = None
    if physical:
        bounds = [(H_RANGE[0] / p0, H_RANGE[1] / p0) if n == "h" else (1e-3, None) for n, p0 in zip(names, P0)]
    rng = np.random.default_rng(0)  # the same starting points for every fit
    x0s = [np.ones(len(names))] + [np.exp(rng.uniform(np.log(0.5), np.log(2.0), len(names))) for _ in range(starts - 1)]
    best = None
    for i, x0 in enumerate(x0s):
        if bounds:
            x0 = np.clip(x0, [b[0] for b in bounds], [b[1] if b[1] else np.inf for b in bounds])
        opts = {"maxiter": 2000} if optimizer == "Powell" else {"gtol": 1e-9, "maxiter": 1000}
        res = minimize(lambda p: loss(p * P0, wins, veh, variant), x0, method=optimizer, bounds=bounds, options=opts)
        print(f"start {i}: loss {res.fun:.6g}", dict(zip(names, np.round(res.x * P0, 2))), flush=True)
        if best is None or res.fun < best.fun:
            best = res
    return best, best.x * P0


def evaluate(wins, veh, P, variant):
    """RMSE and R2 in deg pooled over the windows, as models/common.py metrics()."""
    sims = [simulate(w, veh, P, variant) for w in wins]
    meas, pred = (np.rad2deg(np.stack(a)) for a in zip(*sims))
    yaw0 = np.rad2deg(np.array([w["yawAngle"][0] for w in wins]))[:, None]
    m = {}
    for k, i, ref in (("yaw_rate", 0, 0.0), ("yaw_angle", 1, yaw0)):
        e, y = pred[..., i] - meas[..., i], meas[..., i] - ref
        m[f"rmse_{k}"] = float(np.sqrt(np.mean(e ** 2)))
        m[f"r2_{k}"] = float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
    m["total"] = m["rmse_yaw_rate"] + 0.1 * m["rmse_yaw_angle"]
    m["r2_mean"] = 0.5 * (m["r2_yaw_rate"] + m["r2_yaw_angle"])
    return m


def predict(wins, veh, P, variant):
    """Predicted yaw rate and yaw angle in deg, arrays (windows, LEN_WIN)."""
    pred = np.rad2deg(np.stack([simulate(w, veh, P, variant)[1] for w in wins]))
    return {"yaw_rate": pred[..., 0], "yaw_angle": pred[..., 1]}
