"""ST+MLP benchmark: linear single-track model (yaw rate and sideslip as states, Euler, Izz = m Lf Lr) with learned
cornering stiffnesses, plus a residual MLP on the yaw acceleration."""
import pandas as pd
from nnodely import Input, Modely, Output, Parameter, TimeSelect

from models.common import integrate, residual_mlp, step_inputs


def build_step(cfg, info, dt):
    veh = pd.read_csv(cfg["params"]).iloc[0]
    lf, lr, m = veh["Lf"], veh["Lr"], veh["mass"]
    izz = m * lf * lr
    steer, vx, ax = step_inputs(cfg["past"])
    omega = Input("yawRate_s", tw=1)  # state, starts from the measured yaw rate
    beta = Input("beta_s", tw=1)      # hidden state, starts from zero sideslip

    caf = 1e5 * Parameter("caf_1e5", value=[cfg["caf"] / 1e5])
    car = 1e5 * Parameter("car_1e5", value=[cfg["car"] / 1e5])
    v = TimeSelect(-1)(vx)
    delta = TimeSelect(-1)(steer) / veh["steer_tau"]

    omega_dot = (-(caf * lf**2 + car * lr**2) / (v * izz) * omega - (caf * lf - car * lr) / izz * beta
                 + caf * lf / izz * delta) + residual_mlp(steer, vx, ax, cfg["hidden"], "res")
    beta_dot = (-1.0 - (caf * lf - car * lr) / (m * v * v)) * omega - (caf + car) / (m * v) * beta + caf / (m * v) * delta

    rate = omega.feedback(omega + dt * omega_dot)
    beta.feedback(beta + dt * beta_dot, hidden=True)
    yaw, inits = integrate(rate, cfg["method"], dt)
    return Modely("hybrid", inputs=[steer, vx, ax, omega, *inits],
                  outputs=[Output("yaw_rate", rate), Output("yaw_angle", yaw)])
