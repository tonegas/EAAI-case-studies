"""GRU benchmark: a GRU cell stepped over the rollout on the current (normalised) inputs; the hidden state starts
from zero at each window."""
from nnodely import Concatenate, Input, Linear, Modely, Output, Sigmoid, Tanh

from models.common import integrate, step_inputs


def build_step(cfg, info, dt):
    steer, vx, ax = step_inputs(1)
    n = cfg["hidden"]
    h = Input("h", dim=n, tw=1)
    u = Concatenate()([steer / info["delta_max"], vx / info["vx_max"], ax / info["ax_max"]])

    uh = Concatenate()([u, h])
    z = Sigmoid()(Linear(features=n, name="gate_z")(uh))
    r = Sigmoid()(Linear(features=n, name="gate_r")(uh))
    c = Tanh()(Linear(features=n, name="cand")(Concatenate()([u, r * h])))
    h_next = h.feedback((1.0 - z) * h + z * c, hidden=True)
    rate = Linear(features=1, name="out")(h_next)

    yaw, inits = integrate(rate, cfg["method"], dt)
    return Modely("gru", inputs=[steer, vx, ax, *inits],
                  outputs=[Output("yaw_rate", rate), Output("yaw_angle", yaw)])
