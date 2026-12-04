"""MLP benchmark: two hidden layers on the last P samples of the (normalised) inputs, yaw angle by integration."""
import keras
from nnodely import Fir, Linear, Modely, Output, ReLU

from models.common import integrate, step_inputs


def build_step(cfg, info, dt):
    raw = step_inputs(cfg["past"])
    steer, vx, ax = raw
    if cfg["normalize"]:  # inputs divided by their range
        steer, vx, ax = steer / info["delta_max"], vx / info["vx_max"], ax / info["ax_max"]
    h = cfg["hidden"]
    init = keras.initializers.RandomUniform(0.0, 1.0)  # every weight and bias from U[0, 1)

    # First dense layer on the 3 x P window samples, written as one FIR bank per input
    x = ReLU()(Fir(features=h[0], kernel=init, bias=False, name="dense0_vx")(vx)
               + Fir(features=h[0], kernel=init, bias=False, name="dense0_ax")(ax)
               + Fir(features=h[0], kernel=init, bias=init, name="dense0_steer")(steer))
    for n, units in enumerate(h[1:], 1):
        x = ReLU()(Linear(features=units, kernel=init, bias=init, name=f"dense{n}")(x))
    rate = Linear(features=1, kernel=init, bias=init, name="out")(x)

    yaw, inits = integrate(rate, cfg["method"], dt)
    return Modely("mlp", inputs=[*raw, *inits],
                  outputs=[Output("yaw_rate", rate), Output("yaw_angle", yaw)])
