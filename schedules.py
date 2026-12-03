"""Weight schedules as functions of the training step.

Used for the alignment weight lambda of REPA and REG (`grid.lambda_schedules` in config.yaml). To add a
schedule type, write a function `f(step, num_steps, **parameters)` with jax.numpy, add it to SCHEDULES
below and list its parameter names in `grid.SCHEDULE_ARGS`.
"""
import jax.numpy as jnp


def constant(step, num_steps, *, value):
    return value


def linear(step, num_steps, *, start, end, begin_step=0, end_step=None):
    """`start` up to `begin_step`, then a straight line that reaches `end` at `end_step` (default: the end of training)."""
    end_step = num_steps if end_step is None else end_step
    frac = jnp.clip((step - begin_step) / max(end_step - begin_step, 1), 0.0, 1.0)
    return start + (end - start) * frac


SCHEDULES = {"constant": constant, "linear": linear}


def make_schedule(spec, num_steps):
    """spec: {name, type, ...parameters} -> function step -> float32 scalar; works on Python ints and inside jit."""
    fn = SCHEDULES[spec["type"]]
    kwargs = {k: v for k, v in spec.items() if k not in ("name", "type")}
    return lambda step: jnp.asarray(fn(step, num_steps, **kwargs), jnp.float32)
