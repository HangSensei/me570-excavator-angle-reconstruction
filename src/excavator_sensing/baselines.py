"""Causal baselines for one joint's angle readings."""

import numpy as np


def extrapolate(readings):
    """Estimate hidden angles in a sequence where NaN denotes a missing reading."""
    readings = np.asarray(readings, dtype=float)
    held = np.empty_like(readings)
    extrapolated = np.empty_like(readings)
    last_frame = None
    last_value = np.nan
    velocity = 0.0
    for frame, value in enumerate(readings):
        if np.isfinite(value):
            if last_frame is not None:
                velocity = (value - last_value) / (frame - last_frame)
            last_frame, last_value = frame, value
        held[frame] = last_value
        extrapolated[frame] = last_value
        if last_frame is not None:
            extrapolated[frame] += velocity * (frame - last_frame)
    return {"last_observation": held, "constant_velocity": extrapolated}
