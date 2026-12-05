"""Mask-aware MLP for causal reconstruction of recorded joint angles."""

import numpy as np
from torch import nn

from .estimators import motion_windows


def masked_inputs(readings, joint, length, mean, scale):
    """Encode the windows ending at hidden target readings in frame order."""
    hidden = np.flatnonzero(np.isnan(readings[:, joint]))
    if len(hidden) and hidden[0] < length - 1:
        raise ValueError("MLP requires a full window for every target frame")
    windows = motion_windows(readings, length)[hidden - (length - 1)]
    standardized = (windows - mean) / scale
    observed = np.isfinite(standardized)
    width = length * len(mean)
    values = np.where(observed, standardized, 0).reshape(-1, width)
    mask = observed.reshape(-1, width)
    return np.concatenate((values, mask), axis=1).astype(np.float32)


def angle_mlp(length, joint_count, hidden_units):
    return nn.Sequential(nn.Linear(2 * length * joint_count, hidden_units), nn.ReLU(),
                         nn.Linear(hidden_units, joint_count))
