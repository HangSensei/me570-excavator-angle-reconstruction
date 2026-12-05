"""Kalman and low-rank Gaussian predictions for hidden angle readings."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def kalman_cv(readings, acceleration_std, observation_std):
    """Predict hidden readings in one joint, using one frame per time step."""
    if acceleration_std <= 0 or observation_std <= 0:
        raise ValueError("Kalman standard deviations must be positive")
    if not len(readings) or not np.isfinite(readings[0]):
        raise ValueError("Kalman initialization requires a first observed angle")
    acceleration_variance = acceleration_std**2
    observation_variance = observation_std**2
    angle, velocity = float(readings[0]), 0.0
    # The first observation initializes angle. Velocity starts with a diffuse prior.
    p_angle, p_cross, p_velocity = observation_variance, 0.0, 1.0
    means, variances = [], []
    for value in readings[1:]:
        angle += velocity
        p_angle += 2 * p_cross + p_velocity + 0.25 * acceleration_variance
        p_cross += p_velocity + 0.5 * acceleration_variance
        p_velocity += acceleration_variance
        predictive_variance = p_angle + observation_variance
        if np.isnan(value):
            means.append(angle)
            variances.append(predictive_variance)
            continue

        innovation = value - angle
        angle += p_angle / predictive_variance * innovation
        velocity += p_cross / predictive_variance * innovation
        p_velocity -= p_cross**2 / predictive_variance
        p_angle *= observation_variance / predictive_variance
        p_cross *= observation_variance / predictive_variance
    return np.asarray(means), np.sqrt(variances)


def motion_windows(angles, length):
    """Return complete frame-major windows ending at frames length - 1 onward."""
    return sliding_window_view(angles, length, axis=0).swapaxes(1, 2)


def training_standardization(training_segments):
    angles = np.concatenate(training_segments).astype(float)
    mean, scale = angles.mean(axis=0), angles.std(axis=0)
    if np.any(scale <= 0):
        raise ValueError("Training angles must vary in every joint")
    return mean, scale


@dataclass(frozen=True)
class GaussianBasis:
    joint_mean: np.ndarray
    joint_scale: np.ndarray
    window_mean: np.ndarray
    modes: np.ndarray
    variances: np.ndarray
    window_variances: np.ndarray

    @classmethod
    def fit(cls, training_segments, length):
        """Fit the shared statistics and basis using training segments only."""
        joint_mean, joint_scale = training_standardization(training_segments)
        windows = np.concatenate([
            motion_windows((segment - joint_mean) / joint_scale, length)
            for segment in training_segments
        ]).reshape(-1, length * len(joint_mean))
        window_mean = windows.mean(axis=0)
        centered = windows - window_mean
        _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
        variances = singular_values**2 / (len(windows) - 1)
        return cls(joint_mean, joint_scale, window_mean, right_vectors.T,
                   variances, centered.var(axis=0, ddof=1))

    def model(self, rank, residual_std_floor):
        modes = self.modes[:, :rank]
        variances = self.variances[:rank]
        if not 0 < rank <= len(self.variances) or np.any(variances <= 0):
            raise ValueError("MAP rank must retain modes with positive variance")
        length = len(self.window_mean) // len(self.joint_mean)
        floor = np.tile((residual_std_floor / self.joint_scale)**2, length)
        residual = self.window_variances - (modes**2) @ variances
        return GaussianMAP(self, modes, variances, np.maximum(residual, floor))


@dataclass(frozen=True)
class GaussianMAP:
    basis: GaussianBasis
    modes: np.ndarray
    variances: np.ndarray
    residual: np.ndarray

    def predict(self, readings, target_joint):
        """Predict the hidden target angles from their observed motion windows."""
        joint_count = len(self.basis.joint_mean)
        length = len(self.basis.window_mean) // joint_count
        hidden = np.flatnonzero(np.isnan(readings[:, target_joint]))
        if len(hidden) and hidden[0] < length - 1:
            raise ValueError("MAP requires a full window for every target frame")
        windows = motion_windows(readings, length)[hidden - (length - 1)]
        return self.condition_windows(windows, length - 1, target_joint)

    def condition_windows(self, windows, target_offset, target_joint):
        """Condition on the supplied entries of windows with a hidden target."""
        _, length, joint_count = windows.shape
        if not np.isnan(windows[:, target_offset, target_joint]).all():
            raise ValueError("The prediction target must be hidden")
        standardized = (windows - self.basis.joint_mean) / self.basis.joint_scale
        centered = standardized.reshape(-1, length * joint_count) - self.basis.window_mean
        observed = np.isfinite(centered)
        weighted_modes = self.modes / self.residual[:, None]
        precision = np.diag(1 / self.variances) + self.modes.T @ (
            observed[:, :, None] * weighted_modes
        )
        rhs = np.where(observed, centered, 0.0) @ weighted_modes

        target = target_offset * joint_count + target_joint
        target_mode = self.modes[target]
        # One solve gives both the mean and variance in the target direction.
        gain = np.linalg.solve(precision, np.broadcast_to(target_mode, rhs.shape)[..., None])[..., 0]
        standardized_mean = self.basis.window_mean[target] + np.sum(rhs * gain, axis=1)
        standardized_variance = self.residual[target] + gain @ target_mode
        scale = self.basis.joint_scale[target_joint]
        return (self.basis.joint_mean[target_joint] + scale * standardized_mean,
                scale * np.sqrt(standardized_variance))
