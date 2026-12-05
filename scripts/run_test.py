"""Evaluate the frozen experiment on the two held-out trajectories."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.special import ndtri
import torch

from freeze_test import sha256
from run_baselines import ROOT, dropout_cases, write_table
from run_mlp import predict, summarize_initializations
from run_validation import METHODS, fit_basis, load_training_segments, score_trial, summarize
from test_figures import plot_reconstruction, plot_summaries

from excavator_sensing.baselines import extrapolate
from excavator_sensing.data import JOINT_NAMES, array_sha256, load_splits, load_trajectory
from excavator_sensing.dropout import describe_runs
from excavator_sensing.estimators import kalman_cv
from excavator_sensing.mlp import angle_mlp, masked_inputs


def load_models(protocol):
    config = protocol["experiment"]
    splits = protocol["trajectory_split"]
    if load_splits(ROOT / config["splits_file"]) != splits:
        raise ValueError("Trajectory split changed after configuration freeze")
    if sha256(ROOT / config["training_segments_file"]) != protocol["training_segments_sha256"]:
        raise ValueError("Training segments changed after configuration freeze")
    basis, hashes, windows = fit_basis(config, splits["train"])
    if hashes != protocol["train_qpos_sha256"]:
        raise ValueError("Training data changed after configuration freeze")

    mlp = protocol["mlp"]
    np.testing.assert_array_equal(basis.joint_mean, mlp["joint_mean_rad"])
    np.testing.assert_array_equal(basis.joint_scale, mlp["joint_scale_rad"])
    models = {}
    for checkpoint in mlp["checkpoints"]:
        seed = checkpoint["seed"]
        path = ROOT / mlp["checkpoint_directory"] / f"mlp_seed_{seed}.pt"
        if sha256(path) != checkpoint["sha256"]:
            raise ValueError(f"Frozen checkpoint does not match for seed {seed}")
        model = angle_mlp(config["primary_window_length_frames"], len(JOINT_NAMES),
                          config["mlp"]["hidden_layers"][0])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[seed] = model.eval()
    return basis, models, windows


def test_trajectories(protocol):
    directory = ROOT / protocol["experiment"]["data_directory"]
    for name in protocol["trajectory_split"]["test"]:
        angles = load_trajectory(name, directory).qpos
        if array_sha256(angles) != protocol["test_qpos_sha256"][name]:
            raise ValueError(f"Test trajectory does not match frozen source: {name}")
        yield name, angles.astype(float)


def write_summaries(output, scores, by_age, mlp_scores, mlp_ages):
    extensions = (("", (), scores, mlp_scores),
                  ("_by_joint", ("joint",), scores, mlp_scores),
                  ("_by_trajectory", ("trajectory",), scores, mlp_scores),
                  ("_by_age", ("outage_age_frames",), by_age, mlp_ages))
    summaries = {}
    for suffix, fields, model_rows, seed_rows in extensions:
        summary = summarize(model_rows, *fields)
        for row in summary:
            row.update(initialization_count=None, mean_trial_rmse_rad_seed_sd=None,
                       mean_trial_mae_rad_seed_sd=None)
        summary.extend(summarize_initializations(list(seed_rows.values()), *fields))
        write_table(output / f"summary{suffix}.csv", summary)
        summaries[suffix] = summary
    return summaries


def run(protocol_path, output):
    protocol = json.loads(protocol_path.read_text())
    config = protocol["experiment"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    basis, mlps, training_windows = load_models(protocol)
    gaussian = basis.model(protocol["gaussian_map"]["rank"], protocol["gaussian_map"]["residual_std_floor_rad"])
    kalman = protocol["kalman_cv"]
    length = config["primary_window_length_frames"]
    mean, scale = basis.joint_mean, basis.joint_scale
    level = config["metrics"]["interval_level"]
    z = ndtri((1 + level) / 2)

    cases, masks, saved_predictions = [], {}, {}
    scores, age_scores = [], []
    mlp_scores = {seed: [] for seed in mlps}
    mlp_ages = {seed: [] for seed in mlps}
    example_rule = {key: value for key, value in protocol["example"].items() if key != "run_selection"}
    example = None
    generated = dropout_cases(config, test_trajectories(protocol), tuple(protocol["test_mask_seed_prefix"]))
    for index, (case, angles, joint, mask) in enumerate(generated):
        key = f"mask_{index:03d}"
        ages, lengths = describe_runs(mask)
        case.update(mask_key=key, max_actual_run_frames=int(lengths.max()))
        cases.append(case)
        masks[key] = mask

        readings = angles.copy()
        readings[mask, joint] = np.nan
        target = angles[mask, joint]
        estimates = {method: (series[mask], None) for method, series in extrapolate(readings[:, joint]).items()}
        kalman_mean, kalman_std = kalman_cv(readings[:, joint], kalman["acceleration_std_rad_per_frame2"],
                                           kalman["observation_std_rad"])
        map_mean, map_std = gaussian.predict(readings, joint)
        estimates.update(kalman_cv=(kalman_mean, z * kalman_std), gaussian_map=(map_mean, z * map_std))
        for method, (prediction, radius) in estimates.items():
            score, by_age = score_trial(case, method, prediction - target, ages[mask], radius)
            scores.append(score)
            age_scores.extend(by_age)
            saved_predictions[f"{key}_{method}"] = (prediction if radius is None else
                                                     np.column_stack((prediction, prediction - radius, prediction + radius)))

        inputs = torch.from_numpy(masked_inputs(readings, joint, length, mean, scale))
        joints = torch.full((len(inputs),), joint, dtype=torch.long)
        mlp_predictions = []
        for seed, model in mlps.items():
            prediction = predict(model, inputs, joints, mean, scale)
            mlp_predictions.append(prediction)
            saved_predictions[f"{key}_mlp_{seed}"] = prediction
            score, by_age = score_trial(case, "mlp", prediction - target, ages[mask])
            mlp_scores[seed].append(score)
            mlp_ages[seed].extend(by_age)

        if all(case[field] == value for field, value in example_rule.items()):
            start = int(np.flatnonzero((ages == 1) & (lengths == case["nominal_block_frames"]))[0])
            stop = start + case["nominal_block_frames"]
            example = {"mask_key": key, "start_frame": start, "end_frame_exclusive": stop}
            plot_reconstruction(output / "reconstruction.png", angles[:, joint], mask,
                                estimates, mlp_predictions, start, stop, level)
    if example is None:
        raise ValueError("Frozen reconstruction example is absent")

    write_table(output / "metrics.csv", [dict(row, initialization_seed=None) for row in scores] + [
        dict(row, initialization_seed=seed) for seed, rows in mlp_scores.items() for row in rows
    ])
    write_table(output / "metrics_by_age.csv", [dict(row, initialization_seed=None) for row in age_scores] + [
        dict(row, initialization_seed=seed) for seed, rows in mlp_ages.items() for row in rows
    ])
    summaries = write_summaries(output, scores, age_scores, mlp_scores, mlp_ages)
    # Reference line for interval widths: the widest joint range seen in the training data.
    segments, _ = load_training_segments(config, protocol["trajectory_split"]["train"])
    spans = np.ptp(np.concatenate(segments), axis=0)
    widest = int(np.argmax(spans))
    joint_range = {"joint": JOINT_NAMES[widest], "training_range_rad": float(spans[widest])}
    plot_summaries(output, summaries, level, (joint_range["joint"], joint_range["training_range_rad"]))
    np.savez_compressed(output / "masks.npz", **masks)
    np.savez_compressed(output / "predictions.npz", **saved_predictions)
    metadata = {"partition": "test", "protocol": protocol, "protocol_sha256": sha256(protocol_path),
                "torch_version": torch.__version__, "numpy_version": np.__version__,
                "methods": [*METHODS, "mlp"], "training_windows": training_windows,
                "prediction_order": "Ascending hidden frame indices for each saved mask",
                "interval_columns": ["mean_rad", "lower_rad", "upper_rad"],
                "interval_width_reference": joint_range,
                "example": example, "cases": cases}
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path, nargs="?", default=ROOT / "configs/final_test.json")
    args = parser.parse_args()
    runs = ROOT / "outputs/runs"
    runs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".test_", dir=runs) as directory:
        staging = Path(directory)
        output = runs / f"final_test_{staging.name.removeprefix('.test_')}"
        run(args.protocol, staging)
        staging.rename(output)
    print(output)


if __name__ == "__main__":
    main()
