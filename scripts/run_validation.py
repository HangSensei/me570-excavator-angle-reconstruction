"""Fit MAP on training trajectories and compare four methods on saved masks."""

import argparse
from collections import defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.special import ndtri

from run_baselines import ROOT, error_metrics, plt, write_table

from excavator_sensing.baselines import extrapolate
from excavator_sensing.data import JOINT_NAMES, array_sha256, load_splits, load_trajectory
from excavator_sensing.dropout import describe_runs
from excavator_sensing.estimators import GaussianBasis, kalman_cv


INTERVAL_FIELDS = ("coverage", "mean_interval_width_rad")
METHODS = ("last_observation", "constant_velocity", "kalman_cv", "gaussian_map")


def load_cases(baseline, config, names):
    metadata = json.loads((baseline / "run.json").read_text())
    if metadata["partition"] != "validation" or set(metadata["qpos_sha256"]) != set(names):
        raise ValueError("The source run must match the validation split")
    for field in ("source_revision", "missingness", "warmup_frames", "joint_order"):
        if metadata["config"][field] != config[field]:
            raise ValueError(f"Saved masks use a different {field}")
    directory = ROOT / config["data_directory"]
    angles = {}
    for name in names:
        source = load_trajectory(name, directory).qpos
        if array_sha256(source) != metadata["qpos_sha256"][name]:
            raise ValueError(f"Validation trajectory differs from source run: {name}")
        angles[name] = source.astype(float)

    cases = []
    with np.load(baseline / "masks.npz", allow_pickle=False) as masks:
        for case in metadata["cases"]:
            joint = JOINT_NAMES.index(case["joint"])
            reference = angles[case["trajectory"]]
            mask = masks[case["mask_key"]]
            if (mask.dtype != bool or mask.shape != (len(reference),)
                    or mask[:config["warmup_frames"]].any()
                    or int(mask.sum()) != case["missing_frames"]):
                raise ValueError(f"Invalid saved mask: {case['mask_key']}")
            readings = reference.copy()
            readings[mask, joint] = np.nan
            ages, _ = describe_runs(mask)
            cases.append((case, joint, readings, reference[mask, joint], ages[mask]))
    return cases, metadata


def load_training_segments(config, names):
    segments = json.loads((ROOT / config["training_segments_file"]).read_text())["segments"]
    training = []
    hashes = {}
    for name in names:
        angles = load_trajectory(name, ROOT / config["data_directory"]).qpos
        hashes[name] = array_sha256(angles)
        training.extend(angles[start:end] for start, end in segments[name])
    return training, hashes


def fit_basis(config, names):
    training, hashes = load_training_segments(config, names)
    length = config["primary_window_length_frames"]
    return GaussianBasis.fit(training, length), hashes, sum(len(x) - length + 1 for x in training)


def interval_metrics(error, radius):
    if not np.isfinite(radius).all() or np.any(radius <= 0):
        raise ValueError("Predictive interval half-widths must be finite and positive")
    return {"coverage": float(np.mean(np.abs(error) <= radius)),
            "mean_interval_width_rad": float(2 * np.mean(radius))}


def tune(cases, basis, config, z):
    kalman = config["kalman_cv"]
    gaussian = config["map_candidates"]
    records = []
    best, selected = {}, {}
    for method, candidates in (
        ("kalman_cv", product(kalman["acceleration_std_candidates_rad_per_frame2"],
                             kalman["observation_std_candidates_rad"])),
        ("gaussian_map", product(gaussian["basis_ranks"], gaussian["residual_std_floor_rad"])),
    ):
        for first, second in candidates:
            if method == "kalman_cv":
                parameters = {"acceleration_std_rad_per_frame2": first, "observation_std_rad": second}

                def predict(readings, joint):
                    return kalman_cv(readings[:, joint], first, second)
            else:
                parameters = {"rank": first, "residual_std_floor_rad": second}
                predict = basis.model(first, second).predict

            trial_scores = []
            predictions = {}
            for case, joint, readings, reference, _ in cases:
                mean, std = predict(readings, joint)
                error = mean - reference
                radius = z * std
                trial_scores.append({**error_metrics(error), **interval_metrics(error, radius)})
                predictions[case["mask_key"]] = (mean, radius)
            result = {"method": method, "parameters": parameters, "trial_count": len(cases),
                      **{f"mean_trial_{field}": float(np.mean([row[field] for row in trial_scores]))
                         for field in trial_scores[0]}}
            records.append(result)
            if method not in best or result["mean_trial_rmse_rad"] < best[method]["mean_trial_rmse_rad"]:
                best[method] = result
                selected[method] = predictions
    return records, best, selected


def score_trial(case, method, error, ages, radius=None):
    row = {name: value for name, value in case.items() if name != "seed_spawn_key"}
    row["method"] = method
    whole = {**row, **error_metrics(error)}
    whole.update(dict.fromkeys(INTERVAL_FIELDS) if radius is None else interval_metrics(error, radius))
    age_scores = []
    for age in np.unique(ages):
        at_age = ages == age
        score = {**row, **error_metrics(error[at_age])}
        score.update(dict.fromkeys(INTERVAL_FIELDS) if radius is None
                     else interval_metrics(error[at_age], radius[at_age]))
        score.update(outage_age_frames=int(age), frames_at_age=int(at_age.sum()))
        age_scores.append(score)
    return whole, age_scores


def score_cases(cases, selected):
    scores, age_scores = [], []
    for case, joint, readings, reference, ages in cases:
        mask = np.isnan(readings[:, joint])
        key = case["mask_key"]
        estimates = {method: (value[mask], None)
                     for method, value in extrapolate(readings[:, joint]).items()}
        estimates.update({method: outputs[key] for method, outputs in selected.items()})
        for method, (mean, radius) in estimates.items():
            score, by_age = score_trial(case, method, mean - reference, ages, radius)
            scores.append(score)
            age_scores.extend(by_age)
    return scores, age_scores


def summarize(rows, *additional_fields):
    fields = ("missing_fraction", "condition", "nominal_block_frames", "method", *additional_fields)
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    summary = []
    for key, group in groups.items():
        row = {**dict(zip(fields, key)), "trial_count": len(group)}
        count_field = "frames_at_age" if "outage_age_frames" in fields else "missing_frames"
        row["hidden_readings"] = sum(item[count_field] for item in group)
        for metric in ("rmse_rad", "mae_rad", *INTERVAL_FIELDS):
            values = [item[metric] for item in group if item[metric] is not None]
            row[f"mean_trial_{metric}"] = float(np.mean(values)) if values else None
        summary.append(row)
    return summary


def plot_intervals(path, example, case, readings, reference, estimates, interval_level):
    mask = np.isnan(readings)
    recorded = readings.copy()
    recorded[mask] = reference
    start, end = example["outage_start_frame"], example["outage_end_frame_exclusive"]
    shown = np.arange(max(0, start - 10), min(len(recorded), end + 10))
    hidden = np.flatnonzero(mask)
    within = (hidden >= start) & (hidden < end)
    fig, axes = plt.subplots(2, 1, figsize=(7.3, 5.6), sharex=True, layout="constrained")
    for ax, method, label, color in zip(axes, ("kalman_cv", "gaussian_map"),
                                       ("Constant-velocity Kalman", "SVD / Gaussian MAP"),
                                       ("#ab5417", "#285e8e")):
        mean, radius = estimates[method]
        x, y, half_width = hidden[within], mean[within], radius[within]
        ax.axvspan(start - 0.5, end - 0.5, color="#eef1f4", zorder=0)
        ax.fill_between(x, y - half_width, y + half_width, color=color, alpha=0.17,
                        label=f"{interval_level:.0%} model interval")
        ax.plot(shown, recorded[shown], lw=1.6, color="#263340", label="Recorded angle")
        ax.plot(x, y, lw=1.6, ls="--", color=color, label="Estimated angle")
        ax.set_title(label, loc="left", fontsize=11, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(loc="best", frameon=False, fontsize=8)
    axes[-1].set(xlabel="Frame index", xlim=(shown[0], shown[-1]))
    fig.supylabel(f"{case['joint'].capitalize()} angle (rad)")
    fig.suptitle(f"A {end - start}-frame outage on a validation trajectory\n"
                 "Panels use different vertical scales", fontsize=12, weight="bold")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run(config, baseline, output):
    splits = load_splits(ROOT / config["splits_file"])
    cases, source = load_cases(baseline, config, splits["validation"])
    basis, training_hashes, training_windows = fit_basis(config, splits["train"])
    interval_level = config["metrics"]["interval_level"]
    records, best, selected = tune(cases, basis, config, ndtri((1 + interval_level) / 2))
    scores, age_scores = score_cases(cases, selected)
    write_table(output / "metrics.csv", scores)
    write_table(output / "summary.csv", summarize(scores))
    write_table(output / "summary_by_trajectory.csv", summarize(scores, "trajectory"))
    write_table(output / "summary_by_joint.csv", summarize(scores, "joint"))
    write_table(output / "metrics_by_age.csv", age_scores)
    write_table(output / "summary_by_age.csv", summarize(age_scores, "outage_age_frames"))
    for case, joint, readings, reference, _ in cases:
        key = case["mask_key"]
        if key == source["example"]["mask_key"]:
            estimates = {method: predictions[key] for method, predictions in selected.items()}
            plot_intervals(output / "intervals.png", source["example"], case, readings[:, joint],
                           reference, estimates, interval_level)
            break
    np.savez_compressed(output / "predictions.npz", **{
        f"{key}_{method}": np.column_stack((mean, mean - radius, mean + radius))
        for method, estimates in selected.items() for key, (mean, radius) in estimates.items()
    })
    metadata = {
        "partition": "validation", "config": config, "numpy_version": np.__version__,
        "baseline_run": str(baseline.relative_to(ROOT)) if baseline.is_relative_to(ROOT) else str(baseline),
        "source_masks_sha256": hashlib.sha256((baseline / "masks.npz").read_bytes()).hexdigest(),
        "train_qpos_sha256": training_hashes, "validation_qpos_sha256": source["qpos_sha256"],
        "training_windows": training_windows, "validation_masks": len(cases), "methods": list(METHODS),
        "prediction_columns": ["mean_rad", "lower_rad", "upper_rad"],
        "prediction_rows": "Ascending hidden frame indices in the corresponding saved mask",
        "selection_rule": "Lowest unweighted mean of per-mask RMSE on validation; first candidate on ties",
        "selected_candidates": best, "all_candidates": records, "example": source["example"],
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_run", type=Path, help="Validation baseline directory with run.json and masks.npz")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/initial_experiment.json").read_text())
    runs = ROOT / "outputs/runs"
    runs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".validation_", dir=runs) as directory:
        staging = Path(directory)
        output = runs / f"validation_estimators_{staging.name.removeprefix('.validation_')}"
        run(config, args.baseline_run.resolve(), staging)
        staging.rename(output)
    print(output)


if __name__ == "__main__":
    main()
