"""Run and save the two causal baselines on the validation trajectories."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import tempfile

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from excavator_sensing.baselines import extrapolate
from excavator_sensing.data import JOINT_NAMES, load_splits, load_trajectory
from excavator_sensing.dropout import describe_runs, missing_mask


def validation_cases(config):
    splits = load_splits(ROOT / config["splits_file"])
    directory = ROOT / config["data_directory"]
    trajectories = ((name, load_trajectory(name, directory).qpos) for name in splits["validation"])
    for case, angles, joint, mask in dropout_cases(config, trajectories):
        yield case, angles[:, joint], mask


def dropout_cases(config, trajectories, seed_prefix=()):
    rules = config["missingness"]
    warmup = config["warmup_frames"]
    conditions = [
        ("random_matched_count", None),
        *(("consecutive_outages", length) for length in rules["outage_lengths_frames"]),
    ]
    for trajectory_index, (name, angles) in enumerate(trajectories):
        eligible = len(angles) - warmup
        for joint_index, joint in enumerate(JOINT_NAMES):
            for rate_index, fraction in enumerate(rules["missing_fractions"]):
                count = round(fraction * eligible)
                for seed in rules["mask_seeds"]:
                    for condition_index, (condition, block) in enumerate(conditions):
                        seed_key = (*seed_prefix, trajectory_index, joint_index, rate_index, condition_index)
                        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=seed_key))
                        mask = missing_mask(len(angles), warmup, count, rng, block,
                                            rules["minimum_observed_gap_between_bursts"])
                        case = {
                            "trajectory": name, "joint": joint, "seed": seed,
                            "condition": condition, "nominal_block_frames": block,
                            "missing_fraction": fraction, "eligible_frames": eligible,
                            "missing_frames": count, "seed_spawn_key": seed_key,
                        }
                        yield case, angles, joint_index, mask


def error_metrics(error):
    if not len(error) or not np.isfinite(error).all():
        raise ValueError("Metrics require finite errors at hidden readings")
    return {"rmse_rad": float(np.sqrt(np.mean(error**2))),
            "mae_rad": float(np.mean(np.abs(error)))}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["missing_fraction"], row["condition"],
               row["nominal_block_frames"], row["method"])
        groups[key].append(row)
    return [
        {"missing_fraction": fraction, "condition": condition,
         "nominal_block_frames": block, "method": method, "trial_count": len(group),
         "mean_trial_rmse_rad": float(np.mean([row["rmse_rad"] for row in group])),
         "mean_trial_mae_rad": float(np.mean([row["mae_rad"] for row in group]))}
        for (fraction, condition, block, method), group in groups.items()
    ]


def write_table(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_example(path, case, reference, missing, ages, lengths, predictions):
    run_length = case["max_actual_run_frames"]
    start = int(np.flatnonzero((ages == 1) & (lengths == run_length))[0])
    end = start + run_length
    shown = np.arange(max(0, start - 10), min(len(reference), end + 10))
    hidden = shown[missing[shown]]
    visible = shown[~missing[shown]]

    fig, ax = plt.subplots(figsize=(7.5, 3.7), layout="constrained")
    ax.set_title(f"Boom angle during a simulated {run_length}-frame outage",
                 loc="left", weight="bold")
    ax.axvspan(start - 0.5, end - 0.5, color="#e8eef4", zorder=0)
    ax.plot(shown, reference[shown], color="#263340", label="Recorded angle", lw=1.6)
    ax.scatter(visible, reference[visible], s=14, color="#263340", label="Available reading")
    styles = {"last_observation": ("Last observation", "#285e8e", "--", "o"),
              "constant_velocity": ("Constant velocity", "#ab5417", "-.", "x")}
    for method, prediction in predictions.items():
        label, color, line, marker = styles[method]
        hidden_prediction = np.where(missing[shown], prediction[shown], np.nan)
        ax.plot(shown, hidden_prediction, label=label, color=color, ls=line, lw=1.5)
        ax.scatter(hidden, prediction[hidden], color=color, marker=marker, s=12, zorder=3)

    ax.set(xlabel="Frame index", ylabel="Boom angle (rad)", xlim=(shown[0], shown[-1]))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="best", frameon=False, fontsize=8)
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return {"mask_key": case["mask_key"], "outage_start_frame": start,
            "outage_end_frame_exclusive": end}


def run(config, output):
    rules = config["missingness"]
    validation_names = load_splits(ROOT / config["splits_file"])["validation"]
    example_case = (validation_names[0], "boom", min(rules["missing_fractions"]),
                    max(rules["outage_lengths_frames"]), rules["mask_seeds"][0])
    masks = {}
    cases, scores, age_scores = [], [], []
    for index, (case, reference, missing) in enumerate(validation_cases(config)):
        key = f"mask_{index:03d}"
        case["mask_key"] = key
        masks[key] = missing
        ages, lengths = describe_runs(missing)
        case["max_actual_run_frames"] = int(lengths.max())
        cases.append(case)
        readings = np.where(missing, np.nan, reference)
        predictions = extrapolate(readings)
        trial = {name: value for name, value in case.items() if name != "seed_spawn_key"}
        for method, prediction in predictions.items():
            error = prediction - reference
            scores.append({**trial, "method": method, **error_metrics(error[missing])})
            for age in np.unique(ages[missing]):
                at_age = ages == age
                age_scores.append({**trial, "method": method, "outage_age_frames": int(age),
                                   "frames_at_age": int(at_age.sum()), **error_metrics(error[at_age])})

        # Fixed example selection by case order, independent of estimation error.
        case_description = (case["trajectory"], case["joint"], case["missing_fraction"],
                            case["nominal_block_frames"], case["seed"])
        if case_description == example_case:
            example = plot_example(output / "trajectory.png", case, reference, missing,
                                   ages, lengths, predictions)

    np.savez_compressed(output / "masks.npz", **masks)
    write_table(output / "metrics.csv", scores)
    write_table(output / "metrics_by_age.csv", age_scores)
    write_table(output / "summary.csv", summarize(scores))
    hashes = json.loads((ROOT / "data/metadata/sha256.json").read_text())["files"]
    metadata = {
        "partition": "validation", "config": config, "numpy_version": np.__version__,
        "qpos_sha256": {name: hashes[name]["qpos_sha256"] for name in validation_names},
        "methods": list(predictions),
        "mask_convention": "True means hidden. Each mask affects the named joint only.",
        "count_rounding": "Python round of fraction times eligible frames",
        "summary_aggregation": "Unweighted mean of per-trajectory, per-joint, per-seed metrics",
        "example": example, "cases": cases,
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    config = json.loads((ROOT / "configs/initial_experiment.json").read_text())
    runs = ROOT / "outputs/runs"
    runs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".baseline_", dir=runs) as directory:
        staging = Path(directory)
        output = runs / f"validation_baselines_{staging.name.removeprefix('.baseline_')}"
        run(config, staging)
        staging.rename(output)
    print(output)


if __name__ == "__main__":
    main()
