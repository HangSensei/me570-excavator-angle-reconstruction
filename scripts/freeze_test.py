"""Record validation-selected parameters and input hashes before final scoring."""

import argparse
import hashlib
import json
from pathlib import Path

from run_baselines import ROOT

from excavator_sensing.data import load_splits


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(mlp_run, frozen_on):
    mlp = json.loads((mlp_run / "run.json").read_text())
    validation_run = ROOT / mlp["comparison_run"]
    validation = json.loads((validation_run / "run.json").read_text())
    config = mlp["config"]
    splits = load_splits(ROOT / config["splits_file"])
    source = json.loads((ROOT / "data/metadata/sha256.json").read_text())["files"]
    for partition in ("train", "validation"):
        expected = {name: source[name]["qpos_sha256"] for name in splits[partition]}
        key = f"{partition}_qpos_sha256"
        if mlp[key] != expected or validation[key] != expected:
            raise ValueError(f"Both model runs must match the fixed {partition} split")
    if mlp["partition"] != "validation" or validation["partition"] != "validation":
        raise ValueError("Model selection must come from validation runs")
    if (mlp["source_masks_sha256"] != validation["source_masks_sha256"]
            or any(validation["config"][key] != value for key, value in config.items() if key != "mlp")):
        raise ValueError("Validation runs must agree on the experiment and masks")
    seeds = [row["seed"] for row in mlp["seed_results"]]
    if seeds != config["mlp"]["initialization_seeds"]:
        raise ValueError("The validation MLP run must include every configured seed")
    return {
        "frozen_on": frozen_on,
        "experiment": config,
        "trajectory_split": splits,
        "training_segments_sha256": sha256(ROOT / config["training_segments_file"]),
        "train_qpos_sha256": mlp["train_qpos_sha256"],
        "test_qpos_sha256": {name: source[name]["qpos_sha256"] for name in splits["test"]},
        "kalman_cv": validation["selected_candidates"]["kalman_cv"]["parameters"],
        "gaussian_map": validation["selected_candidates"]["gaussian_map"]["parameters"],
        "mlp": {
            "checkpoint_directory": str(mlp_run.relative_to(ROOT)),
            "checkpoints": [
                {"seed": row["seed"], "epoch": row["best_epoch"],
                 "sha256": sha256(mlp_run / f"mlp_seed_{row['seed']}.pt")}
                for row in mlp["seed_results"]
            ],
            "joint_mean_rad": mlp["joint_mean_rad"],
            "joint_scale_rad": mlp["joint_scale_rad"],
            "aggregation": "Mean of model scores and sample standard deviation across seeds",
        },
        "validation_provenance": {
            "estimators": str(validation_run.relative_to(ROOT)),
            "mask_archive_sha256": mlp["source_masks_sha256"],
        },
        "test_mask_seed_prefix": [1],
        "interval_evaluation": "Raw marginal Gaussian intervals, without calibration or clipping",
        "summary_aggregation": "Unweighted mean of per-trajectory, joint, and mask-seed metrics",
        "example": {"trajectory": splits["test"][0], "joint": "boom", "missing_fraction": 0.1,
                    "nominal_block_frames": 20, "seed": config["missingness"]["mask_seeds"][0],
                    "run_selection": "First full-length outage in the specified mask"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mlp_run", type=Path)
    parser.add_argument("--date", required=True, help="Freeze date in local time (YYYY-MM-DD)")
    parser.add_argument("--output", type=Path, default=ROOT / "configs/final_test.json")
    args = parser.parse_args()
    protocol = freeze(args.mlp_run.resolve(), args.date)
    with args.output.open("x") as handle:
        handle.write(json.dumps(protocol, indent=2) + "\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
