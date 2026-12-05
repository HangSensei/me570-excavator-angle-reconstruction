"""Compare the fitted MAP model with and without other-joint readings."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from freeze_test import sha256
from run_validation import ROOT, fit_basis, load_cases, score_trial, summarize, write_table

from excavator_sensing.data import load_splits


def run(protocol_path, baseline, output):
    protocol = json.loads(protocol_path.read_text())
    config = protocol["experiment"]
    splits = load_splits(ROOT / config["splits_file"])
    mask_hash = sha256(baseline / "masks.npz")
    if (splits != protocol["trajectory_split"]
            or mask_hash != protocol["validation_provenance"]["mask_archive_sha256"]):
        raise ValueError("Expected the frozen split and its validation masks")
    basis, hashes, windows = fit_basis(config, splits["train"])
    if (hashes != protocol["train_qpos_sha256"]
            or sha256(ROOT / config["training_segments_file"]) != protocol["training_segments_sha256"]):
        raise ValueError("Training inputs do not match the frozen protocol")
    parameters = protocol["gaussian_map"]
    model = basis.model(parameters["rank"], parameters["residual_std_floor_rad"])
    cases, _ = load_cases(baseline, config, splits["validation"])
    level = config["metrics"]["interval_level"]
    z = ndtri((1 + level) / 2)
    scores = []
    for case, joint, readings, reference, ages in cases:
        target_only = np.full_like(readings, np.nan)
        target_only[:, joint] = readings[:, joint]
        target_mean, target_std = model.predict(target_only, joint)
        all_mean, all_std = model.predict(readings, joint)
        if np.any(all_std > target_std + 1e-12):
            raise ValueError("Adding observations increased the conditional variance")
        for method, mean, std in (("target_only", target_mean, target_std),
                                  ("all_available", all_mean, all_std)):
            whole, _ = score_trial(case, method, mean - reference, ages, z * std)
            scores.append(whole)

    write_table(output / "trials.csv", scores)
    write_table(output / "summary.csv", summarize(scores))
    write_table(output / "summary_by_joint.csv", summarize(scores, "joint"))
    (output / "run.json").write_text(json.dumps({
        "partition": "validation", "mask_sha256": mask_hash,
        "protocol_sha256": sha256(protocol_path), "paired_masks": len(cases),
        "training_windows": windows, "window_frames": config["primary_window_length_frames"],
        "parameters": parameters, "interval_level": level,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/final_test.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    run(args.protocol, args.baseline, args.output)


if __name__ == "__main__":
    main()
