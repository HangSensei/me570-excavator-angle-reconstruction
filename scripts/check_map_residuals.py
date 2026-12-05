"""Check the Gaussian MAP residual assumptions on the training windows.

The MAP model treats the part of each window that the retained POD modes miss as
independent noise (a diagonal covariance). This diagnostic measures how strongly
that residual is correlated between neighbouring frames, and how large it is at
the window end (the online target) compared with the window centre.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from freeze_test import sha256
from run_baselines import ROOT, write_table
from run_validation import load_training_segments

from excavator_sensing.data import JOINT_NAMES, load_splits
from excavator_sensing.estimators import GaussianBasis, motion_windows


def lag_correlation(residual, lag):
    """Correlation between residuals lag frames apart within the same windows."""
    return float(np.corrcoef(residual[:, lag:].ravel(), residual[:, :-lag].ravel())[0, 1])


def run(protocol_path, output):
    protocol = json.loads(protocol_path.read_text())
    config = protocol["experiment"]
    splits = load_splits(ROOT / config["splits_file"])
    if splits != protocol["trajectory_split"]:
        raise ValueError("The diagnostic requires the frozen trajectory split")
    segments, hashes = load_training_segments(config, splits["train"])
    if (hashes != protocol["train_qpos_sha256"]
            or sha256(ROOT / config["training_segments_file"]) != protocol["training_segments_sha256"]):
        raise ValueError("The training inputs differ from the frozen experiment")

    length = config["primary_window_length_frames"]
    rank = protocol["gaussian_map"]["rank"]
    basis = GaussianBasis.fit(segments, length)
    joints = len(JOINT_NAMES)
    windows = np.concatenate([
        motion_windows((segment - basis.joint_mean) / basis.joint_scale, length)
        for segment in segments
    ]).reshape(-1, length * joints)
    centered = windows - basis.window_mean
    modes = basis.modes[:, :rank]
    residual = (centered - centered @ modes @ modes.T).reshape(-1, length, joints)

    # Window end: the online target. Centre: the target of the fixed-offset diagnostic.
    end, centre = length - 1, length - length // 2 - 1
    rows = []
    for index, joint in enumerate(JOINT_NAMES):
        values = residual[:, :, index]
        scale = basis.joint_scale[index]
        rows.append({
            "joint": joint,
            "lag1_correlation": lag_correlation(values, 1),
            "lag2_correlation": lag_correlation(values, 2),
            "lag5_correlation": lag_correlation(values, 5),
            "residual_std_window_end_rad": float(scale * values[:, end].std(ddof=1)),
            "residual_std_window_centre_rad": float(scale * values[:, centre].std(ddof=1)),
        })
    write_table(output / "summary.csv", rows)
    (output / "run.json").write_text(json.dumps({
        "partition": "train", "training_windows": len(windows), "window_frames": length,
        "rank": rank, "window_end_offset": end, "window_centre_offset": centre,
        "protocol_sha256": sha256(protocol_path),
        "residual": "Standardized training windows minus their projection onto the retained POD modes",
        "assumed_by_map": "Independent residuals (diagonal covariance), so zero correlation between frames",
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "outputs/runs/map_residuals")
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/final_test.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    run(args.protocol, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
