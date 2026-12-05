"""Measure POD variance and the effect of revealing future readings on validation."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from freeze_test import sha256
from run_baselines import ROOT, plt, write_table
from run_validation import load_cases, load_training_segments, score_trial, summarize

from excavator_sensing.data import load_splits
from excavator_sensing.estimators import GaussianBasis, motion_windows


def spectrum(basis, representation):
    total = basis.variances.sum()
    return [{"representation": representation, "rank": rank, "variance_fraction": float(var / total),
             "cumulative_fraction": float(cumulative / total)}
            for rank, (var, cumulative) in enumerate(zip(basis.variances, basis.variances.cumsum()), 1)]


def plot_spectrum(rows, ranks, path):
    fig, ax = plt.subplots(figsize=(6.7, 3.6), layout="constrained")
    count = min(len(rows), max(ranks) + 12)
    x = [row["rank"] for row in rows[:count]]
    y = [100 * row["cumulative_fraction"] for row in rows[:count]]
    ax.plot(x, y, color="#285e8e", lw=1.8)
    ax.scatter(ranks, [y[rank - 1] for rank in ranks], color="#285e8e", zorder=3)
    ax.set(xlabel="Retained POD modes", ylabel="Training variance retained (%)",
           xticks=sorted({1, *ranks, count}), ylim=(0, 104))
    ax.set_title("POD spectrum of standardized 40-frame joint-angle windows", loc="left", weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def compare_observations(cases, model, length, future_frames):
    offset = length - future_frames - 1
    scores = []
    for case, joint, readings, reference, ages in cases:
        frames = np.flatnonzero(np.isnan(readings[:, joint]))
        common = (frames >= offset) & (frames + future_frames < len(readings))
        windows = motion_windows(readings, length)[frames[common] - offset]
        online = windows.copy()
        online[:, offset + 1:] = np.nan
        online_mean, online_std = model.condition_windows(online, offset, joint)
        offline_mean, offline_std = model.condition_windows(windows, offset, joint)
        if np.any(offline_std > online_std + 1e-12):
            raise ValueError("Observing additional entries increased conditional variance")
        trial = {**case, "missing_frames": int(common.sum())}
        for method, estimate in (("causal", online_mean), ("future_available", offline_mean)):
            row, _ = score_trial(trial, method, estimate - reference[common], ages[common])
            scores.append(row)
    return scores


def run(protocol_path, baseline, output):
    protocol = json.loads(protocol_path.read_text())
    config = protocol["experiment"]
    splits = load_splits(ROOT / config["splits_file"])
    if splits != protocol["trajectory_split"] or sha256(baseline / "masks.npz") != protocol["validation_provenance"]["mask_archive_sha256"]:
        raise ValueError("The diagnostic requires the original splits and validation masks")
    length = config["primary_window_length_frames"]
    segments, hashes = load_training_segments(config, splits["train"])
    if hashes != protocol["train_qpos_sha256"] or sha256(ROOT / config["training_segments_file"]) != protocol["training_segments_sha256"]:
        raise ValueError("The training inputs differ from the frozen experiment")
    basis = GaussianBasis.fit(segments, length)
    windows = sum(len(segment) - length + 1 for segment in segments)
    frame_basis = GaussianBasis.fit(segments, 1)
    window_rows = spectrum(basis, "motion_window")
    write_table(output / "pod_spectrum.csv", spectrum(frame_basis, "single_frame") + window_rows)
    plot_spectrum(window_rows, config["map_candidates"]["basis_ranks"], output / "pod_spectrum.png")

    cases, _ = load_cases(baseline, config, splits["validation"])
    model = basis.model(protocol["gaussian_map"]["rank"], protocol["gaussian_map"]["residual_std_floor_rad"])
    future = length // 2
    scores = compare_observations(cases, model, length, future)
    write_table(output / "online_offline_trials.csv", scores)
    write_table(output / "online_offline_summary.csv", summarize(scores))
    metadata = {"spectrum_partition": "train", "comparison_partition": "validation",
                "training_windows": windows, "window_frames": length, "past_frames": length - future - 1,
                "offline_future_frames": future, "validation_masks": len(cases),
                "protocol_sha256": sha256(protocol_path), "mask_sha256": sha256(baseline / "masks.npz"),
                "parameters": protocol["gaussian_map"],
                "comparison": "Same model, centered target, masked readings and scored targets. "
                              "Only the offline diagnostic receives future observations."}
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/final_test.json")
    args = parser.parse_args()
    runs = ROOT / "outputs/runs"
    runs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pod_online_", dir=runs) as directory:
        staging = Path(directory)
        output = runs / f"pod_online_{staging.name.removeprefix('.pod_online_')}"
        run(args.protocol, args.baseline, staging)
        staging.rename(output)
    print(output)


if __name__ == "__main__":
    main()
