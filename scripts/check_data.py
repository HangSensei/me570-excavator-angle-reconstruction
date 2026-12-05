"""Validate the included subset and fixed split; never fit or score a model."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from excavator_sensing.data import array_sha256, load_splits, load_trajectory


def main():
    config = json.loads((ROOT / "configs/initial_experiment.json").read_text())
    splits = load_splits(ROOT / config["splits_file"])
    expected = json.loads((ROOT / "data/metadata/sha256.json").read_text())["files"]
    directory = ROOT / config["data_directory"]
    source_manifest = json.loads((directory / "manifest.json").read_text())
    reference = {entry["local_file"]: entry for entry in source_manifest["files"]}
    listed = [name for partition in splits.values() for name in partition]
    actual = {path.name for path in directory.glob("*.npz")}
    if set(listed) != actual or actual != set(expected) or actual != set(reference):
        raise ValueError("Split, files, hashes, and source manifest do not agree")
    if [len(splits[k]) for k in ("train", "validation", "test")] != [6, 2, 2]:
        raise ValueError("Expected the agreed 6/2/2 trajectory split")
    if listed != sorted(listed):
        raise ValueError("Expected chronological filename order across partitions")
    files, partition_frames = [], {}
    payloads = set()
    for partition, names in splits.items():
        partition_frames[partition] = 0
        for name in names:
            trajectory = load_trajectory(name, directory)
            qhash = array_sha256(trajectory.qpos)
            thash = array_sha256(trajectory.relative_time)
            if qhash != expected[name]["qpos_sha256"] or thash != expected[name]["relative_time_sha256"]:
                raise ValueError(f"Numerical array integrity mismatch: {name}")
            if qhash in payloads:
                raise ValueError(f"Repeated complete angle trajectory: {name}")
            payloads.add(qhash)
            n_frames = len(trajectory.qpos)
            if n_frames != reference[name]["n_frames"]:
                raise ValueError(f"Source frame count differs: {name}")
            if n_frames <= config["warmup_frames"]:
                raise ValueError(f"Trajectory shorter than warmup: {name}")
            partition_frames[partition] += n_frames
            file_hash = hashlib.sha256((directory / name).read_bytes()).hexdigest()
            files.append({"file": name, "partition": partition, "frames": n_frames,
                          "array_integrity": "passed",
                          "original_container_hash_matches": file_hash == expected[name]["file_sha256"],
                          "relative_time_range": [float(trajectory.relative_time[0]), float(trajectory.relative_time[-1])]})
    if sum(partition_frames.values()) != source_manifest["total_frames"]:
        raise ValueError("Total frame count does not match the extraction manifest")
    versions = {}
    for name in ("numpy", "scipy", "matplotlib", "torch"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    report = {"status": "passed_structural_checks", "trajectory_count": len(files),
              "total_frames": sum(partition_frames.values()),
              "partition_frames": partition_frames, "files": files,
              "input_config_sha256": hashlib.sha256((ROOT / "configs/initial_experiment.json").read_bytes()).hexdigest(),
              "environment": {"python": sys.version.split()[0], "packages": versions},
              "model_fitting_performed": False, "final_test_scoring_performed": False,
              "remaining_checks": ["Review training traces for physical discontinuities and angle conventions",
                                   "Verify physical timing before reporting outages in seconds"]}
    output = ROOT / "outputs/checks/data_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "trajectories": len(files),
                      "frames": report["total_frames"], "partition_frames": partition_frames,
                      "model_fitting_performed": False}, indent=2))


if __name__ == "__main__":
    main()
