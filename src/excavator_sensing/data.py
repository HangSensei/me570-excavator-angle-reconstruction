"""Load numerical trajectories without performing model preprocessing."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
JOINT_NAMES = ("boom", "arm", "bucket", "swing")


@dataclass(frozen=True)
class Trajectory:
    name: str
    qpos: np.ndarray
    relative_time: np.ndarray


def array_sha256(array):
    """Hash dtype, shape, and array bytes; independent of NPZ packaging."""
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape)).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def load_trajectory(filename, data_directory=None):
    if Path(filename).name != filename:
        raise ValueError("Pass a trajectory filename without directory components")
    directory = (PROJECT_ROOT / "data/raw/netease_75" if data_directory is None
                 else Path(data_directory))
    with np.load(directory / filename, allow_pickle=False) as archive:
        qpos = archive["qpos"].copy()
        relative_time = archive["relative_time"].copy().reshape(-1)
    if qpos.ndim != 2 or qpos.shape[1] != len(JOINT_NAMES):
        raise ValueError(f"Unexpected angle shape: {filename}: {qpos.shape}")
    if len(qpos) < 2 or len(qpos) != len(relative_time):
        raise ValueError(f"Invalid angle/time lengths: {filename}")
    if not np.isfinite(qpos).all() or not np.isfinite(relative_time).all():
        raise ValueError(f"Nonfinite values: {filename}")
    if not np.all(np.diff(relative_time.astype(float)) > 0):
        raise ValueError(f"Time is not strictly increasing: {filename}")
    return Trajectory(filename, qpos, relative_time)


def load_splits(path=None):
    path = PROJECT_ROOT / "data/metadata/splits.json" if path is None else Path(path)
    splits = json.loads(path.read_text())["splits"]
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("Expected train, validation, and test partitions")
    filenames = [name for partition in splits.values() for name in partition]
    if len(filenames) != len(set(filenames)):
        raise ValueError("A trajectory appears in more than one partition")
    if any(not partition for partition in splits.values()):
        raise ValueError("All three partitions must contain trajectories")
    return splits
