"""Regenerate the baseline, trained models, held-out results, and report diagnostics."""

import argparse
import json
from pathlib import Path

import check_data
import check_joint_observations
import check_map_residuals
import check_pod_online
from freeze_test import freeze
import run_baselines
import run_mlp
import run_test
import run_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory within the project")
    args = parser.parse_args()
    root = run_baselines.ROOT
    output = args.output.resolve()
    if not output.is_relative_to(root):
        parser.error("Choose an output directory within the project for portable checkpoint paths")
    output.mkdir(parents=True)
    check_data.main()
    config = json.loads((root / "configs/initial_experiment.json").read_text())
    frozen = json.loads((root / "configs/final_test.json").read_text())

    baseline = output / "baseline"
    baseline.mkdir()
    run_baselines.run(config, baseline)
    validation = output / "validation"
    validation.mkdir()
    run_validation.run(config, baseline, validation)
    mlp = output / "mlp"
    mlp.mkdir()
    run_mlp.run(config, baseline, validation, mlp)

    protocol = freeze(mlp, frozen["frozen_on"])
    protocol_path = output / "final_test.json"
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    for name, generate in (("test", run_test.run), ("pod_online", check_pod_online.run),
                           ("joint_observations", check_joint_observations.run),
                           ("map_residuals", check_map_residuals.run)):
        target = output / name
        target.mkdir()
        if name in ("test", "map_residuals"):
            generate(protocol_path, target)
        else:
            generate(protocol_path, baseline, target)
    print(output)


if __name__ == "__main__":
    main()
