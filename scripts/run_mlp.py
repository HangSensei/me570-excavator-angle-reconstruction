"""Train five MLP initializations and compare their validation errors."""

import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from run_validation import ROOT, load_cases, load_training_segments, score_trial, summarize, write_table

from excavator_sensing.data import load_splits
from excavator_sensing.dropout import missing_mask
from excavator_sensing.estimators import training_standardization
from excavator_sensing.mlp import angle_mlp, masked_inputs


def training_examples(segments, length, mean, scale, config):
    rules = config["missingness"]
    warmup = config["warmup_frames"]
    rng = np.random.default_rng(config["mlp"]["training_mask_seed"])
    inputs, targets, joints = [], [], []
    for angles in segments:
        for joint, rate, block in product(range(len(mean)), rules["missing_fractions"],
                                          (None, *rules["outage_lengths_frames"])):
            count = round(rate * (len(angles) - warmup))
            mask = missing_mask(len(angles), warmup, count, rng, block,
                                rules["minimum_observed_gap_between_bursts"])
            readings = angles.copy()
            readings[mask, joint] = np.nan
            inputs.append(masked_inputs(readings, joint, length, mean, scale))
            targets.append((angles[mask, joint] - mean[joint]) / scale[joint])
            joints.append(np.full(count, joint, dtype=np.int64))
    return (torch.from_numpy(np.concatenate(inputs)),
            torch.from_numpy(np.concatenate(targets).astype(np.float32)),
            torch.from_numpy(np.concatenate(joints)))


def validation_examples(cases, length, mean, scale):
    inputs, targets, joints, counts = [], [], [], []
    for _, joint, readings, reference, _ in cases:
        inputs.append(masked_inputs(readings, joint, length, mean, scale))
        targets.append(reference)
        joints.append(np.full(len(reference), joint, dtype=np.int64))
        counts.append(len(reference))
    return (torch.from_numpy(np.concatenate(inputs)), torch.from_numpy(np.concatenate(joints)),
            np.concatenate(targets), np.asarray(counts))


@torch.inference_mode()
def predict(model, inputs, joints, mean, scale):
    standardized = model(inputs).gather(1, joints[:, None]).squeeze(1).numpy().astype(float)
    return standardized * scale[joints.numpy()] + mean[joints.numpy()]


def fit_seed(seed, config, train, validation, length, mean, scale):
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(config["training_shuffle_seed"])
    model = angle_mlp(length, len(mean), config["hidden_layers"][0])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    x, targets, joints = train
    vx, vjoints, reference, counts = validation
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    best_loss = float("inf")
    history = []
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        loss_sum = 0.0
        for batch in torch.randperm(len(x), generator=shuffle).split(config["batch_size"]):
            output = model(x[batch]).gather(1, joints[batch, None]).squeeze(1)
            loss = (output - targets[batch]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)

        model.eval()
        prediction = predict(model, vx, vjoints, mean, scale)
        error = prediction - reference
        loss_rad = float(np.sqrt(np.add.reduceat(error**2, starts) / counts).mean())
        if not np.isfinite(loss_rad):
            raise ValueError(f"MLP validation loss is nonfinite for seed {seed}")
        history.append({"initialization_seed": seed, "epoch": epoch,
                        "train_standardized_mse": loss_sum / len(x),
                        "mean_validation_trial_rmse_rad": loss_rad})
        if loss_rad < best_loss:
            best_loss, best_epoch = loss_rad, epoch
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= config["patience_epochs"]:
            break

    model.load_state_dict(best_state)
    return model, history, best_epoch, best_loss


def compare(rows, previous_summary, *groups):
    """Combine existing scores with the mean and spread of five individual models."""
    with previous_summary.open(newline="") as handle:
        previous = [dict(row, initialization_count=None, mean_trial_rmse_rad_seed_sd=None,
                         mean_trial_mae_rad_seed_sd=None) for row in csv.DictReader(handle)]
    return previous + summarize_initializations(rows, *groups)


def summarize_initializations(rows, *groups):
    by_seed = [summarize(group, *groups) for group in rows]
    fields = ("missing_fraction", "condition", "nominal_block_frames", "method", *groups)
    metrics = ("mean_trial_rmse_rad", "mean_trial_mae_rad")
    mlp = []
    for records in zip(*by_seed, strict=True):
        row = records[0].copy()
        for record in records:
            if any(record[field] != row[field] for field in fields):
                raise ValueError("MLP seed summaries use different trial groups")
        row["initialization_count"] = len(records)
        for field in metrics:
            values = [record[field] for record in records]
            row[field] = float(np.mean(values))
            row[f"{field}_seed_sd"] = float(np.std(values, ddof=1))
        mlp.append(row)
    return mlp


def run(config, baseline, previous, output):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    splits = load_splits(ROOT / config["splits_file"])
    cases, source = load_cases(baseline, config, splits["validation"])
    segments, hashes = load_training_segments(config, splits["train"])
    previous_run = json.loads((previous / "run.json").read_text())
    mask_hash = hashlib.sha256((baseline / "masks.npz").read_bytes()).hexdigest()
    if (previous_run["partition"] != "validation" or previous_run["source_masks_sha256"] != mask_hash
            or previous_run["train_qpos_sha256"] != hashes
            or previous_run["validation_qpos_sha256"] != source["qpos_sha256"]
            or previous_run["config"]["primary_window_length_frames"] != config["primary_window_length_frames"]):
        raise ValueError("The comparison run must use the same data, masks, and window length")

    length = config["primary_window_length_frames"]
    mean, scale = training_standardization(segments)
    train = training_examples(segments, length, mean, scale, config)
    validation = validation_examples(cases, length, mean, scale)
    settings = config["mlp"]
    seeds = settings["initialization_seeds"]
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("Seed variability requires at least two distinct initializations")

    scores, age_scores, history, seed_results, saved_predictions = [], [], [], [], {}
    for seed in seeds:
        model, epochs, best_epoch, rmse = fit_seed(seed, settings, train, validation, length, mean, scale)
        predictions = predict(model, *validation[:2], mean, scale)
        per_case = np.split(predictions, np.cumsum(validation[3])[:-1])
        seed_scores, seed_age = [], []
        for (case, _, _, reference, ages), predicted in zip(cases, per_case, strict=True):
            score, by_age = score_trial(case, "mlp", predicted - reference, ages)
            seed_scores.append({**score, "initialization_seed": seed})
            seed_age.extend({**row, "initialization_seed": seed} for row in by_age)
        scores.append(seed_scores)
        age_scores.append(seed_age)
        history.extend(epochs)
        seed_results.append({"seed": seed, "best_epoch": best_epoch, "epochs_run": len(epochs),
                             "mean_validation_trial_rmse_rad": rmse})
        saved_predictions[f"seed_{seed}"] = predictions
        torch.save(model.state_dict(), output / f"mlp_seed_{seed}.pt")
        print(f"Seed {seed}, epoch {best_epoch}/{len(epochs)}, validation RMSE {rmse:.5f} rad", flush=True)

    write_table(output / "training_history.csv", history)
    write_table(output / "metrics.csv", [row for group in scores for row in group])
    write_table(output / "metrics_by_age.csv", [row for group in age_scores for row in group])
    for suffix, groups, rows in (("", (), scores), ("_by_joint", ("joint",), scores),
                                 ("_by_trajectory", ("trajectory",), scores),
                                 ("_by_age", ("outage_age_frames",), age_scores)):
        filename = f"summary{suffix}.csv"
        write_table(output / filename, compare(rows, previous / filename, *groups))
    np.savez_compressed(output / "predictions.npz", **saved_predictions)
    metadata = {
        "partition": "validation", "config": config, "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "baseline_run": str(baseline.relative_to(ROOT)) if baseline.is_relative_to(ROOT) else str(baseline),
        "comparison_run": str(previous.relative_to(ROOT)) if previous.is_relative_to(ROOT) else str(previous),
        "source_masks_sha256": mask_hash, "train_qpos_sha256": hashes,
        "validation_qpos_sha256": source["qpos_sha256"], "training_examples": len(train[0]),
        "validation_masks": len(cases), "joint_mean_rad": mean.tolist(), "joint_scale_rad": scale.tolist(),
        "prediction_order": "Saved mask order, then ascending hidden frame indices",
        "mask_keys": [case[0]["mask_key"] for case in cases],
        "prediction_counts": validation[3].tolist(), "seed_results": seed_results,
        "aggregation": "Mean of five individual model scores; sample standard deviation across initializations",
        "early_stopping": "Lowest unweighted mean of per-mask validation RMSE; earliest epoch on ties",
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_run", type=Path)
    parser.add_argument("comparison_run", type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/initial_experiment.json").read_text())
    runs = ROOT / "outputs/runs"
    runs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mlp_", dir=runs) as directory:
        staging = Path(directory)
        output = runs / f"validation_mlp_{staging.name.removeprefix('.mlp_')}"
        run(config, args.baseline_run.resolve(), args.comparison_run.resolve(), staging)
        staging.rename(output)
    print(output)


if __name__ == "__main__":
    main()
