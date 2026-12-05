"""Figures from the frozen test scores and a predefined reconstruction example."""

import numpy as np

from run_baselines import plt


STYLES = {
    "last_observation": ("Last observation", "#586574", "--", "s"),
    "constant_velocity": ("Constant velocity", "#7d6c31", "-.", "P"),
    "kalman_cv": ("Kalman", "#a34e24", ":", "^"),
    "gaussian_map": ("Gaussian MAP", "#2b6694", "-", "o"),
    "mlp": ("Small MLP", "#8e3d65", "--", "D"),
}


def finish(fig, axes, path):
    for ax in np.ravel(axes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_reconstruction(path, reference, mask, estimates, mlp_predictions, start, stop, level):
    shown = np.arange(max(0, start - 10), min(len(reference), stop + 10))
    hidden = np.flatnonzero(mask)
    inside = (hidden >= start) & (hidden < stop)
    frames = hidden[inside]
    fig, axes = plt.subplots(3, 1, figsize=(8.3, 8.5), sharex=True, layout="constrained")
    for ax in axes:
        ax.axvspan(start - 0.5, stop - 0.5, color="#edf0f4", zorder=0)
        ax.plot(shown, reference[shown], color="#20262e", lw=1.6, label="Recorded angle")
        ax.set_ylabel("Angle (rad)")
    for method, series in {**{key: value[0] for key, value in estimates.items()},
                           "mlp": mlp_predictions[0]}.items():
        label, color, line, _ = STYLES[method]
        axes[0].plot(frames, series[inside], color=color, ls=line, lw=1.5, label=label)
    axes[0].set_title("Point estimates (first MLP seed shown)", loc="left")
    axes[0].legend(frameon=False, fontsize=8, ncols=2, loc="best")
    for ax, method in zip(axes[1:], ("gaussian_map", "kalman_cv"), strict=True):
        label, color, _, _ = STYLES[method]
        mean, radius = (series[inside] for series in estimates[method])
        ax.fill_between(frames, mean - radius, mean + radius, color=color, alpha=0.20,
                        label=f"{level:.0%} model interval")
        ax.plot(frames, mean, color=color, ls="--", lw=1.5, label="Estimated angle")
        ax.set_title(label, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="best")
    axes[-1].set(xlabel="Frame index", xlim=(shown[0], shown[-1]))
    fig.suptitle(f"Boom angle during a {stop - start}-frame test outage\n"
                 "Panels use different vertical scales", weight="bold")
    finish(fig, axes, path)


def plot_summaries(output, summaries, level, joint_range):
    """Plot the summary figures; joint_range is (joint name, training range in rad)."""
    overall = summaries[""]
    fractions = sorted({row["missing_fraction"] for row in overall})
    blocks = sorted({row["nominal_block_frames"] for row in overall if row["nominal_block_frames"] is not None})
    error_lookup = {(row["missing_fraction"], row["nominal_block_frames"], row["method"]):
                    row["mean_trial_rmse_rad"] for row in overall}
    fig, axes = plt.subplots(1, len(fractions), figsize=(9, 4.1), sharey=True, layout="constrained")
    for ax, fraction in zip(axes, fractions, strict=True):
        for method, (label, color, line, marker) in STYLES.items():
            values = [error_lookup[fraction, block, method] for block in [None, *blocks]]
            ax.plot(range(len(values)), values, color=color, ls=line, marker=marker, label=label, ms=4)
        ax.set_title(f"{fraction:.0%} missing")
        ax.set_xticks(range(len(blocks) + 1), ["Random", *[f"{block} frames" for block in blocks]])
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Mean RMSE (rad)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False, fontsize=8)
    fig.suptitle("Held-out joint-angle reconstruction error", weight="bold")
    finish(fig, axes, output / "rmse_by_condition.png")

    fraction, block = fractions[0], blocks[-1]
    joint_rows = [row for row in summaries["_by_joint"]
                  if row["missing_fraction"] == fraction and row["nominal_block_frames"] == block]
    joints = list(dict.fromkeys(row["joint"] for row in joint_rows))
    fig, ax = plt.subplots(figsize=(7.8, 3.4), layout="constrained")
    for offset, (method, (label, color, _, marker)) in zip(np.linspace(-0.25, 0.25, len(STYLES)), STYLES.items()):
        values = {row["joint"]: row["mean_trial_rmse_rad"] for row in joint_rows if row["method"] == method}
        ax.scatter(np.arange(len(joints)) + offset, [values[joint] for joint in joints],
                   color=color, marker=marker, label=label, s=34)
    ax.set_xticks(range(len(joints)), [joint.capitalize() for joint in joints])
    ax.set(ylabel="Mean RMSE (rad)", ylim=(0, None))
    ax.set_title(f"Error by joint at {fraction:.0%} missingness and {block}-frame outages", loc="left", weight="bold")
    fig.legend(loc="outside lower center", ncols=5, frameon=False, fontsize=8)
    finish(fig, ax, output / "rmse_by_joint.png")

    age_rows = [row for row in summaries["_by_age"]
                if row["missing_fraction"] == fraction and row["nominal_block_frames"] == block]
    fig, ax = plt.subplots(figsize=(7.8, 3.6), layout="constrained")
    for method, (label, color, line, marker) in STYLES.items():
        rows = sorted((row for row in age_rows if row["method"] == method), key=lambda row: row["outage_age_frames"])
        ax.plot([row["outage_age_frames"] for row in rows], [row["mean_trial_rmse_rad"] for row in rows],
                color=color, ls=line, marker=marker, ms=3, lw=1.5, label=label)
    ax.set(xlabel="Frames since last reading", ylabel="Mean RMSE (rad, log scale)", yscale="log",
           xticks=[1, 5, 10, 15, 20])
    ax.set_title(f"Error by outage age at {fraction:.0%} missingness and {block}-frame outages",
                 loc="left", weight="bold")
    fig.legend(loc="outside lower center", ncols=5, frameon=False, fontsize=8)
    finish(fig, ax, output / "rmse_by_age.png")

    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.6), sharex=True, layout="constrained")
    for method in ("kalman_cv", "gaussian_map"):
        label, color, line, _ = STYLES[method]
        rows = sorted((row for row in age_rows if row["method"] == method), key=lambda row: row["outage_age_frames"])
        ages = [row["outage_age_frames"] for row in rows]
        axes[0].plot(ages, [100 * row["mean_trial_coverage"] for row in rows], color=color, ls=line, lw=2, label=label)
        axes[1].plot(ages, [row["mean_trial_mean_interval_width_rad"] for row in rows], color=color, ls=line, lw=2)
    axes[0].axhline(100 * level, color="#66717b", ls="--", lw=1, label=f"Nominal {level:.0%}")
    axes[0].set(ylabel="Empirical coverage (%)", ylim=(0, 104))
    axes[1].set(ylabel="Mean interval width (rad, log scale)", yscale="log")
    name, span = joint_range
    axes[1].axhline(span, color="#66717b", ls="--", lw=1)
    axes[1].annotate(f"Full {name} range in training data ({span:.2f} rad)", xy=(1, span),
                     xytext=(0, 4), textcoords="offset points", fontsize=8, color="#4a545e")
    for ax in axes:
        ax.set_xlabel("Frames since last reading")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    fig.suptitle(f"Predictive intervals at {fraction:.0%} missingness and {block}-frame outages", weight="bold")
    finish(fig, axes, output / "intervals_by_age.png")
