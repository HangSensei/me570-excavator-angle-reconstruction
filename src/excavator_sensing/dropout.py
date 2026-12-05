"""Simulate missing readings and describe consecutive missing runs."""

import numpy as np


def missing_mask(n_frames, warmup, count, rng, block_length=None, minimum_gap=1):
    """Return a one-joint mask, with True marking a hidden reading."""
    if not 0 <= warmup <= n_frames or not 0 <= count <= n_frames - warmup:
        raise ValueError("Missing count must fit after the observed warmup")
    mask = np.zeros(n_frames, dtype=bool)
    if count == 0:
        return mask
    eligible = n_frames - warmup
    if block_length is None:
        mask[warmup + rng.choice(eligible, size=count, replace=False)] = True
        return mask

    if block_length < 1 or minimum_gap < 1:
        raise ValueError("Burst length and minimum observed gap must be positive")
    full_blocks, remainder = divmod(count, block_length)
    lengths = [block_length] * full_blocks
    if remainder:
        lengths.append(remainder)
    rng.shuffle(lengths)
    free = eligible - count - minimum_gap * (len(lengths) - 1)
    if free < 0:
        raise ValueError("Missing blocks and observed gaps do not fit in the trajectory")

    # Split the free observed frames among the gaps by sampling divider positions.
    dividers = np.sort(rng.choice(free + len(lengths), size=len(lengths), replace=False))
    gaps = np.diff(np.r_[-1, dividers, free + len(lengths)]) - 1
    start = warmup + gaps[0]
    for length, gap in zip(lengths, gaps[1:]):
        mask[start:start + length] = True
        start += length + gap + minimum_gap
    return mask


def describe_runs(mask):
    """Return the one-based outage age and total run length for each frame."""
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    ages = np.zeros(len(mask), dtype=int)
    lengths = np.zeros(len(mask), dtype=int)
    for start, end in zip(edges[::2], edges[1::2]):
        ages[start:end] = np.arange(1, end - start + 1)
        lengths[start:end] = end - start
    return ages, lengths
