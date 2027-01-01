"""The spatial-information null equals an explicit per-episode roll of the activity."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from placecell_research.analysis import shift_nulls
from placecell_research.numerics.rate_map_kernels import (
    compute_spatial_bin_assignments,
    skaggs_spatial_information,
)


def _reference_null(activity, positions, valid, selected, sigma):
    episodes = [
        episode[mask][:, selected]
        for episode, mask in zip(activity, valid, strict=False)
        if mask.any()
    ]
    lengths = np.array([len(episode) for episode in episodes])
    bins, *_ = compute_spatial_bin_assignments(
        positions[valid], num_bins_x=4, num_bins_y=3, bounds=((0, 1), (0, 1))
    )
    occupancy = np.bincount(bins, minlength=12).reshape(3, 4).astype(np.float32)
    if sigma:
        occupancy = gaussian_filter(occupancy, sigma=sigma)
    safe = np.where(occupancy >= 1e-6, occupancy, np.nan)
    rng = np.random.default_rng(7)
    scores = np.full((7, activity.shape[-1]), np.nan, dtype=np.float32)
    for shuffle in range(7):
        offsets = shift_nulls.draw_circular_shift_offsets(lengths, rng, 0.05)
        rolled = np.concatenate(
            [
                np.roll(episode, offset, axis=0)
                for episode, offset in zip(episodes, offsets, strict=False)
            ]
        )
        sums = np.zeros((12, selected.sum()), dtype=np.float64)
        np.add.at(sums, bins, rolled)
        maps = sums.T.astype(np.float32).reshape(-1, 3, 4)
        if sigma:
            maps = gaussian_filter(maps, sigma=(0, sigma, sigma))
        scores[shuffle, selected] = skaggs_spatial_information(maps / safe[None], occupancy)
    return scores


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("sigma", [0, 0.3])
@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("density", [0.03, 1.0])
def test_null_matches_rolled_activity(monkeypatch, workers, sigma, signed, density):
    rng = np.random.default_rng(41)
    activity = rng.normal(size=(5, 257, 9)).astype(np.float32)
    if not signed:
        activity = np.maximum(activity, 0)
    activity[rng.random(activity.shape) >= density] = 0
    activity[..., 1] = 0
    positions = rng.uniform(size=(5, 257, 2)).astype(np.float32)
    valid = rng.random((5, 257)) > 0.1
    valid[0] = False
    valid[1] = False
    valid[1, 0] = True
    selected = np.arange(9) % 3 != 0
    expected = _reference_null(activity, positions, valid, selected, sigma)
    monkeypatch.setenv("PLACECELL_ANALYSIS_WORKERS", str(workers))
    actual = shift_nulls.circular_shift_spatial_information_null(
        np.asfortranarray(activity),
        positions,
        valid,
        num_bins_x=4,
        num_bins_y=3,
        smoothing_sigma=sigma,
        min_occupancy=1e-6,
        bounds=((0, 1), (0, 1)),
        num_shuffles=7,
        rng_seed=7,
        unit_mask=selected,
    )
    np.testing.assert_array_equal(actual, expected)
