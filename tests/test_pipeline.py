"""Unit tests of the components implemented for this study: Wiener filter, vocoder, equivalent channels."""

import numpy as np
import pytest

from analyze import CHANNELS, n_equivalent
from vocoder import FS, greenwood_edges, vocode
from wiener import overlap_add, spectrogram, wiener

rng = np.random.default_rng(0)


def test_stft_is_transparent():
    """With a gain of 1 everywhere, analysis + overlap-add gives the signal back."""
    x = rng.standard_normal(FS)
    assert np.max(np.abs(overlap_add(spectrogram(x, FS), FS, len(x)) - x)) < 1e-9


def test_wiener_attenuates_stationary_noise():
    """On stationary noise alone, the filter keeps the length and removes most of the energy after the lead-in."""
    x = rng.standard_normal(2 * FS)
    y = wiener(x, FS, lead_s=0.5)
    assert len(y) == len(x)
    assert np.mean(y[FS:] ** 2) < 0.1 * np.mean(x[FS:] ** 2)


def test_greenwood_edges():
    edges = greenwood_edges(8)
    assert len(edges) == 9
    assert edges[0] == pytest.approx(188) and edges[-1] == pytest.approx(7000)
    assert np.all(np.diff(edges) > 0) and np.all(np.diff(np.diff(edges)) > 0)  # bands widen with frequency


def test_vocoder_keeps_length_and_level_and_is_seeded():
    x = rng.standard_normal(FS)
    y = vocode(x, 8, seed=1)
    assert len(y) == len(x)
    assert np.sqrt(np.mean(y**2)) == pytest.approx(np.sqrt(np.mean(x**2)), rel=0.2)
    assert np.array_equal(y, vocode(x, 8, seed=1))
    assert not np.array_equal(y, vocode(x, 8, seed=2))


def test_equivalent_channels():
    curve = [80, 60, 40, 30, 25, 20]  # WER without denoiser at 4, 6, 8, 12, 16, 22 channels
    assert n_equivalent(curve, 90) == -np.inf  # worse than 4 channels: "< 4"
    assert n_equivalent(curve, 10) == np.inf  # better than 22 channels: "> 22", never extrapolated
    for n, wer in zip(CHANNELS, curve):
        assert n_equivalent(curve, wer) == pytest.approx(n)
    assert n_equivalent(curve, 50) == pytest.approx(2 ** ((np.log2(6) + np.log2(8)) / 2))  # log-linear midpoint
