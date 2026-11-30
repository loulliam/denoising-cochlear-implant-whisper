"""Noise vocoder: an acoustic simulation of cochlear implant processing (Shannon et al., 1995).

The signal is split into N band-pass channels spaced along the cochlea (Greenwood, 1990). In each channel only the
slow amplitude envelope is kept; it modulates band-limited noise, which discards the temporal fine structure
(pitch, harmonics), as an implant does.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

FS = 16000

# Human Greenwood map: f = A (10^(a x) - k), x = relative position along the cochlea
GREENWOOD_A, GREENWOOD_SLOPE, GREENWOOD_K = 165.4, 2.1, 0.88


def cochlear_position(f: np.ndarray | float) -> np.ndarray | float:
    """Inverse Greenwood map: relative place along the cochlea of frequency f (Hz)."""
    return np.log10(f / GREENWOOD_A + GREENWOOD_K) / GREENWOOD_SLOPE


def greenwood_edges(n: int, fmin: float = 188.0, fmax: float = 7000.0) -> np.ndarray:
    """Edges (Hz) of n bands equally spaced in cochlear place between fmin and fmax."""
    places = np.linspace(cochlear_position(fmin), cochlear_position(fmax), n + 1)
    return GREENWOOD_A * (10 ** (GREENWOOD_SLOPE * places) - GREENWOOD_K)


def vocode(x: np.ndarray, n: int, seed: int, env_lp: float = 160.0) -> np.ndarray:
    """n-channel noise vocoder. seed fixes the noise carrier, so that the same sentence always gets the same carrier.

    Per band: 3rd-order Butterworth band-pass (zero phase), Hilbert envelope smoothed by a 4th-order 160 Hz low-pass,
    modulating a band-limited white-noise carrier; each band is rescaled to the RMS of the original band.
    """
    rng = np.random.default_rng(seed)
    edges = greenwood_edges(n)
    lowpass = butter(4, env_lp, 'low', fs=FS, output='sos')
    out = np.zeros_like(x)
    for lo, hi in zip(edges[:-1], edges[1:]):
        bandpass = butter(3, [lo, hi], 'bandpass', fs=FS, output='sos')
        band = sosfiltfilt(bandpass, x)
        envelope = np.maximum(sosfiltfilt(lowpass, np.abs(hilbert(band))), 0)
        carrier = sosfiltfilt(bandpass, rng.standard_normal(len(x)))
        y = sosfiltfilt(bandpass, envelope * carrier)
        out += y * np.sqrt(np.mean(band**2) / (np.mean(y**2) + 1e-20))
    return out


def carrier_seed(uid: str) -> int:
    """Carrier seed of a sentence, derived from its LibriSpeech id (e.g. '1188-133604-0010')."""
    return int(uid.replace('-', '')) % 2**32
