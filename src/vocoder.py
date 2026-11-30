"""Noise vocoder: an acoustic simulation of cochlear implant processing (Shannon et al., 1995).

The signal is split into N band-pass channels spaced along the cochlea (Greenwood, 1990). In each channel only the
slow amplitude envelope is kept; it modulates band-limited noise, which discards the temporal fine structure
(pitch, harmonics), as an implant does. Shared by run_grid.py, demo_sounds.py and slide_figures.py.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert

FS = 16000


def greenwood_edges(n, fmin=188., fmax=7000.):
    """Edges of n bands equally spaced in cochlear place (human Greenwood map: A = 165.4, a = 2.1, k = 0.88)."""
    A, a, k = 165.4, 2.1, 0.88
    pos = lambda f: np.log10(f / A + k) / a
    return A * (10 ** (a * np.linspace(pos(fmin), pos(fmax), n + 1)) - k)


def vocode(x, n, seed, env_lp=160.):
    """n-channel noise vocoder. seed fixes the noise carrier, so that the same sentence always gets the same carrier.

    Per band: 3rd-order Butterworth band-pass (zero phase), Hilbert envelope smoothed by a 4th-order 160 Hz low-pass,
    modulating a band-limited white-noise carrier; each band is rescaled to the RMS of the original band.
    """
    r = np.random.default_rng(seed); edges = greenwood_edges(n)
    lp = butter(4, env_lp, 'low', fs=FS, output='sos'); out = np.zeros_like(x)
    for lo, hi in zip(edges[:-1], edges[1:]):
        bp = butter(3, [lo, hi], 'bandpass', fs=FS, output='sos')
        band = sosfiltfilt(bp, x)
        env = np.maximum(sosfiltfilt(lp, np.abs(hilbert(band))), 0)
        y = sosfiltfilt(bp, env * sosfiltfilt(bp, r.standard_normal(len(x))))
        out += y * np.sqrt(np.mean(band ** 2) / (np.mean(y ** 2) + 1e-20))
    return out


def carrier_seed(uid):
    """Carrier seed of a sentence, derived from its LibriSpeech id (e.g. '1188-133604-0010')."""
    return int(uid.replace('-', '')) % 2**32
