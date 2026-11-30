"""Decision-directed Wiener filter: removes noise from a speech recording.

THE IDEA IN THREE SENTENCES
  1. Cut the sound into short 32 ms frames and measure, for each frame, the energy at each
     frequency: this gives a time x frequency grid (the spectrogram).
  2. In each cell of the grid, ask: "does speech dominate the noise here?"
     If so, keep the cell (gain close to 1); if not, attenuate it (gain close to 0).
  3. Overlap-add the frames back into a sound.

WHAT THE FILTER ASSUMES
  The file starts with 0.5 s of noise ALONE (built into the experiment). The noise is measured on
  this lead-in and then assumed constant: true for stationary noise (SSN), less so for babble.
  This is precisely the limitation of a classical filter that the paper tests.

REFERENCES
  Ephraim & Malah (1984): decision-directed estimate of the a priori signal-to-noise ratio.
  Scalart & Vieira Filho (1996): Wiener gain built on this estimate.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft

# ---- Settings (fixed before the measurements, never tuned on the results) ----
FRAME = 512  # frame length: 512 samples = 32 ms at 16 kHz
HOP = 128  # hop of 128 samples (8 ms): frames overlap by 75 %
ALPHA = 0.98  # weight given to the speech estimate of the previous frame
XI_MIN = 10 ** (-25 / 10)  # floor of the estimated speech-to-noise ratio (-25 dB), avoids a gain of exactly 0


def estimate_noise(power: np.ndarray, fs: int, lead_s: float) -> np.ndarray:
    """Average noise power at each frequency, measured on the noise-only lead-in.

    power: array (frequencies x frames) of |Y|^2.
    The first 2 frames are skipped: they extend before the start of the file (zero-padded).
    """
    last = int((lead_s * fs - FRAME // 2) // HOP)  # last frame lying entirely inside the lead-in
    return power[:, 2 : last + 1].mean(axis=1)


def wiener_gains(Y: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Gain to apply (between 0 and 1) for each (frequency, frame) cell.

    Y    : complex spectrogram of the noisy signal (frequencies x frames)
    noise: noise power per frequency, vector of size (frequencies)
    """
    power = np.abs(Y) ** 2
    gains = np.zeros_like(power)
    prev_speech = np.zeros(Y.shape[0])  # speech power estimated in the previous frame
    for t in range(Y.shape[1]):
        # a posteriori SNR: how many times the current frame exceeds the noise alone
        snr_post = power[:, t] / noise
        # a priori SNR, "how much speech dominates the noise": two cues blended (decision-directed)
        #   - cue 1: the speech found in the previous frame (stable)
        #   - cue 2: what the current frame suggests (reactive): snr_post - 1, never negative
        snr_prio = ALPHA * prev_speech / noise + (1 - ALPHA) * np.maximum(snr_post - 1, 0)
        snr_prio = np.maximum(snr_prio, XI_MIN)
        # Wiener gain: close to 1 when speech dominates, close to 0 when noise dominates
        gains[:, t] = snr_prio / (1 + snr_prio)
        # keep the speech power the filter just let through, for the next frame
        prev_speech = (gains[:, t] ** 2) * power[:, t]
    return gains


def spectrogram(x: np.ndarray, fs: int) -> np.ndarray:
    """Complex STFT (frequencies x frames), Hann windows of FRAME samples, hop HOP."""
    _, _, Y = stft(x, fs, window='hann', nperseg=FRAME, noverlap=FRAME - HOP, boundary='zeros', padded=True)
    return Y


def overlap_add(Y: np.ndarray, fs: int, length: int) -> np.ndarray:
    """Inverse of spectrogram(): overlap-add of the frames, cut to length samples."""
    _, x = istft(Y, fs, window='hann', nperseg=FRAME, noverlap=FRAME - HOP, boundary=True)
    return x[:length]


def wiener(x: np.ndarray, fs: int = 16000, lead_s: float = 0.5) -> np.ndarray:
    """Denoise x (which starts with 0.5 s of noise alone). Returns a signal of the same length."""
    Y = spectrogram(x, fs)  # 1. split: time x frequency grid
    noise = estimate_noise(np.abs(Y) ** 2, fs, lead_s)  # 2. measure the noise on the lead-in
    G = wiener_gains(Y, noise)  # 3. one gain per cell
    return overlap_add(G * Y, fs, len(x))  # 4. apply the gain (noisy phase kept) and resynthesize
