"""Sanity checks of the Wiener filter: (1) it is transparent when the gain is 1, (2) how much it improves the SNR.

To measure the output SNR without knowing the "residual" noise, the SAME gains are applied separately to the clean
speech and to the noise (both are known: mixture = noise lead-in + speech + noise): "shadow filtering".
Evaluation environment.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import soundfile as sf

from common import FS, LEAD
from wiener import estimate_noise, overlap_add, spectrogram, wiener_gains


def snr_db(speech: np.ndarray, noise: np.ndarray) -> float:
    return 10 * np.log10(np.sum(speech**2) / np.sum(noise**2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('exp', help='experiment folder written by prep_data.py')
    args = parser.parse_args()
    with open(f'{args.exp}/manifest.json') as f:
        manifest = json.load(f)

    # (1) perfect reconstruction when the gain is 1
    x, _ = sf.read(f'{args.exp}/targets/{manifest[0]["id"]}.wav', dtype='float64')
    y = overlap_add(spectrogram(x, FS), FS, len(x))
    print(f'(1) reconstruction error (gain = 1): {np.max(np.abs(x - y)):.2e} (should be ~1e-9 or less)')

    # (2) signal-to-noise ratio improvement
    print('(2) mean SNR over 60 sentences (dB)    input -> output')
    for cond in sorted(os.path.basename(d) for d in glob.glob(f'{args.exp}/mix/*')):
        before, after = [], []
        for m in manifest:
            speech, _ = sf.read(f'{args.exp}/targets/{m["id"]}.wav', dtype='float64')
            speech = np.concatenate([np.zeros(LEAD), speech])
            mixture, _ = sf.read(f'{args.exp}/mix/{cond}/{m["id"]}.wav', dtype='float64')
            noise = mixture - speech
            spec = spectrogram(mixture, FS)
            gains = wiener_gains(spec, estimate_noise(np.abs(spec) ** 2, FS, LEAD / FS))
            speech_out = overlap_add(gains * spectrogram(speech, FS), FS, len(mixture))
            noise_out = overlap_add(gains * spectrogram(noise, FS), FS, len(mixture))
            before.append(snr_db(speech[LEAD:], noise[LEAD:]))
            after.append(snr_db(speech_out[LEAD:], noise_out[LEAD:]))
        gain = np.mean(after) - np.mean(before)
        print(f'    {cond:12s}  {np.mean(before):+5.1f} -> {np.mean(after):+5.1f}  (gain {gain:+.1f} dB)')


if __name__ == '__main__':
    main()
