"""Sanity checks of the Wiener filter: (1) it is transparent when the gain is 1, (2) how much it improves the SNR.

Usage: check_wiener.py <exp>

To measure the output SNR without knowing the "residual" noise, the SAME gains are applied separately to the clean
speech and to the noise (both are known: mixture = noise lead-in + speech + noise): "shadow filtering".
"""
import sys, json, glob, os
import numpy as np, soundfile as sf
from wiener import spectrogram, overlap_add, estimate_noise, wiener_gains

EXP = sys.argv[1]; FS = 16000; LEAD = 8000
man = json.load(open(f'{EXP}/manifest.json'))

# (1) perfect reconstruction when the gain is 1
x, _ = sf.read(f"{EXP}/targets/{man[0]['id']}.wav", dtype='float64')
y = overlap_add(spectrogram(x, FS), FS, len(x))
print(f'(1) reconstruction error (gain = 1): {np.max(np.abs(x - y)):.2e} (should be ~1e-9 or less)')

# (2) signal-to-noise ratio improvement
def snr(speech, noise): return 10 * np.log10(np.sum(speech ** 2) / np.sum(noise ** 2))
print('(2) mean SNR over 60 sentences (dB)    input -> output')
for cond in sorted(os.path.basename(d) for d in glob.glob(f'{EXP}/mix/*')):
    before, after = [], []
    for m in man:
        speech, _ = sf.read(f"{EXP}/targets/{m['id']}.wav", dtype='float64')
        speech = np.concatenate([np.zeros(LEAD), speech])
        mixture, _ = sf.read(f"{EXP}/mix/{cond}/{m['id']}.wav", dtype='float64')
        noise = mixture - speech
        Y = spectrogram(mixture, FS)
        G = wiener_gains(Y, estimate_noise(np.abs(Y) ** 2, FS, 0.5))
        s2 = overlap_add(G * spectrogram(speech, FS), FS, len(mixture))
        n2 = overlap_add(G * spectrogram(noise, FS), FS, len(mixture))
        before.append(snr(speech[LEAD:], noise[LEAD:])); after.append(snr(s2[LEAD:], n2[LEAD:]))
    print(f'    {cond:12s}  {np.mean(before):+5.1f} -> {np.mean(after):+5.1f}  (gain {np.mean(after)-np.mean(before):+.1f} dB)')
