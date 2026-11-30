"""Build the stimuli: 60 target sentences, speech-shaped noise, babble, and the noisy mixtures.

Input : the extracted LibriSpeech test-clean folder (its parent must contain SPEAKERS.TXT).
Output (in <exp>):
  targets/<id>.wav            the 60 target sentences (16 kHz, float32)
  mix/<noise>_<snr>/<id>.wav  0.5 s noise-only lead-in + noisy sentence (before any denoising)
  manifest.json               id, speaker, sex, text, duration, babble talkers
Fixed seed: every file is reproducible sample for sample. Evaluation environment.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import soundfile as sf

from common import FS, LEAD

SEED = 20261116
SNRS = (10, 5, 0)
SCALE = 0.05  # level at which signals are stored (RMS of the clean sentence)
SSN_FFT = 2**15  # FFT length of the speech-shaped noise


def read_speakers(raw: str) -> dict[str, str]:
    """Speaker id -> sex ('F' or 'M') for the 40 speakers of test-clean."""
    sex = {}
    with open(os.path.join(os.path.dirname(raw.rstrip('/')), 'SPEAKERS.TXT'), encoding='utf8') as f:
        for line in f:
            if line.startswith(';'):
                continue
            fields = [s.strip() for s in line.split('|')]
            if len(fields) >= 3 and fields[2] == 'test-clean':
                sex[fields[0]] = fields[1]
    assert len(sex) == 40, len(sex)
    return sex


def list_utterances(raw: str, speakers) -> dict[str, list[tuple[str, str, str, float]]]:
    """Speaker -> list of (id, text, path, duration).

    The random draws pick utterances by index, so the listing order must not depend on the filesystem: chapters are
    read in the order pinned in chapter_order.json (the order of the original run).
    """
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chapter_order.json')) as f:
        order = json.load(f)['order']
    utterances = {}
    for s in speakers:
        chapters = sorted(os.listdir(os.path.join(raw, s)))
        assert sorted(order.get(s, chapters)) == chapters, s
        utterances[s] = []
        for c in order.get(s, chapters):
            folder = os.path.join(raw, s, c)
            with open(os.path.join(folder, f'{s}-{c}.trans.txt'), encoding='utf8') as f:
                for line in f:
                    uid, text = line.strip().split(' ', 1)
                    path = os.path.join(folder, uid + '.flac')
                    utterances[s].append((uid, text, path, sf.info(path).duration))
    return utterances


def read_normalized(path: str) -> np.ndarray:
    """A LibriSpeech file at RMS 1 (the absolute level does not matter)."""
    x, fs = sf.read(path, dtype='float64')
    assert fs == FS
    return x / np.sqrt(np.mean(x**2))


class SpeechShapedNoise:
    """Noise with the long-term average spectrum of the target sentences and a random phase."""

    def __init__(self, sentences, rng: np.random.Generator):
        spectrum = np.zeros(SSN_FFT // 2 + 1)
        frames = 0
        for x in sentences:
            for start in range(0, len(x) - SSN_FFT + 1, SSN_FFT // 2):
                spectrum += np.abs(np.fft.rfft(x[start : start + SSN_FFT] * np.hanning(SSN_FFT))) ** 2
                frames += 1
        self.magnitude = np.sqrt(spectrum / frames)
        self.rng = rng

    def __call__(self, n_samples: int) -> np.ndarray:
        blocks = []
        while sum(len(b) for b in blocks) < n_samples:
            phase = np.exp(2j * np.pi * self.rng.random(len(self.magnitude)))
            blocks.append(np.fft.irfft(self.magnitude * phase, SSN_FFT))
        return np.concatenate(blocks)[:n_samples]


class Babble:
    """8 talkers (4 F + 4 M) drawn among the non-target speakers, utterances chained, equal RMS levels."""

    def __init__(self, female, male, utterances, rng: np.random.Generator):
        self.female, self.male, self.utterances, self.rng = female, male, utterances, rng
        self.cache = {}

    def load(self, path: str) -> np.ndarray:
        if path not in self.cache:
            x, _ = sf.read(path, dtype='float64')
            self.cache[path] = x / np.sqrt(np.mean(x**2))
        return self.cache[path]

    def __call__(self, n_samples: int) -> tuple[np.ndarray, list[str]]:
        talkers = list(self.rng.choice(self.female, 4, replace=False)) + list(
            self.rng.choice(self.male, 4, replace=False)
        )
        total = np.zeros(n_samples)
        for s in talkers:
            chunks = []
            while sum(len(c) for c in chunks) < n_samples:
                utterance = self.utterances[s][self.rng.integers(len(self.utterances[s]))]
                chunks.append(self.load(utterance[2]))
            y = np.concatenate(chunks)[:n_samples]
            total += y / np.sqrt(np.mean(y**2))
        return total, talkers


def mix(x: np.ndarray, noise: np.ndarray, snr: float) -> np.ndarray:
    """Noise lead-in + sentence + noise, the noise scaled to the SNR (global RMS over the span of the sentence)."""
    span = noise[LEAD : LEAD + len(x)]
    gain = np.sqrt(np.mean(x**2) / np.mean(span**2)) * 10 ** (-snr / 20)
    noise = noise * gain
    return np.concatenate([noise[:LEAD], x + noise[LEAD : LEAD + len(x)]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('raw', help='LibriSpeech/test-clean folder')
    parser.add_argument('exp', help='output folder')
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)

    sex = read_speakers(args.raw)
    utterances = list_utterances(args.raw, sex)

    # 10 target speakers (5 F, 5 M), 6 sentences of 4 to 12 s each
    female = sorted(s for s in sex if sex[s] == 'F')
    male = sorted(s for s in sex if sex[s] == 'M')
    target_speakers = list(rng.choice(female, 5, replace=False)) + list(rng.choice(male, 5, replace=False))
    manifest = []
    for s in target_speakers:
        candidates = [u for u in utterances[s] if 4.0 <= u[3] <= 12.0]
        for i in sorted(rng.choice(len(candidates), 6, replace=False)):
            uid, text, path, duration = candidates[i]
            manifest.append(dict(id=uid, speaker=s, sex=sex[s], text=text, path=path, dur=duration))
    assert len(manifest) == 60

    os.makedirs(f'{args.exp}/targets', exist_ok=True)
    targets = {}
    for m in manifest:
        targets[m['id']] = read_normalized(m['path'])
        sf.write(
            f'{args.exp}/targets/{m["id"]}.wav', (targets[m['id']] * SCALE).astype(np.float32), FS, subtype='FLOAT'
        )

    ssn = SpeechShapedNoise(targets.values(), rng)
    others = [s for s in sex if s not in target_speakers]
    babble = Babble([s for s in others if sex[s] == 'F'], [s for s in others if sex[s] == 'M'], utterances, rng)
    for m in manifest:
        x = targets[m['id']]
        n_samples = LEAD + len(x)
        noises = {'ssn': ssn(n_samples)}
        noises['babble'], m['babble_speakers'] = babble(n_samples)
        for name, noise in noises.items():
            for snr in SNRS:  # the same noise sample at the three SNRs
                folder = f'{args.exp}/mix/{name}_{snr:+d}'
                os.makedirs(folder, exist_ok=True)
                y = (mix(x, noise, snr) * SCALE).astype(np.float32)
                sf.write(f'{folder}/{m["id"]}.wav', y, FS, subtype='FLOAT')

    for m in manifest:
        m.pop('path')
    with open(f'{args.exp}/manifest.json', 'w') as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    total = sum(m['dur'] for m in manifest)
    female_targets = [str(s) for s in target_speakers if sex[s] == 'F']
    male_targets = [str(s) for s in target_speakers if sex[s] == 'M']
    print(
        f'{len(manifest)} sentences, {total:.0f} s of audio ({total / len(manifest):.1f} s on average), '
        f'speakers F: {female_targets} M: {male_targets}'
    )


if __name__ == '__main__':
    main()
