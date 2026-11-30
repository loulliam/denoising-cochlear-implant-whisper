"""Statistical analysis of the grid (evaluation environment).

Input  : <exp>/results_<model>.csv, written by run_grid.py (one row per sentence and condition).
Outputs: <exp>/analysis_<model>/
  wer.csv                  corpus WER of each condition, with its 95% confidence interval
  contrasts.csv            WER differences between treatments; the 6 primary contrasts are flagged
  equivalent_channels.csv  "equivalent channels": how many vocoder channels a denoiser is worth
Randomness is only used by the bootstrap, with a fixed seed: two runs give the same numbers.
The script also works on an incomplete CSV (grid still running): it analyzes the finished conditions.
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from common import CHANNELS, TREATMENTS  # N = 0 ("unvocoded") is not part of the channel curves

B = 10_000  # number of bootstrap resamples
SEED = 20261117
FLAT = 10.0  # if WER(4 ch) - WER(22 ch) < 10 points the curve is "flat": N_eq undefined
PAIRS = [('wiener', 'none'), ('dfn3', 'none'), ('dfn3', 'wiener')]  # diff = WER(1st) - WER(2nd): < 0 = 1st helps

Condition = tuple[str, str, int]  # (noise_SNR, treatment, N), e.g. ('ssn_+5', 'dfn3', 8)


def read_errors(path: str) -> tuple[list[str], dict[Condition, np.ndarray], np.ndarray]:
    """Sentence ids, errors per condition and sentence (S + D + I), and words per reference sentence."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    sentences = sorted({r['id'] for r in rows})  # the 60 sentences, always in the same order
    index = {s: i for i, s in enumerate(sentences)}
    errors, words = {}, np.zeros(len(sentences))
    for r in rows:
        c = (r['cond'], r['treat'], int(r['N']))
        errors.setdefault(c, np.full(len(sentences), np.nan))
        errors[c][index[r['id']]] = int(r['S']) + int(r['D']) + int(r['I'])
        words[index[r['id']]] = int(r['Nw'])  # words in the reference sentence (same everywhere)
    assert len(sentences) == 60, len(sentences)
    assert all(not np.isnan(e).any() for e in errors.values()), 'incomplete condition in the CSV'
    return sentences, errors, words


def bootstrap_weights(sentences: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap resamples, drawn once and shared by all conditions (B x 60 arrays of draw counts).

    One resample = 60 sentences drawn at random WITH replacement among the 60: some appear twice, others not at all.
    weights[b, i] = number of times sentence i is drawn in resample b. Because the SAME resamples are used for every
    condition, a difference between two treatments is always measured on the same sentences: this pairing removes
    the variability due to the choice of sentences (some are harder than others).
    Speaker-level variant (sensitivity analysis): draw 10 speakers with replacement and keep their 6 sentences.
    More conservative, because sentences of the same speaker are alike: they are not independent.
    """
    rng = np.random.default_rng(SEED)
    n = len(sentences)
    sentence_weights = rng.multinomial(n, np.full(n, 1 / n), size=B)
    speakers = sorted({s.split('-')[0] for s in sentences})
    speaker_draws = rng.multinomial(len(speakers), np.full(len(speakers), 1 / len(speakers)), size=B)
    speaker_weights = speaker_draws[:, [speakers.index(s.split('-')[0]) for s in sentences]]
    return sentence_weights, speaker_weights


def corpus_wer(e: np.ndarray, words: np.ndarray) -> float:
    """Corpus WER in %: total errors / total words (not the mean of per-sentence WERs)."""
    return 100 * e.sum() / words.sum()


def resampled_wer(e: np.ndarray, words: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The corpus WER recomputed in each of the B resamples: a vector of B values."""
    return 100 * (weights @ e) / (weights @ words)


def ci95(values: np.ndarray) -> np.ndarray:
    """95% confidence interval: the central 95% of the values (2.5% cut on each side).

    'inverted_cdf' always returns an actually drawn value: it also works with the infinite values of N_eq.
    """
    return np.quantile(values, [0.025, 0.975], method='inverted_cdf')


def n_equivalent(curve, target: float) -> float:
    """curve: WER without denoiser at 4, 6, 8, 12, 16, 22 channels; target: WER obtained with the denoiser.

    Between two measured values, a straight segment is drawn as a function of log2(N) (going from 4 to 8 channels
    counts as much as from 8 to 16). The first segment crossed by the target, starting from 4 channels, is used.
    Returns -inf if the target is worse than the curve at 4 channels (read "< 4"), +inf if it is better than at
    22 channels (read "> 22"): the curve is never extrapolated beyond what was measured.
    """
    x = np.log2(CHANNELS)
    if target > curve[0]:
        return -np.inf
    for k in range(len(CHANNELS) - 1):
        high, low = curve[k], curve[k + 1]
        if high >= target >= low and high > low:
            t = (high - target) / (high - low)  # 0 at the start of the segment, 1 at its end
            return 2 ** (x[k] + t * (x[k + 1] - x[k]))
    return np.inf


def fmt(v: float) -> str:
    """Readable value of N_eq."""
    if np.isnan(v):
        return 'undefined'
    if v == -np.inf:
        return '< 4'
    if v == np.inf:
        return '> 22'
    return f'{v:.1f}'


def sort_key(c: Condition) -> tuple:
    """Display order: quiet first, then +5, +10, 0 dB; SSN before babble; none, Wiener, DFN3; increasing N."""
    cond, treat, n = c
    if cond == 'quiet':
        return (0, 0, 0, 0, n)
    noise, snr = cond.split('_')
    return (1, ['+5', '+10', '+0'].index(snr), ['ssn', 'babble'].index(noise), TREATMENTS.index(treat), n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('exp', help='folder containing results_<model>.csv')
    parser.add_argument('model', help='Whisper model name, e.g. small.en')
    args = parser.parse_args()
    out = f'{args.exp}/analysis_{args.model}'

    sentences, errors, words = read_errors(f'{args.exp}/results_{args.model}.csv')
    sentence_weights, speaker_weights = bootstrap_weights(sentences)

    def wer(e):
        return corpus_wer(e, words)

    def boot(e, weights=sentence_weights):
        return resampled_wer(e, words, weights)

    conditions = sorted(errors, key=sort_key)
    noises = sorted({c[0] for c in conditions if c[0] != 'quiet'}, key=lambda cond: sort_key((cond, 'none', 0)))
    os.makedirs(out, exist_ok=True)

    # WER of each condition, with its confidence interval
    with open(f'{out}/wer.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['cond', 'treat', 'N', 'wer', 'ci_low', 'ci_high'])
        for c in conditions:
            low, high = ci95(boot(errors[c]))
            w.writerow([*c, f'{wer(errors[c]):.1f}', f'{low:.1f}', f'{high:.1f}'])

    # Contrasts: by how many points a treatment changes the WER, on the same sentences
    primary_rows = []
    with open(f'{out}/contrasts.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['cond', 'N', 'comparison', 'diff', 'ci_low', 'ci_high', 'ci_spk_low', 'ci_spk_high', 'primary'])
        for cond in noises:
            for n in (0, *CHANNELS):
                for a, b in PAIRS:
                    if (cond, a, n) not in errors or (cond, b, n) not in errors:
                        continue
                    ea, eb = errors[(cond, a, n)], errors[(cond, b, n)]
                    low, high = ci95(boot(ea) - boot(eb))
                    spk_low, spk_high = ci95(boot(ea, speaker_weights) - boot(eb, speaker_weights))
                    primary = cond.endswith('_+5') and n == 8  # fixed before the measurements
                    row = [
                        cond,
                        n,
                        f'{a}-{b}',
                        f'{wer(ea) - wer(eb):+.1f}',
                        f'{low:+.1f}',
                        f'{high:+.1f}',
                        f'{spk_low:+.1f}',
                        f'{spk_high:+.1f}',
                        'yes' if primary else '',
                    ]
                    w.writerow(row)
                    if primary:
                        primary_rows.append(row)

    # Equivalent channels: how many channels would be needed WITHOUT a denoiser to do as well
    eq_primary = []
    with open(f'{out}/equivalent_channels.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['cond', 'treat', 'N0', 'wer', 'n_eq', 'ci_low', 'ci_high'])
        for cond in noises:
            if any((cond, 'none', n) not in errors for n in CHANNELS):
                continue  # reference curve not complete yet
            curve_errors = [errors[(cond, 'none', n)] for n in CHANNELS]
            curve = [wer(e) for e in curve_errors]
            flat = curve[0] - curve[-1] < FLAT
            # the curve recomputed in each resample (same sentences as the target: joint bootstrap), B x 6
            curves_b = np.stack([boot(e) for e in curve_errors], axis=1)
            for treat in ('wiener', 'dfn3'):
                for n0 in CHANNELS:
                    if (cond, treat, n0) not in errors:
                        continue
                    target = wer(errors[(cond, treat, n0)])
                    if flat:
                        neq = low = high = np.nan
                    else:
                        neq = n_equivalent(curve, target)
                        targets_b = boot(errors[(cond, treat, n0)])
                        low, high = ci95(np.array([n_equivalent(curves_b[i], targets_b[i]) for i in range(B)]))
                    w.writerow([cond, treat, n0, f'{target:.1f}', f'{neq:.2f}', f'{low:.2f}', f'{high:.2f}'])
                    if n0 == 8:
                        eq_primary.append((cond, treat, neq, low, high))

    # Readable summary
    print(f'{len(conditions)} conditions analyzed ({args.model}), {B} bootstrap resamples, outputs in {out}/')
    print('\nPrimary contrasts (8 channels, +5 dB): WER difference in points [95% CI sentences] [95% CI speakers]')
    for cond, _, comp, d, l1, h1, l2, h2, _ in primary_rows:
        print(f'  {cond:9s} {comp:12s} {d:>6s}  [{l1}, {h1}]  [{l2}, {h2}]')
    print('\nEquivalent channels at 8 channels: N_eq [95% CI]')
    for cond, treat, neq, low, high in eq_primary:
        print(f'  {cond:10s} {treat:6s}  {fmt(neq):>10s}  [{fmt(low)}, {fmt(high)}]')


if __name__ == '__main__':
    main()
