"""Statistical analysis of the grid. Usage: analyze.py <exp> <whisper model>      (evaluation environment)

Input  : <exp>/results_<model>.csv, written by run_grid.py (one row per sentence and condition).
Outputs: <exp>/analysis_<model>/
  wer.csv                  corpus WER of each condition, with its 95 % confidence interval
  contrasts.csv            WER differences between treatments; the 6 primary contrasts are flagged
  equivalent_channels.csv  "equivalent channels": how many vocoder channels a denoiser is worth
Randomness is only used by the bootstrap, with a fixed seed: two runs give the same numbers.
The script also works on an incomplete CSV (grid still running): it analyses the finished conditions.
"""
import sys, os, csv
import numpy as np

EXP, MODEL = sys.argv[1], sys.argv[2]
OUT = f'{EXP}/analysis_{MODEL}'
B = 10_000                       # number of bootstrap resamples
SEED = 20261117
CHANNELS = [4, 6, 8, 12, 16, 22] # vocoder N values (N = 0 means "unvocoded": not part of the curves)
FLAT = 10.0                      # if WER(4 ch) - WER(22 ch) < 10 points the curve is "flat": N_eq undefined
TREATMENTS = ['none', 'wiener', 'dfn3']
PAIRS = [('wiener', 'none'), ('dfn3', 'none'), ('dfn3', 'wiener')]   # diff = WER(1st) - WER(2nd): negative = 1st helps

# ---- 1. Read the results: for each condition, the error count of each sentence ----
# A condition = (noise_SNR, treatment, N), e.g. ('ssn_+5', 'dfn3', 8).
rows = list(csv.DictReader(open(f'{EXP}/results_{MODEL}.csv')))
sentences = sorted({r['id'] for r in rows})                # the 60 sentences, always in the same order
index = {p: i for i, p in enumerate(sentences)}
errors, words = {}, np.zeros(len(sentences))
for r in rows:
    c = (r['cond'], r['treat'], int(r['N']))
    errors.setdefault(c, np.full(len(sentences), np.nan))
    # errors of a sentence = substitutions + deletions + insertions
    errors[c][index[r['id']]] = int(r['S']) + int(r['D']) + int(r['I'])
    words[index[r['id']]] = int(r['Nw'])                   # words in the reference sentence (same everywhere)
assert len(sentences) == 60, len(sentences)
assert all(not np.isnan(e).any() for e in errors.values()), 'incomplete condition in the CSV'

# ---- 2. Bootstrap resamples, drawn once and shared by all conditions ----
# One resample = 60 sentences drawn at random WITH replacement among the 60: some appear twice, others not at all.
# weights[b, i] = number of times sentence i is drawn in resample b. Because the SAME resamples are used for every
# condition, a difference between two treatments is always measured on the same sentences: this pairing removes
# the variability due to the choice of sentences (some are harder than others).
rng = np.random.default_rng(SEED)
n = len(sentences)
sentence_weights = rng.multinomial(n, np.full(n, 1 / n), size=B)          # B x 60 array
# Speaker-level variant (sensitivity analysis): draw 10 speakers with replacement and keep their 6 sentences.
# More conservative, because sentences of the same speaker are alike: they are not independent.
speakers = sorted({p.split('-')[0] for p in sentences})
speaker_draws = rng.multinomial(len(speakers), np.full(len(speakers), 1 / len(speakers)), size=B)
speaker_weights = speaker_draws[:, [speakers.index(p.split('-')[0]) for p in sentences]]   # B x 60


def corpus_wer(e):
    """Corpus WER in %: total errors / total words (not the mean of per-sentence WERs)."""
    return 100 * e.sum() / words.sum()


def resampled_wer(e, weights):
    """The corpus WER recomputed in each of the B resamples: a vector of B values."""
    return 100 * (weights @ e) / (weights @ words)


def ci95(values):
    """95 % confidence interval: the central 95 % of the values (2.5 % cut on each side).
    'inverted_cdf' always returns an actually drawn value: it also works with the infinite values of N_eq."""
    return np.quantile(values, [0.025, 0.975], method='inverted_cdf')


def sort_key(c):
    """Display order: quiet first, then +5, +10, 0 dB; SSN before babble; none, Wiener, DFN3; increasing N."""
    cond, t, N = c
    if cond == 'quiet':
        return (0, 0, 0, 0, N)
    noise, snr = cond.split('_')
    return (1, ['+5', '+10', '+0'].index(snr), ['ssn', 'babble'].index(noise), TREATMENTS.index(t), N)


conditions = sorted(errors, key=sort_key)
noises = sorted({c[0] for c in conditions if c[0] != 'quiet'}, key=lambda b: sort_key((b, 'none', 0)))
os.makedirs(OUT, exist_ok=True)

# ---- 3. WER of each condition, with its confidence interval ----
with open(f'{OUT}/wer.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['cond', 'treat', 'N', 'wer', 'ci_low', 'ci_high'])
    for c in conditions:
        low, high = ci95(resampled_wer(errors[c], sentence_weights))
        w.writerow([*c, f'{corpus_wer(errors[c]):.1f}', f'{low:.1f}', f'{high:.1f}'])

# ---- 4. Contrasts: by how many points a treatment changes the WER, on the same sentences ----
primary_rows = []
with open(f'{OUT}/contrasts.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['cond', 'N', 'comparison', 'diff', 'ci_low', 'ci_high', 'ci_spk_low', 'ci_spk_high', 'primary'])
    for cond in noises:
        for N in [0] + CHANNELS:
            for a, b in PAIRS:
                if (cond, a, N) not in errors or (cond, b, N) not in errors:
                    continue
                ea, eb = errors[(cond, a, N)], errors[(cond, b, N)]
                diff = corpus_wer(ea) - corpus_wer(eb)
                low, high = ci95(resampled_wer(ea, sentence_weights) - resampled_wer(eb, sentence_weights))
                slow, shigh = ci95(resampled_wer(ea, speaker_weights) - resampled_wer(eb, speaker_weights))
                primary = cond.endswith('_+5') and N == 8            # fixed before the measurements
                row = [cond, N, f'{a}-{b}', f'{diff:+.1f}', f'{low:+.1f}', f'{high:+.1f}',
                       f'{slow:+.1f}', f'{shigh:+.1f}', 'yes' if primary else '']
                w.writerow(row)
                if primary:
                    primary_rows.append(row)


# ---- 5. Equivalent channels: how many channels would be needed WITHOUT a denoiser to do as well ----
def n_equivalent(curve, target):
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
            t = (high - target) / (high - low)               # 0 at the start of the segment, 1 at its end
            return 2 ** (x[k] + t * (x[k + 1] - x[k]))
    return np.inf


def fmt(v):
    return 'undefined' if np.isnan(v) else '< 4' if v == -np.inf else '> 22' if v == np.inf else f'{v:.1f}'


eq_primary = []
with open(f'{OUT}/equivalent_channels.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['cond', 'treat', 'N0', 'wer', 'n_eq', 'ci_low', 'ci_high'])
    for cond in noises:
        if any((cond, 'none', N) not in errors for N in CHANNELS):
            continue                                         # reference curve not complete yet
        curve_e = [errors[(cond, 'none', N)] for N in CHANNELS]
        curve = [corpus_wer(e) for e in curve_e]
        flat = curve[0] - curve[-1] < FLAT
        # the curve recomputed in each resample (same sentences as the target: joint bootstrap)
        curves_b = np.stack([resampled_wer(e, sentence_weights) for e in curve_e], axis=1)   # B x 6
        for t in ('wiener', 'dfn3'):
            for N0 in CHANNELS:
                if (cond, t, N0) not in errors:
                    continue
                target = corpus_wer(errors[(cond, t, N0)])
                if flat:
                    neq = low = high = np.nan
                else:
                    neq = n_equivalent(curve, target)
                    targets_b = resampled_wer(errors[(cond, t, N0)], sentence_weights)
                    low, high = ci95(np.array([n_equivalent(curves_b[b], targets_b[b]) for b in range(B)]))
                w.writerow([cond, t, N0, f'{target:.1f}', f'{neq:.2f}', f'{low:.2f}', f'{high:.2f}'])
                if N0 == 8:
                    eq_primary.append((cond, t, neq, low, high))

# ---- 6. Readable summary ----
print(f'{len(conditions)} conditions analysed ({MODEL}), {B} bootstrap resamples, outputs in {OUT}/')
print('\nPrimary contrasts (8 channels, +5 dB): WER difference in points [95 % CI sentences] [95 % CI speakers]')
for cond, N, comp, d, l1, h1, l2, h2, _ in primary_rows:
    print(f'  {cond:9s} {comp:12s} {d:>6s}  [{l1}, {h1}]  [{l2}, {h2}]')
print('\nEquivalent channels at 8 channels: N_eq [95 % CI]')
for cond, t, neq, low, high in eq_primary:
    print(f'  {cond:10s} {t:6s}  {fmt(neq):>10s}  [{fmt(low)}, {fmt(high)}]')
