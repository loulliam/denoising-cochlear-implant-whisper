"""Run the evaluation grid: vocoder + Whisper + WER, one CSV row per sentence and condition.

Output: <exp>/results_<model>.csv (columns: model, cond, treat, N, id, S, D, I, Nw, hyp; N = 0 means unvocoded).
Resumable: conditions already in the CSV are skipped. Order: quiet -> core (+5 dB) -> extended (+10, 0 dB).
The Whisper model is downloaded into <exp>/../data. Evaluation environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import jiwer
from whisper_normalizer.english import EnglishTextNormalizer

from common import CHANNELS, TREATMENTS, heard_signal, load_signal, load_whisper, transcribe

SMOKE = {
    ('quiet', 'none', 0),
    ('quiet', 'none', 8),
    ('ssn_+5', 'none', 8),
    ('ssn_+5', 'dfn3', 8),
    ('ssn_+5', 'none', 0),
    ('ssn_+5', 'dfn3', 0),
}


def conditions(core: bool, smoke: bool) -> list[tuple[str, str, int]]:
    """The (condition, treatment, N) triples of the grid, in running order."""
    grid = [('quiet', 'none', n) for n in (0, *CHANNELS)]
    for snr in (5,) if core else (5, 10, 0):
        for noise in ('ssn', 'babble'):
            for treat in TREATMENTS:
                for n in (8, 0, 4, 6, 12, 16, 22):  # 8 channels and unvocoded first
                    grid.append((f'{noise}_{snr:+d}', treat, n))
    if smoke:
        grid = [c for c in grid if c in SMOKE]
    return grid


def score(ref: str, hyp: str) -> tuple[int, int, int]:
    """Substitutions, deletions, insertions. An empty hypothesis counts as every word deleted."""
    if not hyp.strip():
        return 0, len(ref.split()), 0
    o = jiwer.process_words(ref, hyp)
    return o.substitutions, o.deletions, o.insertions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('exp', help='experiment folder written by prep_data.py')
    parser.add_argument('model', help='Whisper model name, e.g. small.en or base.en')
    parser.add_argument('--core', action='store_true', help='only the core block (quiet + both noises at +5 dB)')
    parser.add_argument('--smoke', action='store_true', help='a 6-condition subset, to check the setup quickly')
    args = parser.parse_args()

    with open(f'{args.exp}/manifest.json') as f:
        manifest = json.load(f)
    norm = EnglishTextNormalizer()
    out = f'{args.exp}/results_{args.model}{"_smoke" if args.smoke else ""}.csv'
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {(r['cond'], r['treat'], int(r['N'])) for r in csv.DictReader(f)}
    model = load_whisper(args.model, args.exp)

    t_all = time.time()
    with open(out, 'a', newline='') as f:
        writer = csv.writer(f)
        if not done:
            writer.writerow(['model', 'cond', 'treat', 'N', 'id', 'S', 'D', 'I', 'Nw', 'hyp'])
        for cond, treat, n in conditions(args.core, args.smoke):
            if (cond, treat, n) in done:
                continue
            signals = [load_signal(args.exp, cond, treat, m['id']) for m in manifest]
            if any(x is None for x in signals):
                print('missing, skipped:', cond, treat, n, flush=True)
                continue
            t0 = time.time()
            rows, errors, words = [], 0, 0
            for m, x in zip(manifest, signals):
                hyp = norm(transcribe(model, heard_signal(x, n, m['id']), m['id']))
                ref = norm(m['text'])
                s, d, i = score(ref, hyp)
                nw = len(ref.split())
                rows.append([args.model, cond, treat, n, m['id'], s, d, i, nw, hyp])
                errors += s + d + i
                words += nw
            writer.writerows(rows)
            f.flush()
            wer = 100 * errors / words
            print(
                f'{args.model} {cond:11s} {treat:6s} N={n:2d}  WER={wer:5.1f} %  ({time.time() - t0:.0f} s)', flush=True
            )
    print('finished in', round(time.time() - t_all), 's')


if __name__ == '__main__':
    main()
