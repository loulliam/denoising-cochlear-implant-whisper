"""Demo sounds for the talk: one sentence, exactly as Whisper heard it in the grid.

Writes in <exp>/demo/<id>/:
  01_clean.wav ... 10_babble+5_none_8ch.wav   10 sounds, WAV 16 kHz, 16-bit PCM (plays in any slide software)
  transcriptions.txt                          the reference, then for each sound Whisper's text and its errors,
                                              read from results_small.en.csv
The signals are built by the same functions as in run_grid.py (lead-in removed, same vocoder and carrier seed,
same level). --verify transcribes each sound again with small.en and checks that the text is identical to the one
in the CSV: proof that the demo sounds are those Whisper heard. Evaluation environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
import soundfile as sf
from whisper_normalizer.english import EnglishTextNormalizer

from common import DEMO_SENTENCE, FS, LEVEL, heard_signal, load_signal, load_whisper, transcribe

# The sounds: (file name, condition, treatment, N). N = 0: unvocoded.
SOUNDS = [
    ('01_clean', 'quiet', 'none', 0),
    ('02_quiet_8ch', 'quiet', 'none', 8),
    ('03_ssn+5_none_unvocoded', 'ssn_+5', 'none', 0),
    ('04_ssn+5_wiener_unvocoded', 'ssn_+5', 'wiener', 0),
    ('05_ssn+5_dfn3_unvocoded', 'ssn_+5', 'dfn3', 0),
    ('06_ssn+5_none_8ch', 'ssn_+5', 'none', 8),
    ('07_ssn+5_wiener_8ch', 'ssn_+5', 'wiener', 8),
    ('08_ssn+5_dfn3_8ch', 'ssn_+5', 'dfn3', 8),
    ('09_babble+5_none_unvocoded', 'babble_+5', 'none', 0),
    ('10_babble+5_none_8ch', 'babble_+5', 'none', 8),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('exp', help='experiment folder (with results_small.en.csv)')
    parser.add_argument('sentence', nargs='?', default=DEMO_SENTENCE, help=f'sentence id (default {DEMO_SENTENCE})')
    parser.add_argument('--verify', action='store_true', help='transcribe the sounds again and compare with the grid')
    args = parser.parse_args()
    uid = args.sentence
    out = f'{args.exp}/demo/{uid}'
    os.makedirs(out, exist_ok=True)

    signals = {name: heard_signal(load_signal(args.exp, c, t, uid), n, uid) for name, c, t, n in SOUNDS}
    # All sounds have the same RMS level: this ratio is kept. If one sound exceeds full scale, ALL sounds are
    # lowered by the same factor, so that the listening comparison stays fair.
    peak = max(np.max(np.abs(s)) for s in signals.values())
    factor = min(1.0, 0.95 / peak)
    for name, s in signals.items():
        sf.write(f'{out}/{name}.wav', s * factor, FS, subtype='PCM_16')

    # Whisper small.en transcriptions read from the grid CSV (no new computation)
    with open(f'{args.exp}/manifest.json') as f:
        sentence = next(m for m in json.load(f) if m['id'] == uid)
    with open(f'{args.exp}/results_small.en.csv') as f:
        grid = {(r['cond'], r['treat'], int(r['N'])): r for r in csv.DictReader(f) if r['id'] == uid}
    norm = EnglishTextNormalizer()
    ref = norm(sentence['text'])
    lines = [
        f'Sentence {uid} ({sentence["sex"]}, {sentence["dur"]:.1f} s), {len(ref.split())} words',
        f'Reference: {ref}',
        f'Level: RMS {LEVEL} x {factor:.3f} (max peak {peak:.3f})',
        '',
    ]
    for name, c, t, n in SOUNDS:
        r = grid[(c, t, n)]
        errors = int(r['S']) + int(r['D']) + int(r['I'])
        lines.append(f'{name}.wav : {errors} errors (S {r["S"]}, D {r["D"]}, I {r["I"]}) | {r["hyp"]}')
    with open(f'{out}/transcriptions.txt', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\n{len(SOUNDS)} sounds written to {out}/')

    if args.verify:
        # Transcribe each sound again (float signal, before 16-bit conversion), with the settings of run_grid.py
        model = load_whisper('small.en', args.exp)
        identical = 0
        for name, c, t, n in SOUNDS:
            hyp = norm(transcribe(model, signals[name], uid))
            same = hyp == grid[(c, t, n)]['hyp']
            identical += same
            print(f'{"identical" if same else "DIFFERENT"}: {name} | {hyp}')
        print(f'verification: {identical}/{len(SOUNDS)} transcriptions identical to those of the grid')


if __name__ == '__main__':
    main()
