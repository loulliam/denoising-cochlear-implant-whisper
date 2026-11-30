"""Demo sounds for the talk: one sentence, exactly as Whisper heard it in the grid.

Usage: demo_sounds.py <exp> [sentence id] [--verify]      (default sentence: 1188-133604-0010; evaluation environment)
Writes in <exp>/demo/<id>/:
  01_clean.wav ... 10_babble+5_none_8ch.wav   10 sounds, WAV 16 kHz, 16-bit PCM (plays in any slide software)
  transcriptions.txt                          the reference, then for each sound Whisper's text and its errors,
                                              read from results_small.en.csv
The processing is that of run_grid.py: lead-in removed, same vocoder, same carrier seed, same level.
--verify transcribes each sound again with small.en, with the settings and seed of run_grid.py, and checks that the
text is identical to the one in the CSV: proof that the demo sounds are those Whisper heard.
"""
import sys, os, csv, json
import numpy as np, soundfile as sf
from vocoder import vocode, carrier_seed, FS

LEAD, LEVEL = 8000, 0.07                      # as in run_grid.py

# The sounds: (file name, condition, treatment, N). N = 0: unvocoded.
SOUNDS = [('01_clean', 'quiet', 'none', 0),
          ('02_quiet_8ch', 'quiet', 'none', 8),
          ('03_ssn+5_none_unvocoded', 'ssn_+5', 'none', 0),
          ('04_ssn+5_wiener_unvocoded', 'ssn_+5', 'wiener', 0),
          ('05_ssn+5_dfn3_unvocoded', 'ssn_+5', 'dfn3', 0),
          ('06_ssn+5_none_8ch', 'ssn_+5', 'none', 8),
          ('07_ssn+5_wiener_8ch', 'ssn_+5', 'wiener', 8),
          ('08_ssn+5_dfn3_8ch', 'ssn_+5', 'dfn3', 8),
          ('09_babble+5_none_unvocoded', 'babble_+5', 'none', 0),
          ('10_babble+5_none_8ch', 'babble_+5', 'none', 8)]


def heard_signal(exp, cond, treat, n, uid):
    """The signal exactly as run_grid.py gave it to Whisper (float64, RMS 0.07)."""
    if cond == 'quiet':
        p, trim = f'{exp}/targets/{uid}.wav', 0
    else:
        p = f'{exp}/mix/{cond}/{uid}.wav' if treat == 'none' else f'{exp}/{treat}/{cond}/{uid}.wav'; trim = LEAD
    x, fs = sf.read(p, dtype='float64'); assert fs == FS
    x = x[trim:]                                                     # lead-in removed
    if n: x = vocode(x, n, seed=carrier_seed(uid))                   # same carrier seed
    return x / np.sqrt(np.mean(x ** 2)) * LEVEL                      # same level


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    EXP = args[0]
    UID = args[1] if len(args) > 1 else '1188-133604-0010'
    out = f'{EXP}/demo/{UID}'
    os.makedirs(out, exist_ok=True)

    signals = {name: heard_signal(EXP, c, t, n, UID) for name, c, t, n in SOUNDS}
    # All sounds have the same RMS level (0.07): this ratio is kept. If one sound exceeds full scale, ALL sounds are
    # lowered by the same factor, so that the listening comparison stays fair.
    peak = max(np.max(np.abs(s)) for s in signals.values())
    factor = min(1.0, 0.95 / peak)
    for name, s in signals.items():
        sf.write(f'{out}/{name}.wav', s * factor, FS, subtype='PCM_16')

    # Whisper small.en transcriptions read from the grid CSV (no new computation)
    man = {m['id']: m for m in json.load(open(f'{EXP}/manifest.json'))}
    csv_rows = {(r['cond'], r['treat'], int(r['N'])): r for r in csv.DictReader(open(f'{EXP}/results_small.en.csv'))
                if r['id'] == UID}
    from whisper_normalizer.english import EnglishTextNormalizer
    ref = EnglishTextNormalizer()(man[UID]['text'])
    lines = [f'Sentence {UID} ({man[UID]["sex"]}, {man[UID]["dur"]:.1f} s), {len(ref.split())} words',
             f'Reference: {ref}', f'Level: RMS {LEVEL} x {factor:.3f} (max peak {peak:.3f})', '']
    for name, c, t, n in SOUNDS:
        r = csv_rows[(c, t, n)]
        e = int(r['S']) + int(r['D']) + int(r['I'])
        lines.append(f'{name}.wav : {e} errors (S {r["S"]}, D {r["D"]}, I {r["I"]}) | {r["hyp"]}')
    open(f'{out}/transcriptions.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\n{len(SOUNDS)} sounds written to {out}/')

    if '--verify' in sys.argv:
        # Transcribe each sound again (float signal, before 16-bit conversion), with the settings of run_grid.py
        import ctranslate2
        from faster_whisper import WhisperModel
        norm = EnglishTextNormalizer()
        data = os.path.join(os.path.dirname(os.path.abspath(EXP).rstrip('/')), 'data')
        model = WhisperModel('small.en', device='cpu', compute_type='int8', cpu_threads=8, download_root=data)
        ok = 0
        for name, c, t, n in SOUNDS:
            ctranslate2.set_random_seed(int(UID.replace('-', '')) % 2**31)
            segs, _ = model.transcribe(signals[name].astype(np.float32), language='en', beam_size=5,
                                       condition_on_previous_text=False, vad_filter=False)
            hyp = norm(' '.join(s.text for s in segs))
            same = hyp == csv_rows[(c, t, n)]['hyp']
            ok += same
            print(f'{"identical" if same else "DIFFERENT"}: {name} | {hyp}')
        print(f'verification: {ok}/{len(SOUNDS)} transcriptions identical to those of the grid')
