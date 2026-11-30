"""Run the evaluation grid: vocoder + Whisper + WER, one CSV row per sentence and condition.

Usage: run_grid.py <exp> <whisper model> [--smoke] [--core]      (evaluation environment)
  --core   only the core block (quiet + both noises at +5 dB), used for the base.en control
  --smoke  a 6-condition subset, to check the setup quickly
Resumable: conditions already in the CSV are skipped. Order: quiet -> core (+5 dB) -> extended (+10, 0 dB).
Output: <exp>/results_<model>.csv (columns: model, cond, treat, N, id, S, D, I, Nw, hyp). N = 0 means unvocoded.
The Whisper model is downloaded into <exp>/../data.
"""
import sys, os, json, time, csv
import numpy as np, soundfile as sf
import ctranslate2
from faster_whisper import WhisperModel
from whisper_normalizer.english import EnglishTextNormalizer
import jiwer
from vocoder import vocode, carrier_seed, FS

LEAD = 8000                                    # 0.5 s noise-only lead-in, removed before the vocoder
CHANNELS = (0, 4, 6, 8, 12, 16, 22)            # 0 = unvocoded


def load(exp, cond, treat, uid):
    """The 16 kHz signal without its lead-in, or None if the file does not exist yet."""
    if cond == 'quiet':
        p = f'{exp}/targets/{uid}.wav'; trim = 0
    else:
        p = f'{exp}/mix/{cond}/{uid}.wav' if treat == 'none' else f'{exp}/{treat}/{cond}/{uid}.wav'; trim = LEAD
    if not os.path.exists(p): return None
    x, fs = sf.read(p, dtype='float64'); assert fs == FS
    return x[trim:]


def conditions(core, smoke):
    L = [('quiet', 'none', n) for n in CHANNELS]
    for snr in ((5,) if core else (5, 10, 0)):
        for noise in ('ssn', 'babble'):
            for treat in ('none', 'wiener', 'dfn3'):
                for n in (8, 0, 4, 6, 12, 16, 22):          # 8 channels and unvocoded first
                    L.append((f'{noise}_{snr:+d}', treat, n))
    if smoke:
        keep = {('quiet', 'none', 0), ('quiet', 'none', 8), ('ssn_+5', 'none', 8), ('ssn_+5', 'dfn3', 8),
                ('ssn_+5', 'none', 0), ('ssn_+5', 'dfn3', 0)}
        L = [c for c in L if c in keep]
    return L


def main():
    exp, model_name = sys.argv[1], sys.argv[2]
    smoke, core = '--smoke' in sys.argv, '--core' in sys.argv
    data = os.path.join(os.path.dirname(exp.rstrip('/')), 'data')
    man = json.load(open(f'{exp}/manifest.json'))
    norm = EnglishTextNormalizer()

    out = f'{exp}/results_{model_name}{"_smoke" if smoke else ""}.csv'
    done = set()
    if os.path.exists(out):
        for r in csv.DictReader(open(out)): done.add((r['cond'], r['treat'], int(r['N'])))
    f = open(out, 'a', newline=''); w = csv.writer(f)
    if not done: w.writerow(['model', 'cond', 'treat', 'N', 'id', 'S', 'D', 'I', 'Nw', 'hyp'])
    model = WhisperModel(model_name, device='cpu', compute_type='int8', cpu_threads=8, download_root=data)
    t_all = time.time()
    for cond, treat, n in conditions(core, smoke):
        if (cond, treat, n) in done: continue
        sigs = [load(exp, cond, treat, m['id']) for m in man]
        if any(s is None for s in sigs): print('missing, skipped:', cond, treat, n, flush=True); continue
        t0 = time.time(); S = D = I = Nw = 0; rows = []
        for m, x in zip(man, sigs):
            if n: x = vocode(x, n, seed=carrier_seed(m['id']))
            x = x / np.sqrt(np.mean(x ** 2)) * 0.07
            # Standard Whisper decoding (Radford et al., 2023): if the output loops or is unlikely, it is retried at a
            # higher temperature. The sampling is seeded per sentence, so results are reproducible.
            ctranslate2.set_random_seed(int(m['id'].replace('-', '')) % 2**31)
            segs, _ = model.transcribe(x.astype(np.float32), language='en', beam_size=5,
                                       condition_on_previous_text=False, vad_filter=False)
            hyp = norm(' '.join(s.text for s in segs)); ref = norm(m['text'])
            nw = len(ref.split())
            if hyp.strip():
                o = jiwer.process_words(ref, hyp); s_, d_, i_ = o.substitutions, o.deletions, o.insertions
            else: s_, d_, i_ = 0, nw, 0                     # empty hypothesis: every word deleted
            rows.append([model_name, cond, treat, n, m['id'], s_, d_, i_, nw, hyp]); S += s_; D += d_; I += i_; Nw += nw
        w.writerows(rows); f.flush()
        print(f'{model_name} {cond:11s} {treat:6s} N={n:2d}  WER={100*(S+D+I)/Nw:5.1f} %  ({time.time()-t0:.0f} s)', flush=True)
    print('finished in', round(time.time() - t_all), 's')


if __name__ == '__main__':
    main()
