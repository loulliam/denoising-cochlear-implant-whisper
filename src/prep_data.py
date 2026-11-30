"""Build the stimuli: 60 target sentences, speech-shaped noise, babble, and the noisy mixtures.

Usage: prep_data.py <LibriSpeech/test-clean> <exp>

Input : the extracted LibriSpeech test-clean folder (its parent must contain SPEAKERS.TXT).
Output (in <exp>):
  targets/<id>.wav            the 60 target sentences (16 kHz, float32)
  mix/<noise>_<snr>/<id>.wav  0.5 s noise-only lead-in + noisy sentence (before any denoising)
  manifest.json               id, speaker, sex, text, duration, babble talkers
Fixed seed: every file is reproducible bit for bit.
"""
import json, os, sys
import numpy as np, soundfile as sf

RAW, OUT = sys.argv[1], sys.argv[2]
FS = 16000
LEAD = int(0.5 * FS)
SNRS = [10, 5, 0]
rng = np.random.default_rng(20261116)

# --- speakers and their sex ---
spk = {}
for line in open(os.path.join(os.path.dirname(RAW.rstrip('/')), 'SPEAKERS.TXT'), encoding='utf8'):
    if line.startswith(';'):
        continue
    p = [s.strip() for s in line.split('|')]
    if len(p) >= 3 and p[2] == 'test-clean':
        spk[p[0]] = p[1]
assert len(spk) == 40, len(spk)

# --- available utterances per speaker (text + path + duration) ---
# The random draws below pick utterances by index, so the listing order must not depend on the filesystem:
# chapters are read in the order pinned in chapter_order.json (the order of the original run).
ORDER = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chapter_order.json')))['order']
utts = {s: [] for s in spk}
for s in spk:
    chapters = sorted(os.listdir(os.path.join(RAW, s)))
    assert sorted(ORDER.get(s, chapters)) == chapters, s
    for c in ORDER.get(s, chapters):
        d = os.path.join(RAW, s, c)
        for line in open(os.path.join(d, f'{s}-{c}.trans.txt'), encoding='utf8'):
            uid, txt = line.strip().split(' ', 1)
            path = os.path.join(d, uid + '.flac')
            dur = sf.info(path).duration
            utts[s].append((uid, txt, path, dur))

# --- 10 target speakers (5 F, 5 M), 6 sentences of 4 to 12 s each ---
F = sorted(s for s in spk if spk[s] == 'F'); M = sorted(s for s in spk if spk[s] == 'M')
targets_spk = list(rng.choice(F, 5, replace=False)) + list(rng.choice(M, 5, replace=False))
others = [s for s in spk if s not in targets_spk]
manifest = []
for s in targets_spk:
    cand = [u for u in utts[s] if 4.0 <= u[3] <= 12.0]
    pick = rng.choice(len(cand), 6, replace=False)
    for i in sorted(pick):
        uid, txt, path, dur = cand[i]
        manifest.append(dict(id=uid, speaker=s, sex=spk[s], text=txt, path=path, dur=dur))
assert len(manifest) == 60
os.makedirs(f'{OUT}/targets', exist_ok=True)
tg = {}
for m in manifest:
    x, fs = sf.read(m['path'], dtype='float64')
    assert fs == FS
    x = x / np.sqrt(np.mean(x ** 2))          # RMS = 1: the absolute level does not matter
    tg[m['id']] = x
    sf.write(f"{OUT}/targets/{m['id']}.wav", (x * 0.05).astype(np.float32), FS, subtype='FLOAT')

# --- SSN: long-term average spectrum of the 60 sentences, random phase ---
L = 2 ** 15
spec = np.zeros(L // 2 + 1); n = 0
for x in tg.values():
    for a in range(0, len(x) - L + 1, L // 2):
        spec += np.abs(np.fft.rfft(x[a:a + L] * np.hanning(L))) ** 2; n += 1
mag = np.sqrt(spec / n)
def ssn(nsamp):
    out = []
    while sum(len(o) for o in out) < nsamp:
        out.append(np.fft.irfft(mag * np.exp(2j * np.pi * rng.random(len(mag))), L))
    return np.concatenate(out)[:nsamp]

# --- babble: 8 non-target talkers (4 F + 4 M), utterances chained, equal RMS levels ---
Fo = [s for s in others if spk[s] == 'F']; Mo = [s for s in others if spk[s] == 'M']
cache = {}
def load(path):
    if path not in cache:
        x, _ = sf.read(path, dtype='float64'); cache[path] = x / np.sqrt(np.mean(x ** 2))
    return cache[path]
def babble(nsamp, info):
    talkers = list(rng.choice(Fo, 4, replace=False)) + list(rng.choice(Mo, 4, replace=False))
    info['babble_speakers'] = talkers
    tot = np.zeros(nsamp)
    for s in talkers:
        buf = []
        while sum(len(b) for b in buf) < nsamp:
            u = utts[s][rng.integers(len(utts[s]))]
            buf.append(load(u[2]))
        y = np.concatenate(buf)[:nsamp]
        tot += y / np.sqrt(np.mean(y ** 2))
    return tot

def mix(x, nz, snr):
    seg = nz[LEAD:LEAD + len(x)]
    g = np.sqrt(np.mean(x ** 2) / np.mean(seg ** 2)) * 10 ** (-snr / 20)   # global RMS of the sentence
    nz = nz * g
    return np.concatenate([nz[:LEAD], x + nz[LEAD:LEAD + len(x)]])

for m in manifest:
    x = tg[m['id']]; nsamp = LEAD + len(x)
    nz_ssn = ssn(nsamp); nz_bab = babble(nsamp, m)
    for name, nz in (('ssn', nz_ssn), ('babble', nz_bab)):
        for snr in SNRS:                      # the same noise sample at the three SNRs
            d = f'{OUT}/mix/{name}_{snr:+d}'; os.makedirs(d, exist_ok=True)
            y = mix(x, nz, snr)
            sf.write(f"{d}/{m['id']}.wav", (y * 0.05).astype(np.float32), FS, subtype='FLOAT')

for m in manifest:
    m.pop('path')
json.dump(manifest, open(f'{OUT}/manifest.json', 'w'), indent=1, ensure_ascii=False)
tot = sum(m['dur'] for m in manifest)
print(f"{len(manifest)} sentences, {tot:.0f} s of audio ({tot/len(manifest):.1f} s on average), "
      f"speakers F: {[s for s in targets_spk if spk[s]=='F']} M: {[s for s in targets_spk if spk[s]=='M']}")
