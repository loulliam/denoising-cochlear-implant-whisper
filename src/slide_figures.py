"""Figures and sounds of the slides. Usage: slide_figures.py <exp> <slides folder>

No result is computed here: contrasts.csv is redrawn in slide format (one panel per noise, large fonts), and the
spectrograms of the demo sounds are drawn. Run demo_sounds.py first. Writes in <slides>/assets/:
  fig/contrast_ssn.png, fig/contrast_babble.png   the SSN and babble panels of fig3, separately
  fig/spectro_<sound>.png                         one spectrogram per demo sound
  fig/ci_*.png, fig/spectro_zoom_*.png            the cochlear implant diagram of slide 2
  audio/<sound>.wav                               copies of the demo sounds (<exp>/demo/1188-133604-0010/)
  transcriptions.js                               reference + Whisper transcription, word by word, errors marked
"""
import sys, os, csv, json, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import spectrogram, butter, sosfreqz
from vocoder import greenwood_edges, FS

EXP, SLIDES = sys.argv[1], sys.argv[2]
SENTENCE = '1188-133604-0010'
DEMO = f'{EXP}/demo/{SENTENCE}'
FIG, AUDIO = f'{SLIDES}/assets/fig', f'{SLIDES}/assets/audio'
os.makedirs(FIG, exist_ok=True); os.makedirs(AUDIO, exist_ok=True)

CHANNELS = [4, 6, 8, 12, 16, 22]
STYLE = {'wiener': ('#eb6834', 's', '--', 'Wiener filter'),
         'dfn3':   ('#1baf7a', '^', '-.', 'DeepFilterNet3')}
GREY, INK = '#8a8985', '#2b2b29'
TITLE = {'ssn': 'Speech-shaped noise, +5 dB SNR', 'babble': 'Eight-talker babble, +5 dB SNR'}
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 13, 'axes.linewidth': 0.9, 'axes.edgecolor': INK,
                     'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200})

# ---- Contrasts: one panel per noise, same scale for comparison ----
diffs = {}
for r in csv.DictReader(open(f'{EXP}/analysis_small.en/contrasts.csv')):
    diffs[(r['cond'], r['comparison'], int(r['N']))] = tuple(float(r[k]) for k in ('diff', 'ci_low', 'ci_high'))
x = np.log2(CHANNELS); x_unvoc = x[-1] + 0.9
offset = {'wiener': -0.05, 'dfn3': 0.05}
# Annotated values: those said aloud in the talk (8 channels and unvocoded)
ANNOTATE = {'ssn': {('dfn3', 0): '+3.7', ('dfn3', 8): '−23.4'},
            'babble': {('dfn3', 0): '+17.4', ('dfn3', 8): '−9.7', ('wiener', 0): '+7.3', ('wiener', 8): '+8.4'}}
for noise in ('ssn', 'babble'):
    cond = f'{noise}_+5'
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.axhspan(0, 30, color='#fbeee8', zorder=0); ax.axhspan(-45, 0, color='#e8f6f0', zorder=0)
    ax.text(0.01, 0.97, 'denoiser hurts ↑', transform=ax.transAxes, va='top', fontsize=11, color='#b4502a')
    ax.text(0.01, 0.03, 'denoiser helps ↓', transform=ax.transAxes, va='bottom', fontsize=11, color='#13805a')
    ax.axhline(0, color=INK, lw=1.1, zorder=2)
    for t, (c, m, ls, name) in STYLE.items():
        v = np.array([diffs[(cond, f'{t}-none', N)] for N in CHANNELS])
        ax.errorbar(x + offset[t], v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c, lw=2.4, ls=ls,
                    marker=m, ms=8, mec='white', mew=1, elinewidth=1.1, capsize=3, label=name, zorder=3)
        mu, b, h = diffs[(cond, f'{t}-none', 0)]
        ax.errorbar([x_unvoc + offset[t]], [mu], yerr=[[mu - b], [h - mu]], color=c, marker=m, ms=9, mec='white',
                    mew=1, elinewidth=1.1, capsize=3, ls='none', zorder=3)
        for (tt, N), txt in ANNOTATE[noise].items():
            if tt != t: continue
            xx = (x_unvoc if N == 0 else np.log2(N)) + offset[t]
            yy = diffs[(cond, f'{t}-none', N)][0]
            above = (t == 'dfn3') == (yy > 0) if noise == 'babble' else yy > 0
            shift = (-20, -34) if (noise, t, N) == ('ssn', 'dfn3', 8) else (14, 10 if above else -16)
            ax.annotate(txt, (xx, yy), xytext=shift, textcoords='offset points',
                        fontsize=13, fontweight='bold', color=c, zorder=4)
    ax.axvline((x[-1] + x_unvoc) / 2, color=GREY, lw=0.8, alpha=0.6)
    ax.set_xticks(list(x) + [x_unvoc], [str(N) for N in CHANNELS] + ['natural\n(no vocoder)'])
    ax.set_xlabel('Vocoder channels (implant simulation)')
    ax.set_ylabel('WER change vs. no denoising\n(percentage points)')
    ax.set_title(TITLE[noise], fontsize=14)
    ax.set_ylim(-42, 27); ax.set_xlim(x[0] - 0.35, x_unvoc + 0.55)
    ax.legend(loc='lower right', frameon=False, fontsize=12)
    fig.tight_layout()
    fig.savefig(f'{FIG}/contrast_{noise}.png', bbox_inches='tight')
    plt.close(fig)

# ---- Spectrograms and sounds ----
SOUNDS = sorted(f[:-4] for f in os.listdir(DEMO) if f.endswith('.wav'))
for s in SOUNDS:
    shutil.copy(f'{DEMO}/{s}.wav', f'{AUDIO}/{s}.wav')
    fs, y = wavfile.read(f'{DEMO}/{s}.wav')
    y = y.astype(np.float64) / 32768
    f, t, Sxx = spectrogram(y, fs, window='hann', nperseg=512, noverlap=448)
    db = 10 * np.log10(Sxx + 1e-12); db = np.clip(db, db.max() - 70, None)
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    ax.pcolormesh(t, f / 1000, db, cmap='magma', shading='auto', rasterized=True)
    ax.set_ylim(0, 8); ax.set_yticks([0, 4, 8]); ax.set_ylabel('kHz', fontsize=11)
    ax.tick_params(labelsize=10); ax.set_xticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    fig.tight_layout(pad=0.2)
    fig.savefig(f'{FIG}/spectro_{s}.png', bbox_inches='tight')
    plt.close(fig)


# ---- Transcriptions aligned word by word (Levenshtein), to colour the errors ----
def align(ref, hyp):
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), int); d[:, 0] = range(n + 1); d[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i-1, j] + 1, d[i, j-1] + 1, d[i-1, j-1] + (ref[i-1] != hyp[j-1]))
    i, j, out = n, m, []
    while i or j:
        if i and j and d[i, j] == d[i-1, j-1] + (ref[i-1] != hyp[j-1]):
            out.append(('ok' if ref[i-1] == hyp[j-1] else 'sub', hyp[j-1])); i, j = i - 1, j - 1
        elif j and d[i, j] == d[i, j-1] + 1:
            out.append(('ins', hyp[j-1])); j -= 1
        else:
            out.append(('del', ref[i-1])); i -= 1
    return out[::-1]


lines = open(f'{DEMO}/transcriptions.txt').read().splitlines()
ref = next(l for l in lines if l.startswith('Reference')).split(':', 1)[1].split()
res = {'reference': ' '.join(ref)}
for l in lines:
    if '.wav :' in l:
        name, rest = l.split('.wav :', 1)
        nerr = int(rest.split('errors')[0])
        hyp = rest.split('|', 1)[1].split()
        res[name.strip()] = {'errors': nerr, 'words': align(ref, hyp)}
# As .js (not .json): the page also works from file://, where fetch() is blocked
with open(f'{SLIDES}/assets/transcriptions.js', 'w') as fh:
    fh.write('window.TRANSCRIPTIONS = ' + json.dumps(res, indent=1, ensure_ascii=False) + ';\n')
print('ok:', len(SOUNDS), 'sounds,', len(res) - 1, 'transcriptions')

# ---- Slide 2: implant diagram, drawn from the actual vocoder and the actual sentence ----
EDGES = greenwood_edges(8)
COLOURS = [plt.cm.plasma(v) for v in np.linspace(0.02, 0.82, 8)]  # low band (purple) -> high band (orange)
plt.rcParams.update({'font.size': 16})

# 1. Filter bank: the 8 frequency responses (|H|², since sosfiltfilt filters twice).
#    LINEAR axis in Hz: low bands are narrow (156 Hz) and high bands wide (2,274 Hz).
fig, ax = plt.subplots(figsize=(3.6, 2.6))
f = np.linspace(50, 7800, 3000)
for (lo, hi), c in zip(zip(EDGES[:-1], EDGES[1:]), COLOURS):
    sos = butter(3, [lo, hi], 'bandpass', fs=FS, output='sos')
    _, h = sosfreqz(sos, worN=f, fs=FS)
    g = np.abs(h) ** 2
    ax.fill_between(f, g, color=c, alpha=0.35, lw=0); ax.plot(f, g, color=c, lw=1.6)
ax.set_xlim(0, 7600); ax.set_ylim(0, 1.25)
ax.set_xticks([0, 2000, 4000, 6000], ['0', '2k', '4k', '6k'])
ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.annotate('narrow', (270, 1.02), xytext=(900, 1.16), fontsize=14, color=COLOURS[0], ha='left', va='center',
            arrowprops=dict(arrowstyle='->', color=COLOURS[0], lw=1.4))
ax.text((EDGES[7] + EDGES[8]) / 2, 1.1, 'wide', fontsize=14, color='#d9822b', ha='center')
ax.set_xlabel('frequency (Hz)')
fig.tight_layout(pad=0.3); fig.savefig(f'{FIG}/ci_filters.png', bbox_inches='tight', transparent=True); plt.close(fig)

# 2. Envelope, illustrated by two cosines of close frequencies (beats):
#    cos(2π·380t) + cos(2π·420t) = 2 cos(2π·20t) · cos(2π·400t). Carrier at 400 Hz (fine structure),
#    envelope |2 cos(2π·20t)| (what the implant keeps). A teaching diagram, not a signal of the sentence.
t = np.linspace(0, 0.06, 4000)
x = np.cos(2 * np.pi * 380 * t) + np.cos(2 * np.pi * 420 * t)
e = np.abs(2 * np.cos(2 * np.pi * 20 * t))
fig, ax = plt.subplots(figsize=(3.6, 2.6))
ax.plot(t * 1000, x, color='#9a9ea6', lw=0.9)
ax.plot(t * 1000, e, color=COLOURS[2], lw=2.2)
ax.plot(t * 1000, -e, color=COLOURS[2], lw=1.2, ls=(0, (3, 2)), alpha=0.7)
ax.text(60, 2.55, 'envelope: kept', color=COLOURS[2], ha='right', fontsize=16, fontweight='bold')
ax.text(60, -2.85, 'fine structure: lost', color='#8a8d93', ha='right', fontsize=16)
ax.set_ylim(-3.1, 2.95); ax.set_xlim(0, 60); ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_xlabel('time (ms)')
fig.tight_layout(pad=0.3); fig.savefig(f'{FIG}/ci_envelope.png', bbox_inches='tight', transparent=True); plt.close(fig)

# 3. Cochlea (spiral) and 8 electrodes: base = high frequencies, apex = low frequencies
fig, ax = plt.subplots(figsize=(3.0, 2.6))
th = np.linspace(0, 2.6 * 2 * np.pi, 800)
r = 1.0 - 0.33 * th / (2 * np.pi)
x, yy = r * np.cos(th + np.pi), r * np.sin(th + np.pi)
for k in range(len(th) - 1):
    ax.plot(x[k:k+2], yy[k:k+2], color='#d9b48f', lw=16 * (0.35 + 0.65 * r[k]), solid_capstyle='round', zorder=1)
pos = np.linspace(0.25, 1.45 * 2 * np.pi, 8)              # the electrode array covers ~1.5 turns
rp = 1.0 - 0.33 * pos / (2 * np.pi)
ex, ey = rp * np.cos(pos + np.pi), rp * np.sin(pos + np.pi)
pc = np.linspace(pos[0], pos[-1], 300); rc = 1.0 - 0.33 * pc / (2 * np.pi)
ax.plot(rc * np.cos(pc + np.pi), rc * np.sin(pc + np.pi), color='#6b6f76', lw=2, zorder=2)   # array along the spiral
for j in range(8):                                        # electrode j (from the base) = band 7 - j
    ax.scatter(ex[j], ey[j], s=95, color=COLOURS[7 - j], edgecolor='white', linewidth=1.2, zorder=3)
ax.annotate('base\nhigh', (x[0], yy[0]), xytext=(-1.32, -0.62), fontsize=15, color='#6b6f76', ha='center')
ax.annotate('apex\nlow', (0, 0), xytext=(0.08, -0.12), fontsize=15, color='#6b6f76', ha='center')
ax.set_aspect('equal'); ax.set_xlim(-1.55, 1.2); ax.set_ylim(-1.15, 1.15); ax.axis('off')
fig.tight_layout(pad=0.2); fig.savefig(f'{FIG}/ci_cochlea.png', bbox_inches='tight', transparent=True); plt.close(fig)

# 4. Zoomed spectrograms (0–2 kHz, 1.3 s): harmonics visible, then erased by the vocoder
for sound, title in (('01_clean', 'natural speech'), ('02_quiet_8ch', '8-channel vocoder')):
    fs, y = wavfile.read(f'{DEMO}/{sound}.wav'); y = y[int(0.45 * fs):int(1.75 * fs)] / 32768.
    fr, tt, Sxx = spectrogram(y, fs, 'hann', nperseg=1024, noverlap=960)
    db = 10 * np.log10(Sxx + 1e-12); db = np.clip(db, db.max() - 60, None)
    fig, ax = plt.subplots(figsize=(5.0, 2.7))
    ax.pcolormesh(tt, fr, db, cmap='magma', shading='auto', rasterized=True)
    ax.set_ylim(0, 2000); ax.set_yticks([0, 500, 1000, 1500, 2000])
    ax.set_xlabel('time (s)'); ax.set_ylabel('frequency (Hz)'); ax.set_title(title, fontsize=17)
    if sound == '01_clean':
        ax.annotate('harmonics', xy=(0.33, 640), xytext=(0.60, 1500), color='white', fontsize=13, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='white', lw=1.8))
    fig.tight_layout(pad=0.3); fig.savefig(f'{FIG}/spectro_zoom_{sound}.png', bbox_inches='tight'); plt.close(fig)
print('slide 2: ok')
