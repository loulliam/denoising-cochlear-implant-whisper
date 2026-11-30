"""Figures and sounds of the slides (evaluation environment). Run demo_sounds.py first.

No result is computed here: contrasts.csv is redrawn in slide format (one panel per noise, large fonts), and the
spectrograms of the demo sounds are drawn. Writes in <slides>/assets/:
  fig/contrast_ssn.png, fig/contrast_babble.png   the two panels of fig_contrasts, in slide format (also in README)
  fig/spectro_<sound>.png                         one spectrogram per demo sound
  fig/ci_*.png, fig/spectro_zoom_*.png            the cochlear implant diagram of slide 2
  audio/<sound>.wav                               copies of the demo sounds (<exp>/demo/<sentence>/)
  transcriptions.js                               reference + Whisper transcription, word by word, errors marked
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from scipy.io import wavfile  # noqa: E402
from scipy.signal import butter, sosfreqz, spectrogram  # noqa: E402

from common import CHANNELS, DEMO_SENTENCE, FS, GREY, INK, STYLE  # noqa: E402
from vocoder import greenwood_edges  # noqa: E402

TITLE = {'ssn': 'Speech-shaped noise, +5 dB SNR', 'babble': 'Eight-talker babble, +5 dB SNR'}
# Annotated values: those said aloud in the talk (8 channels and unvocoded)
ANNOTATE = {
    'ssn': {('dfn3', 0): '+3.7', ('dfn3', 8): '−23.4'},
    'babble': {('dfn3', 0): '+17.4', ('dfn3', 8): '−9.7', ('wiener', 0): '+7.3', ('wiener', 8): '+8.4'},
}
BANDS = 8  # channel count of the implant diagram
BAND_COLORS = [plt.cm.plasma(v) for v in np.linspace(0.02, 0.82, BANDS)]  # low band (purple) -> high band (orange)
plt.rcParams.update(
    {
        'font.family': 'sans-serif',
        'font.size': 13,
        'axes.linewidth': 0.9,
        'axes.edgecolor': INK,
        'axes.labelcolor': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'savefig.dpi': 200,
    }
)


def plot_contrasts(exp: str, fig_dir: str) -> None:
    """One panel per noise, same scale for comparison, "hurts / helps" areas and the values said in the talk."""
    diffs = {}
    with open(f'{exp}/analysis_small.en/contrasts.csv') as f:
        for r in csv.DictReader(f):
            diffs[(r['cond'], r['comparison'], int(r['N']))] = tuple(float(r[k]) for k in ('diff', 'ci_low', 'ci_high'))
    x = np.log2(CHANNELS)
    x_unvoc = x[-1] + 0.9
    offset = {'wiener': -0.05, 'dfn3': 0.05}
    for noise in ('ssn', 'babble'):
        cond = f'{noise}_+5'
        fig, ax = plt.subplots(figsize=(7.2, 5.6))
        ax.axhspan(0, 30, color='#fbeee8', zorder=0)
        ax.axhspan(-45, 0, color='#e8f6f0', zorder=0)
        ax.text(0.01, 0.97, 'denoiser hurts ↑', transform=ax.transAxes, va='top', fontsize=11, color='#b4502a')
        ax.text(0.01, 0.03, 'denoiser helps ↓', transform=ax.transAxes, va='bottom', fontsize=11, color='#13805a')
        ax.axhline(0, color=INK, lw=1.1, zorder=2)
        for treat in ('wiener', 'dfn3'):
            color, marker, line, name = STYLE[treat]
            comp = f'{treat}-none'
            v = np.array([diffs[(cond, comp, n)] for n in CHANNELS])
            ax.errorbar(
                x + offset[treat],
                v[:, 0],
                yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
                color=color,
                lw=2.4,
                ls=line,
                marker=marker,
                ms=8,
                mec='white',
                mew=1,
                elinewidth=1.1,
                capsize=3,
                label=name,
                zorder=3,
            )
            mu, lo, hi = diffs[(cond, comp, 0)]
            ax.errorbar(
                [x_unvoc + offset[treat]],
                [mu],
                yerr=[[mu - lo], [hi - mu]],
                color=color,
                marker=marker,
                ms=9,
                mec='white',
                mew=1,
                elinewidth=1.1,
                capsize=3,
                ls='none',
                zorder=3,
            )
            for (t, n), text in ANNOTATE[noise].items():
                if t != treat:
                    continue
                xx = (x_unvoc if n == 0 else np.log2(n)) + offset[treat]
                yy = diffs[(cond, comp, n)][0]
                above = (treat == 'dfn3') == (yy > 0) if noise == 'babble' else yy > 0
                shift = (-20, -34) if (noise, treat, n) == ('ssn', 'dfn3', 8) else (14, 10 if above else -16)
                ax.annotate(
                    text,
                    (xx, yy),
                    xytext=shift,
                    textcoords='offset points',
                    fontsize=13,
                    fontweight='bold',
                    color=color,
                    zorder=4,
                )
        ax.axvline((x[-1] + x_unvoc) / 2, color=GREY, lw=0.8, alpha=0.6)
        ax.set_xticks([*x, x_unvoc], [str(n) for n in CHANNELS] + ['natural\n(no vocoder)'])
        ax.set_xlabel('Vocoder channels (implant simulation)')
        ax.set_ylabel('WER change vs. no denoising\n(percentage points)')
        ax.set_title(TITLE[noise], fontsize=14)
        ax.set_ylim(-42, 27)
        ax.set_xlim(x[0] - 0.35, x_unvoc + 0.55)
        ax.legend(loc='lower right', frameon=False, fontsize=12)
        fig.tight_layout()
        fig.savefig(f'{fig_dir}/contrast_{noise}.png', bbox_inches='tight')
        plt.close(fig)


def read_wav(path: str) -> tuple[int, np.ndarray]:
    fs, y = wavfile.read(path)
    return fs, y.astype(np.float64) / 32768


def plot_spectrograms(demo: str, fig_dir: str, audio_dir: str) -> list[str]:
    """Copy each demo sound next to the slides and draw its spectrogram (0-8 kHz, 70 dB range)."""
    sounds = sorted(f[:-4] for f in os.listdir(demo) if f.endswith('.wav'))
    for s in sounds:
        shutil.copy(f'{demo}/{s}.wav', f'{audio_dir}/{s}.wav')
        fs, y = read_wav(f'{demo}/{s}.wav')
        freqs, times, power = spectrogram(y, fs, window='hann', nperseg=512, noverlap=448)
        db = 10 * np.log10(power + 1e-12)
        db = np.clip(db, db.max() - 70, None)
        fig, ax = plt.subplots(figsize=(6.4, 1.9))
        ax.pcolormesh(times, freqs / 1000, db, cmap='magma', shading='auto', rasterized=True)
        ax.set_ylim(0, 8)
        ax.set_yticks([0, 4, 8])
        ax.set_ylabel('kHz', fontsize=24)
        ax.tick_params(labelsize=24)
        ax.set_xticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.tight_layout(pad=0.2)
        fig.savefig(f'{fig_dir}/spectro_{s}.png', bbox_inches='tight')
        plt.close(fig)
    return sounds


def align(ref: list[str], hyp: list[str]) -> list[tuple[str, str]]:
    """Word-level Levenshtein alignment: a list of (ok | sub | ins | del, word), to color the errors."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0] = range(n + 1)
    d[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, out = n, m, []
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            out.append(('ok' if ref[i - 1] == hyp[j - 1] else 'sub', hyp[j - 1]))
            i, j = i - 1, j - 1
        elif j and d[i, j] == d[i, j - 1] + 1:
            out.append(('ins', hyp[j - 1]))
            j -= 1
        else:
            out.append(('del', ref[i - 1]))
            i -= 1
    return out[::-1]


def write_transcriptions(demo: str, slides: str) -> int:
    """transcriptions.js, read from demo_sounds.py's transcriptions.txt."""
    with open(f'{demo}/transcriptions.txt') as f:
        lines = f.read().splitlines()
    ref = next(line for line in lines if line.startswith('Reference')).split(':', 1)[1].split()
    result = {'reference': ' '.join(ref)}
    for line in lines:
        if '.wav :' in line:
            name, rest = line.split('.wav :', 1)
            n_errors = int(rest.split('errors')[0])
            hyp = rest.split('|', 1)[1].split()
            result[name.strip()] = {'errors': n_errors, 'words': align(ref, hyp)}
    # As .js (not .json): the page also works from file://, where fetch() is blocked
    with open(f'{slides}/assets/transcriptions.js', 'w') as f:
        f.write('window.TRANSCRIPTIONS = ' + json.dumps(result, indent=1, ensure_ascii=False) + ';\n')
    return len(result) - 1


def plot_filter_bank(fig_dir: str) -> None:
    """The 8 frequency responses (|H|², since sosfiltfilt filters twice), on a LINEAR axis in Hz: low bands are
    narrow (156 Hz) and high bands wide (2,274 Hz)."""
    edges = greenwood_edges(BANDS)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    f = np.linspace(50, 7800, 3000)
    for lo, hi, color in zip(edges[:-1], edges[1:], BAND_COLORS):
        sos = butter(3, [lo, hi], 'bandpass', fs=FS, output='sos')
        _, h = sosfreqz(sos, worN=f, fs=FS)
        g = np.abs(h) ** 2
        ax.fill_between(f, g, color=color, alpha=0.35, lw=0)
        ax.plot(f, g, color=color, lw=1.6)
    ax.set_xlim(0, 7600)
    ax.set_ylim(0, 1.25)
    ax.set_xticks([0, 2000, 4000, 6000], ['0', '2k', '4k', '6k'])
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.annotate(
        'narrow',
        (270, 1.02),
        xytext=(900, 1.16),
        fontsize=14,
        color=BAND_COLORS[0],
        ha='left',
        va='center',
        arrowprops=dict(arrowstyle='->', color=BAND_COLORS[0], lw=1.4),
    )
    ax.text((edges[7] + edges[8]) / 2, 1.1, 'wide', fontsize=14, color='#d9822b', ha='center')
    ax.set_xlabel('frequency (Hz)')
    fig.tight_layout(pad=0.3)
    fig.savefig(f'{fig_dir}/ci_filters.png', bbox_inches='tight', transparent=True)
    plt.close(fig)


def plot_envelope(fig_dir: str) -> None:
    """Envelope vs. fine structure, illustrated by two cosines of close frequencies (beats).

    cos(2π·380t) + cos(2π·420t) = 2 cos(2π·20t) · cos(2π·400t): carrier at 400 Hz (fine structure), envelope
    |2 cos(2π·20t)| (what the implant keeps). A teaching diagram, not a signal of the sentence.
    """
    t = np.linspace(0, 0.06, 4000)
    x = np.cos(2 * np.pi * 380 * t) + np.cos(2 * np.pi * 420 * t)
    envelope = np.abs(2 * np.cos(2 * np.pi * 20 * t))
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.plot(t * 1000, x, color='#9a9ea6', lw=0.9)
    ax.plot(t * 1000, envelope, color=BAND_COLORS[2], lw=2.2)
    ax.plot(t * 1000, -envelope, color=BAND_COLORS[2], lw=1.2, ls=(0, (3, 2)), alpha=0.7)
    ax.text(60, 2.55, 'envelope: kept', color=BAND_COLORS[2], ha='right', fontsize=16, fontweight='bold')
    ax.text(60, -2.85, 'fine structure: lost', color='#8a8d93', ha='right', fontsize=16)
    ax.set_ylim(-3.1, 2.95)
    ax.set_xlim(0, 60)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('time (ms)')
    fig.tight_layout(pad=0.3)
    fig.savefig(f'{fig_dir}/ci_envelope.png', bbox_inches='tight', transparent=True)
    plt.close(fig)


def plot_cochlea(fig_dir: str) -> None:
    """Cochlea (spiral) and 8 electrodes: base = high frequencies, apex = low frequencies."""

    def radius(angle):
        return 1.0 - 0.33 * angle / (2 * np.pi)

    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    theta = np.linspace(0, 2.6 * 2 * np.pi, 800)
    r = radius(theta)
    x, y = r * np.cos(theta + np.pi), r * np.sin(theta + np.pi)
    for k in range(len(theta) - 1):
        ax.plot(
            x[k : k + 2], y[k : k + 2], color='#d9b48f', lw=16 * (0.35 + 0.65 * r[k]), solid_capstyle='round', zorder=1
        )
    electrodes = np.linspace(0.25, 1.45 * 2 * np.pi, BANDS)  # the electrode array covers ~1.5 turns
    ex, ey = radius(electrodes) * np.cos(electrodes + np.pi), radius(electrodes) * np.sin(electrodes + np.pi)
    array = np.linspace(electrodes[0], electrodes[-1], 300)
    ax.plot(
        radius(array) * np.cos(array + np.pi), radius(array) * np.sin(array + np.pi), color='#6b6f76', lw=2, zorder=2
    )
    for j in range(BANDS):  # electrode j (from the base) = band 7 - j
        ax.scatter(ex[j], ey[j], s=95, color=BAND_COLORS[BANDS - 1 - j], edgecolor='white', linewidth=1.2, zorder=3)
    ax.annotate('base\nhigh', (x[0], y[0]), xytext=(-1.32, -0.62), fontsize=15, color='#6b6f76', ha='center')
    ax.annotate('apex\nlow', (0, 0), xytext=(0.08, -0.12), fontsize=15, color='#6b6f76', ha='center')
    ax.set_aspect('equal')
    ax.set_xlim(-1.55, 1.2)
    ax.set_ylim(-1.15, 1.15)
    ax.axis('off')
    fig.tight_layout(pad=0.2)
    fig.savefig(f'{fig_dir}/ci_cochlea.png', bbox_inches='tight', transparent=True)
    plt.close(fig)


def plot_zoomed_spectrograms(demo: str, fig_dir: str) -> None:
    """0-2 kHz, 1.3 s: harmonics visible in natural speech, then erased by the vocoder."""
    for sound, title in (('01_clean', 'natural speech'), ('02_quiet_8ch', '8-channel vocoder')):
        fs, y = read_wav(f'{demo}/{sound}.wav')
        y = y[int(0.45 * fs) : int(1.75 * fs)]
        freqs, times, power = spectrogram(y, fs, 'hann', nperseg=1024, noverlap=960)
        db = 10 * np.log10(power + 1e-12)
        db = np.clip(db, db.max() - 60, None)
        fig, ax = plt.subplots(figsize=(5.0, 2.7))
        ax.pcolormesh(times, freqs, db, cmap='magma', shading='auto', rasterized=True)
        ax.set_ylim(0, 2000)
        ax.set_yticks([0, 500, 1000, 1500, 2000])
        ax.set_xlabel('time (s)')
        ax.set_ylabel('frequency (Hz)')
        ax.set_title(title, fontsize=17)
        if sound == '01_clean':
            ax.annotate(
                'harmonics',
                xy=(0.33, 640),
                xytext=(0.60, 1500),
                color='white',
                fontsize=13,
                fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='white', lw=1.8),
            )
        fig.tight_layout(pad=0.3)
        fig.savefig(f'{fig_dir}/spectro_zoom_{sound}.png', bbox_inches='tight')
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('exp', help='experiment folder (with analysis_small.en/ and demo/)')
    parser.add_argument('slides', help='slides folder')
    parser.add_argument('--sentence', default=DEMO_SENTENCE, help=f'demo sentence id (default {DEMO_SENTENCE})')
    args = parser.parse_args()
    demo = f'{args.exp}/demo/{args.sentence}'
    fig_dir, audio_dir = f'{args.slides}/assets/fig', f'{args.slides}/assets/audio'
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(audio_dir, exist_ok=True)

    plot_contrasts(args.exp, fig_dir)
    sounds = plot_spectrograms(demo, fig_dir, audio_dir)
    n_transcriptions = write_transcriptions(demo, args.slides)
    print('ok:', len(sounds), 'sounds,', n_transcriptions, 'transcriptions')
    plt.rcParams.update({'font.size': 16})  # implant diagram of slide 2
    plot_filter_bank(fig_dir)
    plot_envelope(fig_dir)
    plot_cochlea(fig_dir)
    plot_zoomed_spectrograms(demo, fig_dir)
    print('slide 2: ok')


if __name__ == '__main__':
    main()
