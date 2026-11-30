"""Result figures in paper format (IEEE column widths), drawn from the analysis tables (evaluation environment).

Reads <exp>/analysis_<model>/wer.csv, equivalent_channels.csv and contrasts.csv (written by analyze.py) and writes, in
the same folder:
  fig_contrasts.pdf / .png             "denoiser - none" WER difference vs. number of channels, unvocoded included
                                       (the figure of the paper)
  fig_wer_vs_channels.pdf / .png       WER vs. number of channels, one panel per noise (README)
  fig_equivalent_channels.pdf / .png   equivalent channels of both denoisers at 8 channels, with 95% CIs (README)
No computation here: the script only draws the tables. The slide versions are drawn by slide_figures.py.
"""

from __future__ import annotations

import argparse
import csv

import matplotlib
import numpy as np

matplotlib.use('Agg')  # draw to a file, no window
import matplotlib.pyplot as plt  # noqa: E402

from common import CHANNELS, GREY, INK, STYLE  # noqa: E402

TITLE = {'ssn': 'Speech-shaped noise', 'babble': 'Eight-talker babble'}
X = np.log2(CHANNELS)  # x axis in log2(N): 4 -> 8 and 8 -> 16 take the same room
X_UNVOC = X[-1] + 0.8  # the "unvocoded" point sits apart, on the right
ERRORBAR = dict(ms=4.5, mec='white', mew=0.6, elinewidth=0.7, capsize=1.5)
plt.rcParams.update(
    {
        'font.family': 'serif',
        'font.size': 8,
        'axes.linewidth': 0.6,
        'axes.edgecolor': INK,
        'axes.labelcolor': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'savefig.dpi': 300,
    }
)


def read_table(path: str, key, values) -> dict:
    with open(path) as f:
        return {key(r): tuple(float(r[k]) for k in values) for r in csv.DictReader(f)}


def finish_channel_axis(ax, noise: str, snr: str) -> None:
    """Common x axis of figures 'wer' and 'contrasts': channel counts, then the unvocoded point."""
    ax.axvline((X[-1] + X_UNVOC) / 2, color=GREY, lw=0.5, ls='-', alpha=0.5)  # separates vocoded and unvocoded
    ax.set_xticks([*X, X_UNVOC], [str(n) for n in CHANNELS] + ['unvoc.'])
    ax.set_xlabel('Vocoder channels')
    ax.set_title(f'{TITLE[noise]}, {snr} dB SNR', fontsize=8)
    ax.grid(axis='y', color='#e4e3df', lw=0.5)
    ax.set_axisbelow(True)


def save(fig, folder: str, name: str) -> None:
    for ext in ('pdf', 'png'):
        fig.savefig(f'{folder}/{name}.{ext}', bbox_inches='tight')
    plt.close(fig)


def plot_wer(folder: str, snr: str) -> None:
    """WER = f(N), one panel per noise, quiet curve for reference."""
    wer = read_table(f'{folder}/wer.csv', lambda r: (r['cond'], r['treat'], int(r['N'])), ('wer', 'ci_low', 'ci_high'))
    offset = {'none': -0.06, 'wiener': 0.0, 'dfn3': 0.06}  # small shift so that error bars do not hide each other
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=True)  # 7.16 inches = IEEE page width
    top = 0
    for ax, noise in zip(axes, ['ssn', 'babble']):
        cond = f'{noise}_{snr}'
        quiet = [wer[('quiet', 'none', n)][0] for n in CHANNELS]
        ax.plot(X, quiet, color=GREY, lw=1, ls=':', marker='.', ms=4, label='Quiet, no denoising', zorder=1)
        for treat, (color, marker, line, name) in STYLE.items():
            if any((cond, treat, n) not in wer for n in (0, *CHANNELS)):
                continue
            v = np.array([wer[(cond, treat, n)] for n in CHANNELS])
            ax.errorbar(
                X + offset[treat],
                v[:, 0],
                yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
                color=color,
                lw=1.6,
                ls=line,
                marker=marker,
                label=name,
                zorder=3,
                **ERRORBAR,
            )
            m, lo, hi = wer[(cond, treat, 0)]
            ax.errorbar(
                [X_UNVOC + offset[treat]],
                [m],
                yerr=[[m - lo], [hi - m]],
                color=color,
                marker=marker,
                ls='none',
                zorder=3,
                **ERRORBAR,
            )
            top = max(top, v[:, 2].max(), hi)
        finish_channel_axis(ax, noise, snr)
    axes[0].set_ylabel('Word error rate (%)')
    axes[0].set_ylim(0, max(105, top + 3))
    handles, names = axes[0].get_legend_handles_labels()
    order = [names.index(s[3]) for s in STYLE.values() if s[3] in names] + [names.index('Quiet, no denoising')]
    fig.legend(
        [handles[i] for i in order],
        [names[i] for i in order],
        loc='upper center',
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, folder, 'fig_wer_vs_channels')


def plot_equivalent_channels(folder: str, snr: str) -> None:
    """Equivalent channels at 8 channels: a dot = N_eq, a bar = its 95% CI.

    Vertical line at 8: "the denoiser is worth no channel". Values outside the measured range (< 4 or > 22) are drawn
    at the edge, with an arrow.
    """
    eq = {}
    with open(f'{folder}/equivalent_channels.csv') as f:
        for r in csv.DictReader(f):
            if int(r['N0']) == 8 and r['cond'].endswith(f'_{snr}'):
                eq[(r['cond'].split('_')[0], r['treat'])] = tuple(float(r[k]) for k in ('n_eq', 'ci_low', 'ci_high'))
    lines = [(noise, t) for noise in ('ssn', 'babble') for t in ('wiener', 'dfn3') if (noise, t) in eq]
    left, right = np.log2(4) - 0.15, np.log2(22) + 0.15

    def position(v: float) -> float:
        """Position on the axis; a censored (infinite) value is drawn just at the edge of the plot."""
        return left if v == -np.inf else right if v == np.inf else np.log2(v)

    fig, ax = plt.subplots(figsize=(3.5, 1.7))  # 3.5 inches = one IEEE column
    for i, (noise, treat) in enumerate(lines):
        color, marker, _, _ = STYLE[treat]
        neq, low, high = eq[(noise, treat)]
        y = len(lines) - 1 - i
        ax.plot([position(low), position(high)], [y, y], color=color, lw=1.6, solid_capstyle='butt', zorder=2)
        for v in {low, high}:  # an outward arrow for each infinite bound
            if np.isinf(v):
                way = 1 if v > 0 else -1
                arrow = dict(arrowstyle='-|>', color=color, lw=1.2, mutation_scale=7, shrinkA=0, shrinkB=0)
                ax.annotate('', xy=(position(v) + 0.3 * way, y), xytext=(position(v), y), arrowprops=arrow)
        ax.plot([position(neq)], [y], marker=marker, color=color, ms=6, mec='white', mew=0.8, ls='none', zorder=3)
        label = '> 22' if neq == np.inf else '< 4' if neq == -np.inf else f'{neq:.1f}'
        ax.annotate(
            label, (position(neq), y), xytext=(0, 5), textcoords='offset points', ha='center', fontsize=7, color=INK
        )
    ax.axvline(np.log2(8), color=GREY, lw=0.8, ls='--', zorder=1)
    short = {'wiener': 'Wiener', 'dfn3': 'DFN3'}  # short names: the figure is one column wide
    labels = [f'{"SSN" if noise == "ssn" else "Babble"}, {short[t]}' for noise, t in reversed(lines)]
    ax.set_yticks(range(len(lines)), labels)
    ax.set_xticks(X, [str(n) for n in CHANNELS])
    ax.set_xlim(left - 0.35, right + 0.35)
    ax.set_ylim(-0.6, len(lines) - 0.3)
    ax.set_xlabel(
        f'Equivalent channels without denoising\n(denoiser applied at 8 channels, {snr} dB SNR)', fontsize=7.5
    )
    ax.grid(axis='x', color='#e4e3df', lw=0.5)
    ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    fig.tight_layout()
    save(fig, folder, 'fig_equivalent_channels')


def plot_contrasts(folder: str, snr: str) -> None:
    """'Denoiser - none' difference vs. N (the question of the paper).

    Above 0 the denoiser hurts Whisper; below, it helps. Same x axis as fig_wer_vs_channels: the "unvocoded" point is
    on the right, and the sign reverses between it and the vocoded points.
    """
    diffs = read_table(
        f'{folder}/contrasts.csv', lambda r: (r['cond'], r['comparison'], int(r['N'])), ('diff', 'ci_low', 'ci_high')
    )
    offset = {'wiener': -0.04, 'dfn3': 0.04}  # only two series: symmetric shift
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
    bottom, top = 0, 0
    for ax, noise in zip(axes, ['ssn', 'babble']):
        cond = f'{noise}_{snr}'
        ax.axhline(0, color=INK, lw=0.8, zorder=2)  # 0 = the denoiser changes nothing
        for treat in ('wiener', 'dfn3'):
            color, marker, line, name = STYLE[treat]
            comp = f'{treat}-none'
            if any((cond, comp, n) not in diffs for n in (0, *CHANNELS)):
                continue
            v = np.array([diffs[(cond, comp, n)] for n in CHANNELS])
            ax.errorbar(
                X + offset[treat],
                v[:, 0],
                yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
                color=color,
                lw=1.6,
                ls=line,
                marker=marker,
                label=f'{name} − no denoising',
                zorder=3,
                **ERRORBAR,
            )
            m, lo, hi = diffs[(cond, comp, 0)]
            ax.errorbar(
                [X_UNVOC + offset[treat]],
                [m],
                yerr=[[m - lo], [hi - m]],
                color=color,
                marker=marker,
                ls='none',
                zorder=3,
                **ERRORBAR,
            )
            bottom, top = min(bottom, v[:, 1].min(), lo), max(top, v[:, 2].max(), hi)
        finish_channel_axis(ax, noise, snr)
    axes[0].set_ylabel('WER change vs. no denoising\n(percentage points)')
    axes[0].set_ylim(bottom - 3, top + 3)
    # How to read it, on both sides of 0, between 12 and 16 channels of the first panel (empty area in SSN)
    x_text = (np.log2(12) + np.log2(16)) / 2
    for text, y, va in (('denoiser hurts ↑', 1.5, 'bottom'), ('denoiser helps ↓', -1.5, 'top')):
        axes[0].text(x_text, y, text, ha='center', va=va, fontsize=6.5, color=GREY)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, folder, 'fig_contrasts')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('exp', help='folder containing analysis_<model>/')
    parser.add_argument('model', help='Whisper model name, e.g. small.en')
    parser.add_argument('--snr', default='+5', help='SNR of the figures (default +5)')
    args = parser.parse_args()
    folder = f'{args.exp}/analysis_{args.model}'
    plot_contrasts(folder, args.snr)
    plot_wer(folder, args.snr)
    plot_equivalent_channels(folder, args.snr)
    print('figures written to', folder)


if __name__ == '__main__':
    main()
