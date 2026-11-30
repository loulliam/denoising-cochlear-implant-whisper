"""Paper figures, drawn from the analysis tables. Usage: figures.py <exp> <whisper model> [SNR]

Reads <exp>/analysis_<model>/wer.csv, equivalent_channels.csv and contrasts.csv (written by analyze.py) and writes, in
the same folder:
  fig1_wer.pdf / .png                   WER vs. number of channels, one panel per noise (+5 dB SNR by default)
  fig2_equivalent_channels.pdf / .png   equivalent channels of both denoisers at 8 channels, with 95 % CIs
  fig3_contrasts.pdf / .png             "denoiser - none" difference vs. number of channels, unvocoded included
No computation here: the script only draws the tables.
"""
import sys, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')                       # draw to a file, no window
import matplotlib.pyplot as plt

EXP, MODEL = sys.argv[1], sys.argv[2]
SNR = sys.argv[3] if len(sys.argv) > 3 else '+5'
FOLDER = f'{EXP}/analysis_{MODEL}'
CHANNELS = [4, 6, 8, 12, 16, 22]
# Each treatment has a colour AND a marker AND a line style: readable in black and white and by colour-blind readers.
STYLE = {'none':   ('#2a78d6', 'o', '-',  'No denoising'),
         'wiener': ('#eb6834', 's', '--', 'Wiener filter'),
         'dfn3':   ('#1baf7a', '^', '-.', 'DeepFilterNet3')}
GREY, INK = '#8a8985', '#2b2b29'
TITLE = {'ssn': 'Speech-shaped noise', 'babble': 'Eight-talker babble'}
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.linewidth': 0.6, 'axes.edgecolor': INK,
                     'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})

wer = {}
for r in csv.DictReader(open(f'{FOLDER}/wer.csv')):
    wer[(r['cond'], r['treat'], int(r['N']))] = (float(r['wer']), float(r['ci_low']), float(r['ci_high']))

# ---- Figure 1: WER = f(N) ----
# x axis in log2(N): 4 -> 8 and 8 -> 16 take the same room. The "unvocoded" point sits apart, on the right.
x = np.log2(CHANNELS)
x_unvoc = x[-1] + 0.8
offset = {'none': -0.06, 'wiener': 0.0, 'dfn3': 0.06}      # small shift so that error bars do not hide each other
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=True)   # 7.16 inches = IEEE page width
top = 0
for ax, noise in zip(axes, ['ssn', 'babble']):
    cond = f'{noise}_{SNR}'
    quiet = [wer[('quiet', 'none', N)][0] for N in CHANNELS]
    ax.plot(x, quiet, color=GREY, lw=1, ls=':', marker='.', ms=4, label='Quiet, no denoising', zorder=1)
    for t, (colour, marker, line, name) in STYLE.items():
        if any((cond, t, N) not in wer for N in CHANNELS + [0]):
            continue
        v = np.array([wer[(cond, t, N)] for N in CHANNELS])
        xs = x + offset[t]
        ax.errorbar(xs, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=colour, lw=1.6, ls=line,
                    marker=marker, ms=4.5, mec='white', mew=0.6, elinewidth=0.7, capsize=1.5, label=name, zorder=3)
        m, b, h = wer[(cond, t, 0)]
        ax.errorbar([x_unvoc + offset[t]], [m], yerr=[[m - b], [h - m]], color=colour, marker=marker, ms=4.5,
                    mec='white', mew=0.6, elinewidth=0.7, capsize=1.5, ls='none', zorder=3)
        top = max(top, v[:, 2].max(), h)
    ax.axvline((x[-1] + x_unvoc) / 2, color=GREY, lw=0.5, ls='-', alpha=0.5)   # separates vocoded and unvocoded
    ax.set_xticks(list(x) + [x_unvoc], [str(N) for N in CHANNELS] + ['unvoc.'])
    ax.set_xlabel('Vocoder channels')
    ax.set_title(f'{TITLE[noise]}, {SNR} dB SNR', fontsize=8)
    ax.grid(axis='y', color='#e4e3df', lw=0.5)
    ax.set_axisbelow(True)
axes[0].set_ylabel('Word error rate (%)')
axes[0].set_ylim(0, max(105, top + 3))
handles, names = axes[0].get_legend_handles_labels()
order = [names.index(s[3]) for s in STYLE.values() if s[3] in names] + [names.index('Quiet, no denoising')]
fig.legend([handles[i] for i in order], [names[i] for i in order], loc='upper center', ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.92))
for ext in ('pdf', 'png'):
    fig.savefig(f'{FOLDER}/fig1_wer.{ext}', bbox_inches='tight')

# ---- Figure 2: equivalent channels at 8 channels ----
# A dot = N_eq; a bar = its 95 % CI. Vertical line at 8: "the denoiser is worth no channel".
# Values outside the measured range (< 4 or > 22) are drawn at the edge, with an arrow.
eq = {}
for r in csv.DictReader(open(f'{FOLDER}/equivalent_channels.csv')):
    if int(r['N0']) == 8 and r['cond'].endswith(f'_{SNR}'):
        eq[(r['cond'].split('_')[0], r['treat'])] = tuple(float(r[k]) for k in ('n_eq', 'ci_low', 'ci_high'))
lines = [(b, t) for b in ('ssn', 'babble') for t in ('wiener', 'dfn3') if (b, t) in eq]
left, right = np.log2(4) - 0.15, np.log2(22) + 0.15


def clip(v):
    """Position on the axis; a censored (infinite) value is drawn just at the edge of the plot."""
    return left if v == -np.inf else right if v == np.inf else np.log2(v)


fig, ax = plt.subplots(figsize=(3.5, 1.7))           # 3.5 inches = one IEEE column
for i, (b, t) in enumerate(lines):
    colour, marker, _, name = STYLE[t]
    neq, low, high = eq[(b, t)]
    y = len(lines) - 1 - i
    ax.plot([clip(low), clip(high)], [y, y], color=colour, lw=1.6, solid_capstyle='butt', zorder=2)
    for v in {low, high}:                              # an outward arrow for each infinite bound
        if np.isinf(v):
            way = 1 if v > 0 else -1
            ax.annotate('', xy=(clip(v) + 0.3 * way, y), xytext=(clip(v), y),
                        arrowprops=dict(arrowstyle='-|>', color=colour, lw=1.2, mutation_scale=7, shrinkA=0, shrinkB=0))
    ax.plot([clip(neq)], [y], marker=marker, color=colour, ms=6, mec='white', mew=0.8, ls='none', zorder=3)
    label = '> 22' if neq == np.inf else '< 4' if neq == -np.inf else f'{neq:.1f}'
    ax.annotate(label, (clip(neq), y), xytext=(0, 5), textcoords='offset points', ha='center', fontsize=7,
                color=INK)
ax.axvline(np.log2(8), color=GREY, lw=0.8, ls='--', zorder=1)
SHORT = {'wiener': 'Wiener', 'dfn3': 'DFN3'}         # short names: the figure is one column wide
ax.set_yticks(range(len(lines)), [f'{"SSN" if b == "ssn" else "Babble"}, {SHORT[t]}' for b, t in reversed(lines)])
ax.set_xticks(np.log2(CHANNELS), [str(N) for N in CHANNELS])
ax.set_xlim(left - 0.35, right + 0.35)
ax.set_ylim(-0.6, len(lines) - 0.3)
ax.set_xlabel(f'Equivalent channels without denoising\n(denoiser applied at 8 channels, {SNR} dB SNR)', fontsize=7.5)
ax.grid(axis='x', color='#e4e3df', lw=0.5)
ax.set_axisbelow(True)
ax.spines['left'].set_visible(False)
ax.tick_params(axis='y', length=0)
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(f'{FOLDER}/fig2_equivalent_channels.{ext}', bbox_inches='tight')

# ---- Figure 3: "denoiser - none" difference vs. N (the question of the paper) ----
# Reads contrasts.csv. Above 0 the denoiser hurts Whisper; below, it helps. Same x axis as figure 1: the
# "unvocoded" point is on the right, and the sign reverses between it and the vocoded points.
diffs = {}
for r in csv.DictReader(open(f'{FOLDER}/contrasts.csv')):
    diffs[(r['cond'], r['comparison'], int(r['N']))] = tuple(float(r[k]) for k in ('diff', 'ci_low', 'ci_high'))
offset2 = {'wiener': -0.04, 'dfn3': 0.04}                  # only two series: symmetric shift
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
bottom, top = 0, 0
for ax, noise in zip(axes, ['ssn', 'babble']):
    cond = f'{noise}_{SNR}'
    ax.axhline(0, color=INK, lw=0.8, zorder=2)              # 0 = the denoiser changes nothing
    for t in ('wiener', 'dfn3'):
        colour, marker, line, name = STYLE[t]
        comp = f'{t}-none'
        if any((cond, comp, N) not in diffs for N in CHANNELS + [0]):
            continue
        v = np.array([diffs[(cond, comp, N)] for N in CHANNELS])
        ax.errorbar(x + offset2[t], v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=colour, lw=1.6,
                    ls=line, marker=marker, ms=4.5, mec='white', mew=0.6, elinewidth=0.7, capsize=1.5,
                    label=f'{name} − no denoising', zorder=3)
        m, b, h = diffs[(cond, comp, 0)]
        ax.errorbar([x_unvoc + offset2[t]], [m], yerr=[[m - b], [h - m]], color=colour, marker=marker, ms=4.5,
                    mec='white', mew=0.6, elinewidth=0.7, capsize=1.5, ls='none', zorder=3)
        bottom, top = min(bottom, v[:, 1].min(), b), max(top, v[:, 2].max(), h)
    ax.axvline((x[-1] + x_unvoc) / 2, color=GREY, lw=0.5, ls='-', alpha=0.5)
    ax.set_xticks(list(x) + [x_unvoc], [str(N) for N in CHANNELS] + ['unvoc.'])
    ax.set_xlabel('Vocoder channels')
    ax.set_title(f'{TITLE[noise]}, {SNR} dB SNR', fontsize=8)
    ax.grid(axis='y', color='#e4e3df', lw=0.5)
    ax.set_axisbelow(True)
axes[0].set_ylabel('WER change vs. no denoising\n(percentage points)')
axes[0].set_ylim(bottom - 3, top + 3)
# How to read it, on both sides of 0, between 12 and 16 channels of the first panel (empty area in SSN)
x_text = (np.log2(12) + np.log2(16)) / 2
for text, y, va in (('denoiser hurts ↑', 1.5, 'bottom'), ('denoiser helps ↓', -1.5, 'top')):
    axes[0].text(x_text, y, text, ha='center', va=va, fontsize=6.5, color=GREY)
handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.92))
for ext in ('pdf', 'png'):
    fig.savefig(f'{FOLDER}/fig3_contrasts.{ext}', bbox_inches='tight')
print('figures written to', FOLDER)
