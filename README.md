# Opposite Effects of Noise Reduction on Whisper for Natural Speech and Cochlear Implant Simulations

[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/paper.pdf)
[![Slides](https://img.shields.io/badge/slides-live%20with%20audio-2a78d6)](https://loulliam.github.io/denoising-cochlear-implant-whisper/)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab)](requirements-eval.txt)
[![Tests](https://github.com/loulliam/denoising-cochlear-implant-whisper/actions/workflows/tests.yml/badge.svg)](.github/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)

**Does a denoiser help a speech recognizer or hurt it, and is the answer the same with and without a cochlear
implant simulation?** I measured it on 60 LibriSpeech sentences, with two denoisers (a Wiener filter I implemented
and the pretrained DeepFilterNet3), a noise vocoder I implemented to simulate the implant, and Whisper as the
listener: 7,980 transcriptions with the main model (10,920 with the base.en control).

**Result: the sign reverses.** In speech-shaped noise at +5 dB, DeepFilterNet3 *raises* Whisper's word error rate
by 3.7 points on natural speech but *lowers* it by 23.4 points through an 8-channel implant simulation; the Wiener
filter reverses too. In babble, only DeepFilterNet3 reverses. An evaluation of a denoiser for implant users that
skips the simulation can therefore reach the opposite conclusion.

<p>
  <img src="slides/assets/fig/contrast_ssn.png" alt="WER change due to denoising in speech-shaped noise, per vocoder channel count" width="49%">
  <img src="slides/assets/fig/contrast_babble.png" alt="WER change due to denoising in babble, per vocoder channel count" width="49%">
</p>

*WER with a denoiser minus WER without it (percentage points), Whisper small.en, +5 dB SNR. Below 0 the denoiser
helps; above 0 it hurts. Bars: 95% bootstrap confidence intervals. The same data in paper format:
[`fig_contrasts`](results/analysis_small.en/fig_contrasts.png).*

Individual seminar project by an engineering student at Télécom SudParis (Institut Polytechnique de Paris), done
during an exchange semester at the University of Ljubljana (Faculty of Computer and Information Science), for the
course *Computer-Based Sound Production*. The experiment was run in mid-November 2026 and presented on
20 November 2026; this repository is a cleaned-up public snapshot of the project (the working history was not kept).

| Resource | Link |
|---|---|
| **Paper** (IEEE format, 3 pages) | [`paper/paper.pdf`](paper/paper.pdf) |
| **Slides with audio demos** (listen to what Whisper heard) | [live version](https://loulliam.github.io/denoising-cochlear-implant-whisper/) · [PDF](slides/slides.pdf) |
| **All results** (per-sentence transcriptions, tables, figures) | [`results/`](results) |
| **Protocol** (settings, hypotheses, checks, reproducibility) | [`docs/protocol.md`](docs/protocol.md) |

## Key numbers

Contrast = WER with denoiser − WER without, in percentage points [95% CI]; Whisper small.en, +5 dB SNR.

| Noise | Denoiser | Natural speech | 8-channel simulation | Sign reverses? |
|---|---|---|---|---|
| Speech-shaped | Wiener | +3.4 [+1.2, +6.0] | −7.2 [−11.9, −2.4] | yes |
| Speech-shaped | DeepFilterNet3 | +3.7 [+1.5, +6.0] | **−23.4** [−28.7, −18.3] | yes |
| 8-talker babble | Wiener | +7.3 [+3.9, +11.2] | +8.4 [−0.3, +17.1] | no |
| 8-talker babble | DeepFilterNet3 | +17.4 [+12.5, +22.6] | −9.7 [−17.2, −2.3] | yes |

On natural speech Whisper is already good (6.6 % WER in speech-shaped noise), so a denoiser has little to gain and
its artifacts can cost errors; through the simulation the WER is 51.9 %, leaving much more to gain. One plausible
explanation, not tested here, is that the denoiser separates speech from noise before the vocoder discards the
fine structure that would otherwise help to do so. The Wiener filter measures the noise once and assumes it stays
constant, which suits stationary noise but not babble: it improves the SNR by 10.4 dB in speech-shaped noise but
only by 2.5 dB in babble.

## Method

```mermaid
flowchart LR
    A["LibriSpeech<br/>60 sentences, 10 speakers"] --> B["+ noise<br/>speech-shaped or babble<br/>+10 / +5 / 0 dB"]
    B --> C["Denoiser<br/>none · Wiener · DeepFilterNet3"]
    C --> D["Noise vocoder<br/>none or 4–22 channels"]
    D --> E["Whisper<br/>small.en (base.en control)"]
    E --> F["Word error rate<br/>paired bootstrap CIs"]
```

| Component | Origin |
|---|---|
| Wiener filter (decision-directed a priori SNR) | **implemented here**, [`src/wiener.py`](src/wiener.py) |
| Noise vocoder (Greenwood-spaced bands, Hilbert envelopes) | **implemented here**, [`src/vocoder.py`](src/vocoder.py) |
| Stimuli: speech-shaped noise, 8-talker babble, mixing | **implemented here**, [`src/prep_data.py`](src/prep_data.py) |
| Paired bootstrap, speaker-level bootstrap, equivalent channels | **implemented here**, [`src/analyze.py`](src/analyze.py) |
| DeepFilterNet3 | pretrained model (`deepfilternet` 0.5.6) |
| Whisper small.en / base.en | pretrained models (`faster-whisper` 1.2.1) |

All settings, the grid and three hypotheses were fixed before running the experiment (recorded in my notes on
2026-11-16; not externally preregistered). The sign-reversal framing of the paper was chosen afterwards, once the
results were in; [`docs/protocol.md`](docs/protocol.md) details what was fixed when.

## More results

**Word error rate vs. number of channels.** The vocoder alone costs a lot in noise (6.6 % → 51.9 % at 8 channels
in speech-shaped noise), which is what leaves a denoiser so much room. The WER can exceed 100% because Whisper
inserts words that were never said.

![WER vs. number of vocoder channels](results/analysis_small.en/fig_wer_vs_channels.png)

**Equivalent channels.** At 8 channels in speech-shaped noise, the Wiener filter is worth 12.4 channels without
denoising, and DeepFilterNet3 more than 22 (the largest number tested).

<img src="results/analysis_small.en/fig_equivalent_channels.png" alt="Equivalent channels of each denoiser" width="420">

**Robustness.**
- *Across all SNRs (+10, +5, 0 dB) and channel counts:* in speech-shaped noise, 32 of the 36 vocoded contrasts
  (6 channel counts × 3 SNRs × 2 denoisers) are significantly negative and none significantly positive; on natural
  speech, all 12 contrasts (2 noises × 3 SNRs × 2 denoisers) are positive, 11 significantly.
- *Speaker-level bootstrap:* none of the eight conclusions of the table above changes.
- *Smaller listener (Whisper base.en):* the reversal in speech-shaped noise holds for both denoisers; in babble,
  the gain of DeepFilterNet3 through the simulation is no longer significant.

  | Noise | Denoiser | Natural speech | 8 channels |
  |---|---|---|---|
  | Speech-shaped | Wiener | +5.1 [+1.3, +10.5] | −12.0 [−18.4, −5.7] |
  | Speech-shaped | DeepFilterNet3 | +4.3 [+0.8, +8.2] | −25.9 [−31.8, −20.4] |
  | Babble | Wiener | +9.5 [+5.3, +14.0] | +3.2 [−5.9, +12.4] |
  | Babble | DeepFilterNet3 | +16.0 [+11.9, +20.6] | −4.3 [−16.9, +7.9] |

**Limitations.** Whisper is not a patient and a vocoder is not an implant (no current spread, no
electrode–frequency mismatch); the Whisper models are small; 60 sentences, synthetic noises and a single Wiener
implementation; no correction for multiple comparisons. The agreement with human-listener studies discussed in
the paper concerns the direction of effects, not their size.

## Repository layout

```
├── paper/          paper.pdf and its LaTeX sources
├── slides/         interactive slides (reveal.js, audio demos) and a PDF export
├── src/            the whole pipeline, one script per step
├── tests/          unit tests of the Wiener filter, the vocoder and the equivalent-channels interpolation
├── results/        grid outputs (one row per sentence and condition), analysis tables and figures
└── docs/           experimental protocol
```

| Script | Step |
|---|---|
| `common.py` | shared settings (lead-in, level, channel counts), signal loading, Whisper decoding |
| `prep_data.py` | picks the 60 sentences, builds the noises, writes the noisy mixtures |
| `wiener.py`, `check_wiener.py` | Wiener filter, and its sanity checks (transparency, SNR gain) |
| `denoise_wiener.py`, `denoise_dfn3.py` | denoise every mixture |
| `vocoder.py` | noise vocoder (cochlear implant simulation) |
| `run_grid.py` | vocoder + Whisper + WER over the grid, resumable |
| `analyze.py` | corpus WER, bootstrap confidence intervals, contrasts, equivalent channels |
| `figures.py`, `slide_figures.py` | result figures (paper format); slide figures, spectrograms and transcriptions |
| `demo_sounds.py` | demo sounds exactly as Whisper heard them (`--verify` proves it) |

## Reproducing

The data and intermediate audio (≈ 1.5 GB) are not versioned; the scripts rebuild them. Two Python 3.11
environments are needed, because `deepfilternet` requires NumPy < 2.

```bash
python3.11 -m venv .venv-eval && .venv-eval/bin/pip install -r requirements-eval.txt
python3.11 -m venv .venv-dfn && .venv-dfn/bin/pip install torch==2.1.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cpu && .venv-dfn/bin/pip install -r requirements-dfn.txt
```

```bash
mkdir -p data && curl -L https://www.openslr.org/resources/12/test-clean.tar.gz | tar -xz -C data
```

```bash
cd src
../.venv-eval/bin/python prep_data.py ../data/LibriSpeech/test-clean ../exp   # stimuli
../.venv-eval/bin/python denoise_wiener.py ../exp
../.venv-dfn/bin/python denoise_dfn3.py ../exp
../.venv-eval/bin/python run_grid.py ../exp small.en                           # ≈ 7 h 45 on CPU
../.venv-eval/bin/python run_grid.py ../exp base.en --core                     # ≈ 1 h 25
../.venv-eval/bin/python analyze.py ../exp small.en && ../.venv-eval/bin/python analyze.py ../exp base.en
../.venv-eval/bin/python figures.py ../exp small.en
../.venv-eval/bin/python demo_sounds.py ../exp --verify && ../.venv-eval/bin/python slide_figures.py ../exp ../slides
```

To redo only the statistics and figures from the published transcriptions, without any audio, copy `results/` to
`exp/` and run `analyze.py` and `figures.py` (a few minutes); every script has a `--help`. Seeds are fixed
throughout: re-running this code reproduces the stimuli, the Wiener outputs, the analysis tables and the demo
transcriptions exactly; DeepFilterNet3 outputs match to within 10⁻⁶ (PyTorch on CPU
is not bit-exact across sessions). Details in [`docs/protocol.md`](docs/protocol.md#7-reproducibility).
The unit tests and the linter run without any data: `pip install pytest ruff && pytest && ruff check .`

## Use of AI tools

Claude (Anthropic) helped me find and understand the articles. For the code, I asked it how to implement some
functions and to explain its suggestions, then wrote the code myself, with only the standard (non-AI) autocompletion
of my editor; it also helped me correct and rephrase the paper. The experimental design, the analysis and the conclusions are mine. This public
version of the repository was prepared with Claude's help after the course ended: translation of my code comments
from French, restructuring of the scripts (shared module, command-line arguments, unit tests, checked to give
identical results), README and packaging.

## Citation

```bibtex
@misc{benois2026denoising,
  author = {Benois, Loup},
  title  = {Opposite Effects of Noise Reduction on Whisper for Natural Speech and Cochlear Implant Simulations},
  year   = {2026},
  note   = {Seminar work, Computer-Based Sound Production, University of Ljubljana},
  url    = {https://github.com/loulliam/denoising-cochlear-implant-whisper}
}
```

## License and credits

Code: [MIT](LICENSE). Paper, slides, figures and result tables: [CC BY 4.0](LICENSE-CC-BY-4.0.md).
The demo sounds are derived from [LibriSpeech](https://www.openslr.org/12) (Panayotov et al., 2015; CC BY 4.0).
Slides built with [reveal.js](https://revealjs.com) (MIT, license in `slides/vendor/reveal/`). Denoising by
[DeepFilterNet](https://github.com/Rikorose/DeepFilterNet); transcription by
[Whisper](https://github.com/openai/whisper) through [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
