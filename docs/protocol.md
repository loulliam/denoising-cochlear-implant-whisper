# Experimental protocol

This document records how the experiment was designed and run: what was fixed before the measurements, what was
decided afterwards, every processing setting, and the checks behind the results in [`results/`](../results).
The paper ([`paper/paper.pdf`](../paper/paper.pdf)) gives the short version.

## 1. What was fixed before the measurements, and what was not

**Fixed on 2026-11-16, before the grid was run, and never changed afterwards** (recorded in my working notes on
that date; this was not an external preregistration, so the dates below cannot be checked from this repository):

- the stimuli, the processing chain and every setting listed in sections 2 and 3 (no parameter was tuned on the
  results);
- the grid of conditions (section 4) and all random seeds;
- three hypotheses, stated as expectations:
  - **H1.** In stationary noise, both denoisers reduce the WER from 8 channels upward, and DeepFilterNet3 performs at
    least as well as the Wiener filter.
  - **H2.** In babble (vocoded speech), the Wiener filter brings almost nothing, because its noise estimate assumes a
    stable noise; DeepFilterNet3 brings a smaller gain than in speech-shaped noise.
  - **H3.** On unvocoded speech, the denoisers do not help, or even degrade performance: Whisper is already robust,
    and denoising introduces artifacts.
- six primary contrasts, all at 8 channels and +5 dB SNR: Wiener − none, DFN3 − none and DFN3 − Wiener, in each of
  the two noises (flagged `primary` in `contrasts.csv`).

**Decided after seeing the results (2026-11-17):** the framing of the paper. The study was first designed around
the question *"how many vocoder channels is a denoiser worth?"* (the equivalent-channels analysis, shown in
[`fig_equivalent_channels`](../results/analysis_small.en/fig_equivalent_channels.png) and not included in the paper). Once the grid was complete, the paper was
written around a different reading of the same data: whether the effect of denoising **changes sign** between
unvocoded and vocoded speech. That reading relies on the contrasts at N = 0 (which test H3) as much as on the
primary contrasts at 8 channels (which test H1 and H2). The hypotheses themselves were not rewritten, and no
setting was changed; but the sign-reversal question and the title were not fixed in advance.

## 2. Stimuli (`src/prep_data.py`, seed 20261116)

- **Corpus:** LibriSpeech test-clean (Panayotov et al., 2015, CC BY 4.0), 40 speakers (20 F, 20 M), 16 kHz mono.
- **Targets:** 60 sentences from 10 speakers (5 F: 1580, 1995, 2961, 5683, 6829; 5 M: 1188, 1320, 4077, 5639, 8224),
  6 sentences each, 4 to 12 s long. 418.8 s of audio, 1,173 words after text normalization. List in
  [`results/manifest.json`](../results/manifest.json).
- **Speech-shaped noise (SSN):** long-term average spectrum of the 60 sentences with random phase, a new sample for
  each sentence.
- **Babble:** 8 talkers (4 F + 4 M) drawn among the 30 non-target speakers, a new draw for each sentence, all
  talkers at the same RMS level.
- **SNR:** global RMS of the sentence against the RMS of the noise over the same span. Quiet, +10, +5 (main) and
  0 dB; for a given sentence, the same noise sample is used at the three SNRs.
- **Lead-in:** 0.5 s of noise alone precedes each mixture, so that the Wiener filter can estimate the noise. It is
  removed after denoising and before the vocoder, for every treatment.

## 3. Processing chain (identical for every condition)

`sentence + noise (SNR) → denoiser (none | Wiener | DFN3) → lead-in removed → N-channel vocoder (or none) →
RMS level 0.07 → Whisper → text normalization → WER`

- **Wiener filter** (`src/wiener.py`, written for this study): STFT with 512-point Hann windows (32 ms) and a
  128-sample hop (75 % overlap); noise power = mean |Y|² over the lead-in, then **kept fixed**; decision-directed a
  priori SNR (α = 0.98, floor −25 dB); gain ξ/(1+ξ); noisy phase; overlap-add (Ephraim & Malah, 1984; Scalart &
  Vieira Filho, 1996).
- **DeepFilterNet3** (`src/denoise_dfn3.py`): `deepfilternet` 0.5.6, model name checked at run time, default
  settings, resampled 16 → 48 → 16 kHz with `resample_poly`. Separate environment (Python 3.11, PyTorch 2.1.2 CPU,
  NumPy 1.26.4).
- **Noise vocoder** (`src/vocoder.py`, written for this study): bands equally spaced on the Greenwood map
  (A = 165.4, a = 2.1, k = 0.88) between 188 and 7,000 Hz; 3rd-order Butterworth band-pass filters applied with
  `sosfiltfilt`; Hilbert envelope smoothed at 160 Hz (4th order); band-limited white-noise carrier, each band
  rescaled to the RMS of the original band. **N ∈ {4, 6, 8, 12, 16, 22}**, plus unvocoded (N = 0). The carrier seed
  depends on the sentence, so that all treatments of a sentence share the same carrier (pairing).
- **Listener:** faster-whisper 1.2.1 (CTranslate2 4.9.0), int8, CPU, 8 threads. **small.en** as the main listener,
  **base.en** as a control on the core block. English, beam size 5, no VAD, no conditioning on previous text,
  standard temperature fallback, sampling seed set per sentence.
- **Scoring:** `EnglishTextNormalizer` (whisper-normalizer 1.0.1) applied to reference and hypothesis;
  substitutions, deletions and insertions counted by `jiwer` 4.0.0 and stored per sentence. An empty hypothesis
  counts as all words deleted. WER = total errors / total reference words (corpus WER, not a mean of sentence WERs).

## 4. Grid

| Block | Conditions | Count | Run time |
|---|---|---|---|
| Core | quiet × 7 + {SSN, babble} × +5 dB × 3 treatments × 7 vocoder settings | 49 | small.en ≈ 2 h 35 |
| Extended | {SSN, babble} × {+10, 0 dB} × 3 × 7 | 84 | small.en ≈ 5 h 10 |
| base.en control | core block only | 49 | ≈ 1 h 25 |

small.en: 133 conditions × 60 sentences = 7,980 transcriptions (27,890 s on CPU).

## 5. Statistics (`src/analyze.py`)

- **Contrast** = WER with a denoiser − WER without it, in percentage points, on the same sentences. Negative means
  that the denoiser helps.
- **Confidence intervals:** 95% percentile intervals from a paired bootstrap over sentences (10,000 resamples,
  seed 20261117). The same resamples are shared by all conditions, so a contrast is always computed on the same
  sentences. A speaker-level bootstrap (resampling the 10 speakers with their 6 sentences) is reported as a
  sensitivity analysis (`ci_spk_*` columns); it changes none of the conclusions of the paper.
- **Equivalent channels:** the number of channels that would give, without a denoiser, the WER obtained with the
  denoiser at N₀ channels (log-linear interpolation of the "none" curve, never extrapolated: values outside 4–22 are
  censored: `-inf` in `equivalent_channels.csv`, read "< 4", and `inf`, read "> 22"; `nan` (undefined) when the
  curve is flat).
- **Not done, and stated:** no correction for multiple comparisons (126 contrasts in total). The conclusions rest on
  the hypotheses and on the regularity of the pattern across conditions, not on an isolated contrast. In babble at
  0 dB, all 18 vocoded conditions exceed 100 % WER and the "none" curve is flat: these conditions are saturated and
  are described without interpreting their sign.

## 6. Checks

- Signal lengths are unchanged by both denoisers (assertions in the scripts).
- Quiet, unvocoded WER: 3.1 %.
- Wiener filter (`src/check_wiener.py`): reconstruction error 8.3·10⁻¹⁷ when the gain is 1. SNR gain measured by
  applying the same gains to speech and noise separately: +8.5 / +10.4 / +12.5 dB in SSN (at +10 / +5 / 0 dB) but
  only +2.5 / +2.5 / +2.1 dB in babble, which is the mechanism behind H2.
- The demo sounds of the slides are exactly the signals Whisper heard: `src/demo_sounds.py --verify` transcribes
  them again and obtains the 10 transcriptions of the grid, word for word.

## 7. Reproducibility

Re-run of the code of this repository on 2026-11-30, against the files of the original run. The scripts were then
restructured for publication (shared module, command-line arguments, formatting); the whole table was checked again
after that change, with the same results.

| Step | Result |
|---|---|
| `prep_data.py` (targets, 360 mixtures) | identical, sample for sample |
| `denoise_wiener.py` (360 files) | identical, sample for sample |
| `denoise_dfn3.py` (360 files) | max. difference 1.4·10⁻⁶ (−115 dB relative energy): PyTorch on CPU is not bit-exact across sessions; identical between two runs of the same session |
| `run_grid.py --smoke` (6 conditions, 360 transcriptions) | 360/360 transcriptions and error counts identical |
| `analyze.py` (small.en, base.en) | identical tables |
| `demo_sounds.py --verify` | 10 sounds identical, 10/10 transcriptions identical |

`prep_data.py` draws utterances by index, so its output depends on the order in which utterances are listed. The
first version listed them in filesystem order, which is not portable; the order of the original run was recovered
(by replaying the random generator against the original files) and is now pinned in
[`src/chapter_order.json`](../src/chapter_order.json).
