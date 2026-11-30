# Results

Every number of the paper, the slides and the README comes from these files. They are the outputs of the original
run (November 2026); `analyze.py` and `figures.py` rebuild the `analysis_*` folders from the two grid CSVs alone.

| File | Content |
|---|---|
| `manifest.json` | the 60 target sentences: LibriSpeech `id`, `speaker`, `sex`, reference `text`, duration `dur` (s), the 8 `babble_speakers` mixed with it |
| `results_small.en.csv` | main grid: 133 conditions × 60 sentences = 7,980 transcriptions by Whisper small.en |
| `results_base.en.csv` | control: core block only, 49 conditions × 60 sentences = 2,940 transcriptions by Whisper base.en |
| `analysis_<model>/wer.csv` | corpus WER of each condition with its 95% bootstrap confidence interval |
| `analysis_<model>/contrasts.csv` | WER differences between treatments, same sentences |
| `analysis_<model>/equivalent_channels.csv` | how many vocoder channels a denoiser is worth |
| `analysis_small.en/fig_*.pdf, .png` | figures drawn from these tables (`fig_contrasts` is the figure of the paper) |

## Columns

**Grid CSVs** (`results_<model>.csv`, one row per sentence and condition)

- `model`: Whisper model; `cond`: `quiet`, or noise and SNR (`ssn_+5`, `babble_+0`…; `ssn` = speech-shaped noise);
  `treat`: denoiser (`none`, `wiener`, `dfn3` = DeepFilterNet3); `N`: vocoder channels, **0 = unvocoded** (natural
  speech); `id`: sentence.
- `S`, `D`, `I`: substitutions, deletions and insertions against the normalized reference; `Nw`: words in the
  reference; `hyp`: Whisper's normalized transcription. WER of a set of rows = Σ(S + D + I) / ΣNw.

**`wer.csv`**: `cond`, `treat`, `N`, `wer` (%), `ci_low`, `ci_high`.

**`contrasts.csv`**: `comparison` = `a-b` (e.g. `dfn3-none`), `diff` = WER(a) − WER(b) in percentage points
(negative: `a` helps), `ci_low`/`ci_high` = paired bootstrap over sentences, `ci_spk_low`/`ci_spk_high` = bootstrap
over speakers (sensitivity analysis), `primary` = `yes` for the 6 contrasts fixed before the measurements
(8 channels, +5 dB).

**`equivalent_channels.csv`**: `N0` = channels at which the denoiser is applied, `wer` = WER obtained with it,
`n_eq` = number of channels giving that WER without a denoiser, with its 95% interval. The curve is never
extrapolated: `-inf` means "fewer than 4" (worse than the 4-channel condition), `inf` means "more than 22", `nan`
means undefined (the no-denoiser curve is flat, as in babble at 0 dB where every vocoded condition exceeds 100% WER).

A WER can exceed 100%, because insertions count as errors.
