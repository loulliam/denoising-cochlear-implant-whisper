"""Settings and helpers shared by the scripts: signal conventions, loading, Whisper decoding, figure style.

Everything here was fixed before the measurements (see docs/protocol.md). Whisper is imported lazily, so this module
also loads in the DeepFilterNet environment and in the tests.
"""

from __future__ import annotations

import os

import numpy as np
import soundfile as sf

from vocoder import FS, carrier_seed, vocode

LEAD = int(0.5 * FS)  # 0.5 s noise-only lead-in before each mixture, removed after denoising
LEVEL = 0.07  # RMS level of every signal given to Whisper
CHANNELS = (4, 6, 8, 12, 16, 22)  # vocoder channel counts; N = 0 elsewhere means "unvocoded"
TREATMENTS = ('none', 'wiener', 'dfn3')
DEMO_SENTENCE = '1188-133604-0010'  # sentence used for the demo sounds of the slides

# Figure style: each treatment has a color AND a marker AND a line style (readable in black and white and by
# color-blind readers). (color, marker, line style, label)
STYLE = {
    'none': ('#2a78d6', 'o', '-', 'No denoising'),
    'wiener': ('#eb6834', 's', '--', 'Wiener filter'),
    'dfn3': ('#1baf7a', '^', '-.', 'DeepFilterNet3'),
}
GREY, INK = '#8a8985', '#2b2b29'


def data_dir(exp: str) -> str:
    """Folder next to <exp> where the Whisper models are downloaded."""
    return os.path.join(os.path.dirname(os.path.abspath(exp)), 'data')


def signal_path(exp: str, cond: str, treat: str, uid: str) -> str:
    """Path of a sentence: clean target, noisy mixture ('none'), or denoised mixture."""
    if cond == 'quiet':
        return f'{exp}/targets/{uid}.wav'
    if treat == 'none':
        return f'{exp}/mix/{cond}/{uid}.wav'
    return f'{exp}/{treat}/{cond}/{uid}.wav'


def load_signal(exp: str, cond: str, treat: str, uid: str) -> np.ndarray | None:
    """The 16 kHz signal without its lead-in, or None if the file does not exist yet."""
    path = signal_path(exp, cond, treat, uid)
    if not os.path.exists(path):
        return None
    x, fs = sf.read(path, dtype='float64')
    assert fs == FS
    return x if cond == 'quiet' else x[LEAD:]


def heard_signal(x: np.ndarray, n_channels: int, uid: str) -> np.ndarray:
    """The signal as given to Whisper: vocoded if n_channels > 0 (carrier seeded by the sentence), at RMS LEVEL."""
    if n_channels:
        x = vocode(x, n_channels, seed=carrier_seed(uid))
    return x / np.sqrt(np.mean(x**2)) * LEVEL


def load_whisper(name: str, exp: str):
    """A faster-whisper model with the settings of the study (int8, CPU, 8 threads)."""
    from faster_whisper import WhisperModel

    return WhisperModel(name, device='cpu', compute_type='int8', cpu_threads=8, download_root=data_dir(exp))


def transcribe(model, x: np.ndarray, uid: str) -> str:
    """Raw Whisper transcription of x, decoded as in the study.

    Standard Whisper decoding (Radford et al., 2023): if the output loops or is unlikely, it is retried at a higher
    temperature. The sampling is seeded per sentence, so results are reproducible.
    """
    import ctranslate2

    ctranslate2.set_random_seed(int(uid.replace('-', '')) % 2**31)
    segments, _ = model.transcribe(
        x.astype(np.float32), language='en', beam_size=5, condition_on_previous_text=False, vad_filter=False
    )
    return ' '.join(s.text for s in segments)
