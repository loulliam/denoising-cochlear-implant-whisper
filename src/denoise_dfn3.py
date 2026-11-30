"""Apply DeepFilterNet3 to every mixture: <exp>/mix/<noise>_<snr>/<id>.wav -> <exp>/dfn3/...

The model runs at 48 kHz: input is resampled 16 -> 48 kHz and the output back to 16 kHz. Default settings.
DFN environment (deepfilternet requires numpy<2).
"""

from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np
import soundfile as sf
import torch
from df.enhance import enhance, init_df
from scipy.signal import resample_poly

from common import FS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('exp', help='experiment folder written by prep_data.py')
    args = parser.parse_args()
    model, state, name = init_df()
    assert name == 'DeepFilterNet3', name  # init_df returns the folder name of the loaded model
    print('model:', name, 'sr', state.sr(), flush=True)

    files = sorted(glob.glob(f'{args.exp}/mix/*/*.wav'))
    t0, audio = time.time(), 0.0
    for i, path in enumerate(files):
        cond, uid = path.split('/')[-2], os.path.basename(path)
        x, fs = sf.read(path, dtype='float32')
        assert fs == FS
        upsampled = torch.from_numpy(resample_poly(x, 3, 1).astype(np.float32))[None]
        y = enhance(model, state, upsampled).squeeze().numpy()
        y = resample_poly(y, 1, 3).astype(np.float32)
        assert len(y) == len(x), (len(y), len(x))
        os.makedirs(f'{args.exp}/dfn3/{cond}', exist_ok=True)
        sf.write(f'{args.exp}/dfn3/{cond}/{uid}', y, FS, subtype='FLOAT')
        audio += len(x) / FS
        if i % 60 == 0:
            print(i, len(files), round(time.time() - t0), 's', flush=True)
    print('done:', len(files), 'files,', round(audio), 's of audio in', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
