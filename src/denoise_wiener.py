"""Apply the Wiener filter to every mixture: <exp>/mix/<noise>_<snr>/<id>.wav -> <exp>/wiener/... (evaluation env.)"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import soundfile as sf

from common import LEAD
from wiener import wiener


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exp', help='experiment folder written by prep_data.py')
    args = parser.parse_args()
    files = sorted(glob.glob(f'{args.exp}/mix/*/*.wav'))
    for path in files:
        cond, name = path.split('/')[-2], os.path.basename(path)
        x, fs = sf.read(path, dtype='float64')
        y = wiener(x, fs, lead_s=LEAD / fs)
        assert len(y) == len(x)
        os.makedirs(f'{args.exp}/wiener/{cond}', exist_ok=True)
        sf.write(f'{args.exp}/wiener/{cond}/{name}', y.astype(np.float32), fs, subtype='FLOAT')
    print(len(files), 'files denoised by the Wiener filter')


if __name__ == '__main__':
    main()
