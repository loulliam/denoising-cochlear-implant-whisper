"""Apply the Wiener filter to every mixture: <exp>/mix/<noise>_<snr>/<id>.wav -> <exp>/wiener/...

Usage: denoise_wiener.py <exp>        (evaluation environment)
"""
import sys, glob, os
import numpy as np, soundfile as sf
from wiener import wiener

EXP = sys.argv[1]
files = sorted(glob.glob(f'{EXP}/mix/*/*.wav'))
for f in files:
    cond, uid = f.split('/')[-2], os.path.basename(f)
    x, fs = sf.read(f, dtype='float64')
    y = wiener(x, fs)
    assert len(y) == len(x)
    os.makedirs(f'{EXP}/wiener/{cond}', exist_ok=True)
    sf.write(f'{EXP}/wiener/{cond}/{uid}', y.astype(np.float32), fs, subtype='FLOAT')
print(len(files), 'files denoised by the Wiener filter')
