"""Apply DeepFilterNet3 to every mixture: <exp>/mix/<noise>_<snr>/<id>.wav -> <exp>/dfn3/...

Usage: denoise_dfn3.py <exp>          (DFN environment: deepfilternet requires numpy<2)
The model runs at 48 kHz: input is resampled 16 -> 48 kHz and the output back to 16 kHz. Default settings.
"""
import sys, glob, os, time
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from df.enhance import init_df, enhance
EXP = sys.argv[1]
model, st, name = init_df()
assert name == 'DeepFilterNet3', name          # init_df returns the folder name of the loaded model
print('model:', name, 'sr', st.sr(), flush=True)
files = sorted(glob.glob(f'{EXP}/mix/*/*.wav'))
t0 = time.time(); audio = 0
for i, f in enumerate(files):
    cond = f.split('/')[-2]; uid = os.path.basename(f)
    x, fs = sf.read(f, dtype='float32'); assert fs == 16000
    y = enhance(model, st, torch.from_numpy(resample_poly(x, 3, 1).astype(np.float32))[None]).squeeze().numpy()
    y = resample_poly(y, 1, 3).astype(np.float32)
    assert len(y) == len(x), (len(y), len(x))
    os.makedirs(f'{EXP}/dfn3/{cond}', exist_ok=True)
    sf.write(f'{EXP}/dfn3/{cond}/{uid}', y, 16000, subtype='FLOAT')
    audio += len(x) / 16000
    if i % 60 == 0: print(i, len(files), round(time.time() - t0), 's', flush=True)
print('done:', len(files), 'files,', round(audio), 's of audio in', round(time.time() - t0), 's')
