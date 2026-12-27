"""build_store.py <dataset>: save every image after Resize(256, bicubic) and verify a sample."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.datasets import ImageFolder
import config
from revision import STORE, stored_loader
name = sys.argv[1]
root = {'aid': config.aid_root, 'nwpu': config.nwpu_root, 'rssdivcs': config.rssdivcs_root + '/images'}[name]
resize = transforms.Resize(256, 3)
def load(p):
    with open(p, 'rb') as f: return np.asarray(resize(Image.open(f).convert('RGB')))
if __name__ == '__main__':
    STORE.mkdir(parents=True, exist_ok=True)
    paths = [p for p, _ in ImageFolder(root).samples]
    out = np.lib.format.open_memmap(STORE / f'{name}.npy', 'w+', np.uint8, (len(paths), 256, 256, 3))
    with ProcessPoolExecutor(8) as ex:
        for i, x in enumerate(ex.map(load, paths, chunksize=64)): out[i] = x
    out.flush(); (STORE / f'{name}.json').write_text(json.dumps(paths))
    L = stored_loader(name)
    for i in np.random.RandomState(0).choice(len(paths), 200, replace=False):
        a = resize(Image.open(paths[i]).convert('RGB')); b = resize(L(paths[i]))
        assert (np.asarray(a) == np.asarray(b)).all()
    print(name, out.shape, 'verified identical on 200 images')
