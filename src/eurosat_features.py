"""Frozen SSL4EO-S12 MoCo ResNet-50 features for EuroSAT, Sentinel-2 (13 bands) or Sentinel-1 (VV, VH).

Both encoders share architecture, pretraining method and pretraining sites. Input scaling is the one
TorchGeo registers for each checkpoint. Usage: python -m src.eurosat_features {ms,sar} <image root> <gpu>
"""
import hashlib, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, tifffile, timm, torch
from torch.nn import functional as F
from .common import write_json

BASE = Path(os.environ.get("REVISION_DATA", "revision_data"))

# EuroSAT stores B8A last; the encoder expects it after B8.
EUROSAT = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09", "B10", "B11", "B12", "B8A"]
ENCODER = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]
SETUP = {
    "ms": dict(weights="resnet50_sentinel2_all_moco-df8b932e.pth", order=[EUROSAT.index(b) for b in ENCODER],
               mean=[0.0] * 13, std=[10000.0] * 13),
    "sar": dict(weights="resnet50_sentinel1_all_moco-906e4356.pth", order=[0, 1], mean=[-12.59, -20.26], std=[5.26, 5.91]),
}


def read(path, bands):
    x = np.asarray(tifffile.imread(path)).astype(np.float32)
    if x.shape[0] == bands and x.shape[-1] != bands:
        x = x.transpose(1, 2, 0)
    if x.shape != (64, 64, bands):
        raise ValueError(f"{path}: {x.shape}")
    return x


@torch.inference_mode()
def main(kind, root, gpu):
    s = SETUP[kind]; bands = len(s["order"]); device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_per_process_memory_fraction(6 * 2**30 / torch.cuda.get_device_properties(device).total_memory, device)
    folders = sorted(p for p in Path(root).iterdir() if p.is_dir())
    assert len(folders) == 10
    rows = [(str(p), k, f.name) for k, f in enumerate(folders) for p in sorted(f.glob("*.tif"), key=lambda q: int(q.stem.split("_")[-1]))]
    assert len(rows) == 27000
    model = timm.create_model("resnet50", in_chans=bands, num_classes=0)
    state = torch.load(BASE / "eurosat/weights" / s["weights"], map_location="cpu", weights_only=True)
    result = model.load_state_dict(state, strict=False)
    assert not result.missing_keys and all(k.startswith("fc.") for k in result.unexpected_keys), result
    model.eval().to(device)
    mean, std = (torch.tensor(s[k], device=device)[None, :, None, None] for k in ("mean", "std"))
    out = np.empty((len(rows), 2048), np.float32); total = np.zeros(bands); bad = 0
    with ThreadPoolExecutor(6) as pool:
        for i in range(0, len(rows), 256):
            x = np.stack(list(pool.map(lambda r: read(r[0], bands), rows[i:i + 256])))[..., s["order"]]
            bad += int((~np.isfinite(x)).sum()); total += x.mean((1, 2)).sum(0)
            t = (torch.from_numpy(x).permute(0, 3, 1, 2).to(device) - mean) / std
            t = F.interpolate(t, size=256, mode="bilinear", align_corners=False)[..., 16:240, 16:240]
            out[i:i + len(x)] = model(t).float().cpu().numpy()
    assert bad == 0 and np.isfinite(out).all()
    cache = BASE / "eurosat/features" / kind; cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / "features.npy", out)
    index = pd.DataFrame(rows, columns=["path", "label", "class_name"]); index.insert(0, "row", range(len(index)))
    index["image"] = [Path(p).stem for p in index.path]; index.to_csv(cache / "index.csv", index=False)
    write_json(cache / "manifest.json", dict(kind=kind, encoder="timm resnet50", complete=True, **s, shape=list(out.shape),
               band_means=(total / len(rows)).tolist(), sha256=hashlib.sha256(out.tobytes()).hexdigest()))
    print(kind, out.shape, "band means in encoder order", np.round(total / len(rows), 2).tolist())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
