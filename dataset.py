import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def load_array(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path, allow_pickle=False)
    else:
        arr = np.asarray(Image.open(path))
    if arr.ndim == 3:
        # SAR inputs are treated as grayscale; average channels if RGB.
        arr = arr[..., :3].astype(np.float32).mean(axis=-1)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {arr.shape}")
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def normalize_sar(arr, mode="minmax"):
    # Min-max normalization is robust for varied SAR intensity ranges.
    if mode == "log":
        arr = np.log1p(np.maximum(arr, 0))
    lo, hi = np.percentile(arr, [1, 99])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    arr = np.clip(arr, lo, hi)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


class SARDataset(Dataset):
    def __init__(self, root, image_size=256, normalize="minmax"):
        self.paths = []
        for path in glob.glob(os.path.join(root, "**", "*"), recursive=True):
            if os.path.isfile(path):
                ext = os.path.splitext(path)[1].lower()
                if ext == ".npy" or ext in IMAGE_EXTS:
                    self.paths.append(path)
        self.paths.sort()
        if not self.paths:
            raise RuntimeError(
                f"No .npy/.png/.jpg/.tif images found under '{root}'. "
                "Place your SAR images there."
            )
        self.image_size = image_size
        self.normalize = normalize

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        arr = load_array(self.paths[idx])
        arr = normalize_sar(arr, self.normalize)
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        tensor = torch.nn.functional.interpolate(
            tensor, size=(self.image_size, self.image_size),
            mode="bilinear", align_corners=False
        )
        return tensor.squeeze(0)
