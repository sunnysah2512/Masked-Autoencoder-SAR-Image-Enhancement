import argparse
import os
import torch
import numpy as np
from PIL import Image
from model import ConvMAE
from dataset import load_array, normalize_sar


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input SAR image (.npy/.png/.tif)")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pth")
    parser.add_argument("--output", default="enhanced_sar.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    size, patch = ckpt["image_size"], ckpt["patch_size"]
    model = ConvMAE(image_size=size, patch_size=patch,
                    mask_ratio=ckpt.get("mask_ratio", 0.8)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    arr = normalize_sar(load_array(args.input))
    original_h, original_w = arr.shape
    x = torch.from_numpy(arr).float()[None, None]
    x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False).to(device)

    with torch.no_grad():
        # MAE trained to reconstruct randomly masked patches; inference uses no masking.
        reconstructed = model.reconstruct(x).clamp(0, 1)
    out = reconstructed.cpu()
    out = torch.nn.functional.interpolate(out, size=(original_h, original_w),
                                          mode="bilinear", align_corners=False)
    out = out.squeeze().numpy()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)).save(args.output)
    print("Saved enhanced image to:", args.output)


if __name__ == "__main__":
    main()
