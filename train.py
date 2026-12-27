import argparse
import os
import torch
from torch.utils.data import DataLoader, random_split
from model import ConvMAE
from dataset import SARDataset
from metrics import psnr, global_ssim, enl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train", help="Folder containing SAR .npy/.png/.tif files")
    parser.add_argument("--out", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--mask-ratio", type=float, default=0.8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    dataset = SARDataset(args.data, image_size=args.image_size)
    if len(dataset) < 2:
        train_ds, val_ds = dataset, dataset
    else:
        val_len = max(1, int(0.1 * len(dataset)))
        train_len = len(dataset) - val_len
        train_ds, val_ds = random_split(dataset, [train_len, val_len])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = ConvMAE(image_size=args.image_size, patch_size=args.patch_size,
                    mask_ratio=args.mask_ratio).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_total = 0.0
        for images in train_loader:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                pred, mask = model(images)
                loss = model.loss(images, pred, mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_total += loss.item() * images.size(0)

        train_loss = train_total / max(1, len(train_ds))
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for images in val_loader:
                images = images.to(device)
                pred, mask = model(images)
                val_total += model.loss(images, pred, mask).item()
        val_loss = val_total / max(1, len(val_loader))
        print(f"Epoch {epoch:03d}/{args.epochs} | train={train_loss:.6f} | val={val_loss:.6f}")

        checkpoint = {
            "model": model.state_dict(),
            "image_size": args.image_size,
            "patch_size": args.patch_size,
            "mask_ratio": args.mask_ratio,
            "epoch": epoch,
            "val_loss": val_loss
        }
        torch.save(checkpoint, os.path.join(args.out, "last_model.pth"))
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(checkpoint, os.path.join(args.out, "best_model.pth"))

    print("Training complete. Best validation loss:", best_loss)
    print("Note: PSNR/SSIM need a clean reference image for meaningful denoising evaluation.")
    print("ENL should be measured on a homogeneous region; it is not a standalone quality score.")


if __name__ == "__main__":
    main()
