import os
import math
import glob
import random
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import matplotlib.pyplot as plt


# ============================================================
# 1. REPRODUCIBILITY & DEVICE SETUP
# ============================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. SAR-SPECIFIC NOISE-AWARE AUGMENTATION & MASKING
# ============================================================
def add_sar_speckle_noise(img: torch.Tensor, looks: float = 4.0) -> torch.Tensor:
    """
    Applies multiplicative Gamma speckle noise typical of SAR imagery.
    img: tensor in [0, 1], shape (1, H, W)
    looks: Equivalent Number of Looks (lower = stronger speckle)
    """
    gamma_dist = torch.distributions.Gamma(
        concentration=torch.tensor(looks, device=img.device),
        rate=torch.tensor(looks, device=img.device),
    )
    speckle = gamma_dist.sample(img.shape)
    noisy = img * speckle
    return torch.clamp(noisy, 0.0, 1.0)


def apply_patch_mask(
    imgs: torch.Tensor, patch_size: int = 16, mask_ratio: float = 0.75
):
    """
    Randomly masks image patches for self-supervised MAE pre-training.
    Returns:
        masked_imgs: images with masked patches set to 0
        mask: binary mask (1 = masked, 0 = visible), shape (B, 1, H, W)
    """
    B, C, H, W = imgs.shape
    assert H % patch_size == 0 and W % patch_size == 0, "Image size must be divisible by patch_size"

    grid_h, grid_w = H // patch_size, W // patch_size
    num_patches = grid_h * grid_w
    num_masked = int(num_patches * mask_ratio)

    mask_patches = torch.zeros((B, num_patches), device=imgs.device)
    for i in range(B):
        idx = torch.randperm(num_patches, device=imgs.device)[:num_masked]
        mask_patches[i, idx] = 1.0

    # Expand patch mask to full image resolution (B, 1, H, W)
    mask = mask_patches.view(B, 1, grid_h, grid_w)
    mask = mask.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)
    masked_imgs = imgs * (1.0 - mask)
    return masked_imgs, mask


# ============================================================
# 3. DATASET (SUPPORTS REAL SAR IMAGES OR SYNTHETIC FALLBACK)
# ============================================================
class SARDataset(Dataset):
    """
    Loads grayscale SAR images from `root_dir` if provided and non-empty.
    Otherwise generates synthetic SAR-like images with land cover textures
    and speckle noise so the pipeline can be tested immediately.
    """
    def __init__(self, root_dir: str = None, img_size: int = 128, num_synthetic: int = 200,
                 apply_speckle: bool = True, labeled: bool = False):
        self.img_size = img_size
        self.apply_speckle = apply_speckle
        self.labeled = labeled
        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ToTensor(),
        ])

        self.paths = []
        if root_dir and os.path.isdir(root_dir):
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"):
                self.paths.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))

        self.use_synthetic = len(self.paths) == 0
        if self.use_synthetic:
            self.data, self.labels = self._generate_synthetic_sar(num_synthetic, img_size)

    def _generate_synthetic_sar(self, n: int, size: int):
        images, labels = [], []
        yy, xx = np.mgrid[0:size, 0:size]
        for i in range(n):
            cls = i % 3  # 0: water, 1: urban, 2: vegetation
            if cls == 0:
                base = np.full((size, size), 0.15, dtype=np.float32)
                base += 0.05 * np.sin(xx / 10.0)
            elif cls == 1:
                base = np.full((size, size), 0.35, dtype=np.float32)
                for _ in range(12):
                    rx, ry = np.random.randint(0, size - 16, size=2)
                    base[rx:rx + 12, ry:ry + 12] = np.random.uniform(0.7, 0.95)
            else:
                base = np.random.uniform(0.3, 0.65, size=(size, size)).astype(np.float32)
                base = np.clip(
                    0.5 * base + 0.5 * np.sin(xx / 6.0) * np.cos(yy / 6.0) * 0.2 + 0.3,
                    0.0, 1.0
                )
            images.append(torch.from_numpy(base).unsqueeze(0))
            labels.append(cls)
        return images, labels

    def __len__(self):
        return len(self.data) if self.use_synthetic else len(self.paths)

    def __getitem__(self, idx):
        if self.use_synthetic:
            clean = self.data[idx].clone()
            label = self.labels[idx]
        else:
            img = Image.open(self.paths[idx]).convert("L")
            clean = self.transform(img)
            label = 0  # Replace with folder-based label mapping for real labeled data

        noisy = add_sar_speckle_noise(clean, looks=np.random.uniform(2.0, 8.0)) if self.apply_speckle else clean
        if self.labeled:
            return noisy, clean, label
        return noisy, clean


# ============================================================
# 4. SAR MASKED AUTOENCODER (CNN ENCODER-DECODER)
# ============================================================
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class SARMaskedAutoencoder(nn.Module):
    def __init__(self, in_ch: int = 1, base_ch: int = 64):
        super().__init__()
        # Encoder
        self.enc1 = ConvBlock(in_ch, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.bottleneck = ConvBlock(base_ch * 4, base_ch * 8)
        self.pool = nn.MaxPool2d(2)

        # Decoder
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 4)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)

        self.out_conv = nn.Conv2d(base_ch, in_ch, kernel_size=1)

    def encode(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        return e1, e2, e3, b

    def forward(self, x):
        e1, e2, e3, b = self.encode(x)
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        recon = torch.sigmoid(self.out_conv(d1))
        return recon


# Downstream Classifier Head using the pre-trained MAE Encoder
class SARDownstreamClassifier(nn.Module):
    def __init__(self, mae_model: SARMaskedAutoencoder, num_classes: int = 3, freeze_encoder: bool = True):
        super().__init__()
        self.encoder = mae_model
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        _, _, _, features = self.encoder.encode(x)
        return self.head(features)


# ============================================================
# 5. EVALUATION METRICS: PSNR, SSIM, ENL
# ============================================================
def calculate_psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    mse = F.mse_loss(pred, target).item()
    if mse == 0:
        return 100.0
    return 20.0 * math.log10(max_val / math.sqrt(mse))


def calculate_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> float:
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu1 = F.avg_pool2d(pred, window_size, stride=1, padding=window_size // 2)
    mu2 = F.avg_pool2d(target, window_size, stride=1, padding=window_size // 2)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2

    sigma1_sq = F.avg_pool2d(pred * pred, window_size, stride=1, padding=window_size // 2) - mu1_sq
    sigma2_sq = F.avg_pool2d(target * target, window_size, stride=1, padding=window_size // 2) - mu2_sq
    sigma12 = F.avg_pool2d(pred * target, window_size, stride=1, padding=window_size // 2) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()


def calculate_enl(img: torch.Tensor) -> float:
    """Equivalent Number of Looks (ENL) = (mean^2) / variance (higher = smoother speckle)."""
    mean = img.mean().item()
    var = img.var().item() + 1e-8
    return (mean ** 2) / var


# ============================================================
# 6. LOSS FUNCTION (MASKED RECONSTRUCTION + DENOISING)
# ============================================================
def sar_mae_loss(recon, target, mask, masked_weight=0.75):
    # Focus heavily on reconstructing masked regions while denoising visible ones
    loss_masked = F.mse_loss(recon * mask, target * mask) + 0.5 * F.l1_loss(recon * mask, target * mask)
    loss_full = F.mse_loss(recon, target)
    return masked_weight * loss_masked + (1.0 - masked_weight) * loss_full


# ============================================================
# 7. VISUALIZATION HELPER
# ============================================================
def save_visual_comparison(noisy, masked, recon, clean, save_path="sar_mae_results.png"):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    titles = ["Noisy SAR Input", "Masked Input (75%)", "MAE Reconstructed", "Clean Reference"]
    imgs = [noisy[0, 0], masked[0, 0], recon[0, 0], clean[0, 0]]
    for ax, im, title in zip(axes, imgs, titles):
        ax.imshow(im.detach().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Saved visualization to {save_path}]")


# ============================================================
# 8. MAIN TRAINING & EVALUATION PIPELINE
# ============================================================
def main():
    set_seed(42)

    # Configuration
    DATA_DIR = None        # Set to your SAR dataset folder path (e.g., "./data/sar_images")
    IMG_SIZE = 128
    PATCH_SIZE = 16
    MASK_RATIO = 0.75
    BATCH_SIZE = 16
    PRETRAIN_EPOCHS = 10
    FINETUNE_EPOCHS = 5
    LR = 1e-3

    # 1. Data Loaders
    dataset = SARDataset(root_dir=DATA_DIR, img_size=IMG_SIZE, num_synthetic=200, apply_speckle=True, labeled=True)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    source = f"real images from {DATA_DIR}" if not dataset.use_synthetic else "synthetic SAR images"
    print(f"Running on {DEVICE} | Using {len(dataset)} {source}")

    # 2. Pre-train SAR Masked Autoencoder
    mae = SARMaskedAutoencoder(in_ch=1, base_ch=64).to(DEVICE)
    optimizer = torch.optim.AdamW(mae.parameters(), lr=LR, weight_decay=1e-4)

    print("\n--- Stage 1: Self-Supervised SAR MAE Pre-Training ---")
    mae.train()
    for epoch in range(1, PRETRAIN_EPOCHS + 1):
        total_loss = 0.0
        for noisy, clean, _ in loader:
            noisy, clean = noisy.to(DEVICE), clean.to(DEVICE)
            masked, mask = apply_patch_mask(noisy, patch_size=PATCH_SIZE, mask_ratio=MASK_RATIO)

            recon = mae(masked)
            loss = sar_mae_loss(recon, clean, mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch:02d}/{PRETRAIN_EPOCHS}] | Reconstruction Loss: {avg_loss:.4f}")

    # 3. Evaluate PSNR, SSIM, ENL
    mae.eval()
    with torch.no_grad():
        noisy, clean, _ = next(iter(loader))
        noisy, clean = noisy.to(DEVICE), clean.to(DEVICE)
        masked, _ = apply_patch_mask(noisy, patch_size=PATCH_SIZE, mask_ratio=MASK_RATIO)
        recon = mae(masked)

        psnr = calculate_psnr(recon, clean)
        ssim = calculate_ssim(recon, clean)
        enl_noisy = calculate_enl(noisy)
        enl_recon = calculate_enl(recon)

        print("\n--- Evaluation Metrics ---")
        print(f"PSNR : {psnr:.2f} dB")
        print(f"SSIM : {ssim:.4f}")
        print(f"ENL  : {enl_noisy:.2f} (Noisy Input) -> {enl_recon:.2f} (Reconstructed)")

        save_visual_comparison(noisy, masked, recon, clean)

    # Save pre-trained MAE weights
    torch.save(mae.state_dict(), "sar_mae_pretrained.pth")
    print("[Saved pre-trained weights to sar_mae_pretrained.pth]")

    # 4. Downstream Task: Land Cover Classification (Few-Label Fine-Tuning)
    print("\n--- Stage 2: Downstream Land Cover Classification ---")
    classifier = SARDownstreamClassifier(mae, num_classes=3, freeze_encoder=True).to(DEVICE)
    clf_opt = torch.optim.Adam(classifier.head.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    classifier.train()
    for epoch in range(1, FINETUNE_EPOCHS + 1):
        correct, total, clf_loss = 0, 0, 0.0
        for noisy, _, labels in loader:
            noisy, labels = noisy.to(DEVICE), labels.to(DEVICE)
            logits = classifier(noisy)
            loss = criterion(logits, labels)

            clf_opt.zero_grad()
            loss.backward()
            clf_opt.step()

            clf_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        acc = 100.0 * correct / total
        print(f"Epoch [{epoch:02d}/{FINETUNE_EPOCHS}] | Loss: {clf_loss/len(loader):.4f} | Accuracy: {acc:.2f}%")


if __name__ == "__main__":
    main()
