# Masked Autoencoder for SAR Image Enhancement

A runnable PyTorch baseline for learning to reconstruct SAR image patches using a convolutional patch embedding and a Transformer masked-autoencoder objective.

## 1. Project structure

```text
sar_masked_autoencoder/
├── data/
│   └── train/                 # Put .npy, .png, .jpg, .tif images here
├── checkpoints/
├── model.py
├── dataset.py
├── metrics.py
├── train.py
├── inference.py
└── requirements.txt
```

## 2. Setup (Windows / VS Code)

Open this folder in VS Code, then in the terminal:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PyTorch installation fails or you have an NVIDIA GPU, install the suitable PyTorch build from https://pytorch.org/get-started/locally/.

## 3. Add data

Put your SAR images under `data/train/`. Supported formats:
- `.npy` (2-D arrays)
- `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`

The loader recursively scans subfolders. Images are converted to grayscale, robustly normalized to [0, 1], and resized to 256x256. For `.npy`, use a 2-D numeric array per file.

## 4. Train

```bash
python train.py --data data/train --epochs 50 --batch-size 4 --image-size 256 --patch-size 16 --mask-ratio 0.8
```

A CPU can be slow. Start with `--epochs 2 --batch-size 1` to test the pipeline. Checkpoints are saved in `checkpoints/`.

## 5. Run inference

```bash
python inference.py --input data/train/example.npy --checkpoint checkpoints/best_model.pth --output outputs/enhanced.png
```

Replace `example.npy` with an actual filename.

## 6. Important scientific note

This is a self-supervised reconstruction baseline: it learns to reconstruct masked patches from the SAR images supplied to it. It is not automatically a validated despeckling model. If you have paired noisy/clean SAR images, a supervised denoising loss and paired evaluation are needed. PSNR and SSIM require a clean reference; ENL should be computed over a homogeneous area and higher ENL alone can also mean loss of detail.

The implementation does not claim CNN+RNN: it uses CNN patch embedding plus Transformer encoder/decoder. Do not describe an RNN in a report or resume unless you add and train an actual recurrent module.
