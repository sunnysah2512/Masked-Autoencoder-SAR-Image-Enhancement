import torch


@torch.no_grad()
def psnr(pred, target, max_value=1.0):
    mse = torch.mean((pred - target) ** 2).clamp_min(1e-12)
    return float(10.0 * torch.log10((max_value ** 2) / mse))


@torch.no_grad()
def global_ssim(x, y, max_value=1.0):
    # Global SSIM approximation, suitable for quick validation.
    c1 = (0.01 * max_value) ** 2
    c2 = (0.03 * max_value) ** 2
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(unbiased=False), y.var(unbiased=False)
    cov = ((x - mx) * (y - my)).mean()
    score = ((2 * mx * my + c1) * (2 * cov + c2)) / (
        (mx * mx + my * my + c1) * (vx + vy + c2)
    )
    return float(score)


@torch.no_grad()
def enl(image, eps=1e-8):
    # Equivalent Number of Looks estimate over the supplied image/region.
    mean = image.mean()
    variance = image.var(unbiased=False)
    return float((mean * mean) / (variance + eps))
