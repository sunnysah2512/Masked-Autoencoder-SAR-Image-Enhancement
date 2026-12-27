import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvMAE(nn.Module):
    """
    Convolutional Masked Autoencoder for single-channel SAR images.
    Images are split into non-overlapping patches. A random subset is masked,
    visible patches are encoded, and a decoder reconstructs every patch.
    """
    def __init__(self, image_size=256, patch_size=16, in_channels=1,
                 embed_dim=256, depth=4, num_heads=8, decoder_dim=128,
                 decoder_depth=2, mask_ratio=0.8):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.mask_ratio = mask_ratio
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_dim = patch_size * patch_size * in_channels

        # CNN patch embedding
        self.patch_embed = nn.Conv2d(in_channels, embed_dim,
                                     kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4,
            batch_first=True, norm_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        self.decoder_embed = nn.Linear(embed_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.decoder_pos = nn.Parameter(torch.zeros(1, self.num_patches, decoder_dim))
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=decoder_dim, nhead=max(1, num_heads // 2),
            dim_feedforward=decoder_dim * 4, batch_first=True,
            norm_first=True, activation="gelu"
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=decoder_depth)
        self.decoder_norm = nn.LayerNorm(decoder_dim)
        self.predict = nn.Linear(decoder_dim, self.patch_dim)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def patchify(self, images):
        p = self.patch_size
        b, c, h, w = images.shape
        x = images.reshape(b, c, h // p, p, w // p, p)
        x = x.permute(0, 2, 4, 3, 5, 1)
        return x.reshape(b, (h // p) * (w // p), p * p * c)

    def unpatchify(self, patches):
        p = self.patch_size
        b, n, _ = patches.shape
        side = int(n ** 0.5)
        x = patches.reshape(b, side, side, p, p, self.in_channels)
        x = x.permute(0, 5, 1, 3, 2, 4)
        return x.reshape(b, self.in_channels, side * p, side * p)

    def forward(self, images, mask_ratio=None):
        b = images.shape[0]
        ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        x = self.patch_embed(images).flatten(2).transpose(1, 2)
        x = x + self.pos_embed

        # Per-image random masking; keep at least one visible patch.
        keep = max(1, int(self.num_patches * (1.0 - ratio)))
        noise = torch.rand(b, self.num_patches, device=images.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :keep]
        visible = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, x.shape[-1]))

        encoded = self.encoder(visible)
        decoded_visible = self.decoder_embed(encoded)

        mask_tokens = self.mask_token.expand(b, self.num_patches - keep, -1)
        shuffled = torch.cat([decoded_visible, mask_tokens], dim=1)
        full = torch.gather(
            shuffled, 1,
            ids_restore.unsqueeze(-1).expand(-1, -1, shuffled.shape[-1])
        )
        full = full + self.decoder_pos
        pred = self.predict(self.decoder(self.decoder_norm(full)))
        mask = torch.ones(b, self.num_patches, device=images.device)
        mask[:, :keep] = 0
        mask = torch.gather(mask, 1, ids_restore)
        return pred, mask

    def loss(self, images, pred, mask):
        target = self.patchify(images)
        per_patch = (pred - target).pow(2).mean(dim=-1)
        # MAE objective is computed on masked patches only.
        return (per_patch * mask).sum() / mask.sum().clamp_min(1.0)

    @torch.no_grad()
    def reconstruct(self, images):
        pred, _ = self(images, mask_ratio=0.0)
        return self.unpatchify(pred)
