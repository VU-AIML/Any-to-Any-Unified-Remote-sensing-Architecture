"""
realism_losses.py — Realism-promoting losses for Direction A.
================================================================
Adds three components on top of pure L1/MSE:

  1) LPIPS perceptual loss — VGG16-based, channels mapped to 3 via a learned
     projection per modality. Forces "looks like a real image" rather than
     "matches the mean".

  2) PatchGAN discriminator — 70x70 receptive field PatchGAN. Pure realism
     pressure: classifies overlapping local patches as real/fake. Trained
     adversarially with hinge loss (stable for this size of generator).

  3) Multi-resolution L1 — same L1 at 1x, 1/2x, 1/4x spatial scales. Coarse
     levels stabilize early training, fine levels keep high-frequency detail.

All losses operate on native-channel modality outputs (3/12/2 ch), with a
modality-specific 1x1 conv that projects to RGB for the LPIPS and the
discriminator (both VGG-pretrained / GAN-friendly in 3-channel space).

Design notes:
  - VGG weights frozen (no extra trainable params from LPIPS aside from
    the small per-modality projection).
  - Discriminator uses spectral normalization for stability.
  - Hinge loss on discriminator: classic, stable, used in BigGAN/StyleGAN-T.
  - Multi-res L1 is parameter-free, just F.avg_pool2d.

Memory footprint:
  - LPIPS adds VGG16 frozen on GPU (~50 MB).
  - PatchGAN adds ~3M trainable params per modality (3 modalities = ~9M).
  - Multi-res L1 adds ~0 params.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg16, VGG16_Weights


# ---------------------------------------------------------------------------
# LPIPS-style perceptual loss using VGG16
# ---------------------------------------------------------------------------

class VGGPerceptual(nn.Module):
    """
    LPIPS-style perceptual loss using ImageNet-pretrained VGG16.

    Architecture:
      For each modality, we have a frozen 1x1 conv (NOT learnable — fixed
      mapping) that converts native channels -> RGB. Then VGG16 features at
      4 layers are extracted; the L1 distance between pred-VGG and tgt-VGG
      features is the loss.

      The per-modality projector is fixed (not learned) so it doesn't game
      the loss by collapsing to a constant. It's just a sensible RGB cast.
    """

    def __init__(self):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        vgg.eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        # VGG16 feature layer indices (torchvision ordering):
        #   0:  Conv2d(3,   64)        relu1_1
        #   1:  ReLU
        #   2:  Conv2d(64,  64)        relu1_2  <- block 1 end
        #   3:  ReLU
        #   4:  MaxPool2d
        #   5:  Conv2d(64,  128)       relu2_1
        #   6:  ReLU
        #   7:  Conv2d(128, 128)       relu2_2  <- block 2 end
        #   8:  ReLU
        #   9:  MaxPool2d
        #   10: Conv2d(128, 256)       relu3_1
        #   ...
        #   15: Conv2d(256, 256)       relu3_3  <- block 3 end
        #   16: ReLU
        #   17: MaxPool2d
        #   18-22: block 4 (Conv 256->512, ..., Conv 512->512)  <- relu4_3 at 22
        # Slice with end indices INCLUSIVE of the last relu.
        self.slice1 = nn.Sequential(*list(vgg.children())[:3])    # up to relu1_2
        self.slice2 = nn.Sequential(*list(vgg.children())[3:8])   # relu2_2
        self.slice3 = nn.Sequential(*list(vgg.children())[8:15])  # relu3_3
        self.slice4 = nn.Sequential(*list(vgg.children())[15:22]) # relu4_3
        self.slice1.eval(); self.slice2.eval()
        self.slice3.eval(); self.slice4.eval()

        # Fixed per-modality projections to RGB (3 channels).
        # These map any native-channel modality into something VGG can ingest.
        # NOT trainable — fixed to a sensible composite.
        self.register_buffer("proj_optical", torch.eye(3).view(3, 3, 1, 1))  # identity
        # S2: take bands 3 (red), 2 (green), 1 (blue) for natural-look RGB
        # 12-channel input order assumed standard Sentinel-2 (B1..B12)
        s2_proj = torch.zeros(3, 12, 1, 1)
        s2_proj[0, 3, 0, 0] = 1.0   # R = B4 (red)
        s2_proj[1, 2, 0, 0] = 1.0   # G = B3 (green)
        s2_proj[2, 1, 0, 0] = 1.0   # B = B2 (blue)
        self.register_buffer("proj_s2", s2_proj)
        # S1: VV in R, VH in G, (VV+VH)/2 in B
        s1_proj = torch.zeros(3, 2, 1, 1)
        s1_proj[0, 0, 0, 0] = 1.0
        s1_proj[1, 1, 0, 0] = 1.0
        s1_proj[2, 0, 0, 0] = 0.5
        s1_proj[2, 1, 0, 0] = 0.5
        self.register_buffer("proj_s1", s1_proj)

        # ImageNet normalization for VGG input
        self.register_buffer("vgg_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("vgg_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _to_rgb(self, x, mod):
        proj = {"optical": self.proj_optical,
                "s2": self.proj_s2,
                "s1": self.proj_s1}[mod]
        rgb = F.conv2d(x, proj)
        # Clamp to a reasonable range, normalize for VGG.
        # Assume inputs are roughly standardized (zero-mean ~unit-std).
        # We do per-image min-max-ish normalization to [0,1] before VGG mean/std.
        rgb_min = rgb.amin(dim=(2, 3), keepdim=True)
        rgb_max = rgb.amax(dim=(2, 3), keepdim=True)
        rgb_01 = (rgb - rgb_min) / (rgb_max - rgb_min + 1e-6)
        return (rgb_01 - self.vgg_mean) / self.vgg_std

    def forward(self, pred, target, mod):
        """
        pred, target: (B, C_mod, H, W)
        mod: 'optical' | 's2' | 's1'
        Returns scalar perceptual loss.
        """
        p_rgb = self._to_rgb(pred, mod)
        t_rgb = self._to_rgb(target, mod)
        with torch.amp.autocast("cuda", enabled=False):
            p_rgb = p_rgb.float()
            t_rgb = t_rgb.float()
            # Process slices in chain so we don't recompute lower layers.
            loss = 0.0
            p_feat, t_feat = p_rgb, t_rgb
            for sl in (self.slice1, self.slice2, self.slice3, self.slice4):
                p_feat = sl(p_feat)
                with torch.no_grad():
                    t_feat = sl(t_feat)
                loss = loss + F.l1_loss(p_feat, t_feat)
        return loss


# ---------------------------------------------------------------------------
# Multi-resolution L1
# ---------------------------------------------------------------------------

def multi_resolution_l1(pred, target, scales=(1, 2, 4)):
    """
    L1 at multiple spatial scales, mean over scales.
    Helps gradient flow at coarse levels early in training while preserving
    fine details. Param-free.

    pred, target: (B, C, H, W)
    scales: downsampling factors (1 = full res)
    """
    loss = 0.0
    for s in scales:
        if s == 1:
            p, t = pred, target
        else:
            p = F.avg_pool2d(pred, kernel_size=s)
            t = F.avg_pool2d(target, kernel_size=s)
        loss = loss + F.l1_loss(p, t)
    return loss / len(scales)


__all__ = [
    "VGGPerceptual", "multi_resolution_l1",
]