"""
cascade_unet.py — Coarse-prediction U-Net for cross-modal translation.
=======================================================================
Direction (post-Yon-A): hybrid cascade.
  U-Net produces the deterministic, low-frequency 'coarse' target.
  SD3.5 LoRA optionally produces a fine residual in RGB latent space.
  final = coarse + alpha * residual_projected_to_target_modality.

This file implements the U-Net only. The SD3.5 refinement path stays in
hybrid_translation.py.

Architecture:
  * Per-modality Encoder[mod]:
      input:   (B, C_mod, 128, 128)
      output:  features at 64x64, 32x32, 16x16 (skip connections + bottleneck)
      Channel widths:  64 -> 128 -> 256 -> 512   (4 levels)

  * Bottleneck fusion:
      bottleneck (B, 512, 16, 16) + IJEPA pred_emb (B, 64, 16, 16) -> concat
      -> 1x1 conv -> 512 channels (fused)
      then 2x ResBlocks with FiLM modulation from tgt_mod_embedding.

  * Shared Decoder:
      Three upsampling stages (16->32->64->128).
      Each stage:  upsample -> concat skip -> ResBlock(s) with FiLM(tgt_mod).
      Channel flow:  512 -> 256 -> 128 -> 64.

  * Per-modality output head:
      input: (B, 64, 128, 128)
      output: (B, C_tgt_mod, 128, 128)  — final 3x3 conv per modality.

Channel counts:
  optical:  3   (RGB)
  s2:       12  (multispectral)
  s1:       2   (SAR VV+VH)

FiLM (Feature-wise Linear Modulation):
  Per (target modality, ResBlock) we predict (scale, shift) vectors that
  modulate the block's activations:  h = (1 + scale) * h + shift.
  This is the standard way to inject categorical conditioning into a
  conv backbone (perez et al. 2017, used in BigGAN, etc.).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Building blocks
# =============================================================================

class FiLMResBlock(nn.Module):
    """
    Residual block with FiLM modulation from a conditioning vector.
        h = conv1(silu(norm(x)))
        h = (1 + scale) * h + shift                # FiLM
        h = conv2(silu(norm(h)))
        return h + skip(x)
    """
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.film  = nn.Linear(cond_dim, 2 * out_ch)
        # Zero-init FiLM so initial scale=0, shift=0 -> block starts as identity.
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        # Zero-init the second conv so residual block starts as identity too.
        nn.init.zeros_(self.conv2.weight)
        if self.conv2.bias is not None:
            nn.init.zeros_(self.conv2.bias)
        # Channel-change skip if needed.
        if in_ch != out_ch:
            self.skip = nn.Conv2d(in_ch, out_ch, 1)
        else:
            self.skip = nn.Identity()

    def forward(self, x, cond):
        """
        x:    (B, in_ch, H, W)
        cond: (B, cond_dim) modality embedding
        """
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1).unsqueeze(-1)) \
              + shift.unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Down(nn.Module):
    """Strided 3x3 conv for 2x downsampling."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1)
    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    """Bilinear 2x upsample + 3x3 conv (no checkerboard)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="bilinear",
                           align_corners=False)
        return self.conv(x)


# =============================================================================
# Modality-specific Encoder
# =============================================================================

class ModalityEncoder(nn.Module):
    """
    Encoder for a single modality. Returns (feat_64, feat_32, feat_16),
    where feat_64 is the highest-resolution skip and feat_16 is the bottleneck.

    Channel widths: 64 -> 128 -> 256 -> 512
    Resolutions:    128 -> 64 -> 32 -> 16   (for 128x128 input)
    """
    def __init__(self, in_channels: int, cond_dim: int):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, 64, 3, padding=1)
        # Stage 1: 128x128 @ 64ch
        self.s1 = FiLMResBlock(64, 64, cond_dim)
        # Stage 2: 64x64 @ 128ch
        self.down1 = Down(64, 128)
        self.s2 = FiLMResBlock(128, 128, cond_dim)
        # Stage 3: 32x32 @ 256ch
        self.down2 = Down(128, 256)
        self.s3 = FiLMResBlock(256, 256, cond_dim)
        # Stage 4: 16x16 @ 512ch (bottleneck)
        self.down3 = Down(256, 512)
        self.s4 = FiLMResBlock(512, 512, cond_dim)

        # I/O conv: small init so the encoder doesn't start with huge activations.
        nn.init.trunc_normal_(self.conv_in.weight, std=0.02)
        nn.init.zeros_(self.conv_in.bias)

    def forward(self, x, cond):
        """
        x:    (B, C_mod, 128, 128)
        cond: (B, cond_dim) — target modality embedding
        Returns:
          feat_64:  (B, 64,  128, 128)  — skip for output head
          feat_32:  (B, 128, 64,  64)   — skip for decoder stage 1
          feat_16:  (B, 256, 32,  32)   — skip for decoder stage 2
          bot:      (B, 512, 16,  16)   — bottleneck
        """
        f128 = self.conv_in(x)
        f128 = self.s1(f128, cond)               # (B, 64, 128, 128)
        f64  = self.s2(self.down1(f128), cond)   # (B, 128, 64, 64)
        f32  = self.s3(self.down2(f64),  cond)   # (B, 256, 32, 32)
        bot  = self.s4(self.down3(f32),  cond)   # (B, 512, 16, 16)
        return f128, f64, f32, bot


# =============================================================================
# Shared Decoder
# =============================================================================

class SharedDecoder(nn.Module):
    """
    Shared upsampling decoder. Takes the fused bottleneck plus three skips
    and reconstructs a 128x128 64-channel feature map. The modality-specific
    output head turns that into native channels.

    Channel flow with skip concatenation:
      bottleneck (B, 512, 16, 16)   -> upsample to 32x32 (B, 256)
        concat with skip f32 (B, 256)   -> (B, 512)
        ResBlock -> (B, 256, 32, 32)
      upsample to 64x64 (B, 128)
        concat with skip f64 (B, 128)   -> (B, 256)
        ResBlock -> (B, 128, 64, 64)
      upsample to 128x128 (B, 64)
        concat with skip f128 (B, 64)   -> (B, 128)
        ResBlock -> (B, 64, 128, 128)
    """
    def __init__(self, cond_dim: int):
        super().__init__()
        self.up1 = Up(512, 256)
        self.r1  = FiLMResBlock(256 + 256, 256, cond_dim)
        self.up2 = Up(256, 128)
        self.r2  = FiLMResBlock(128 + 128, 128, cond_dim)
        self.up3 = Up(128, 64)
        self.r3  = FiLMResBlock(64 + 64,   64,  cond_dim)

    def forward(self, bot, f32, f64, f128, cond):
        h = self.up1(bot)                         # (B, 256, 32, 32)
        h = self.r1(torch.cat([h, f32], dim=1), cond)
        h = self.up2(h)                            # (B, 128, 64, 64)
        h = self.r2(torch.cat([h, f64], dim=1), cond)
        h = self.up3(h)                            # (B, 64, 128, 128)
        h = self.r3(torch.cat([h, f128], dim=1), cond)
        return h


# =============================================================================
# Output head per modality
# =============================================================================

class OutputHead(nn.Module):
    """
    Maps the shared 64-channel feature map to native modality channels.
    Final 3x3 conv with small init -> output starts near zero, training
    learns to grow it (avoids early loss explosion).
    """
    def __init__(self, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(64, out_channels, 3, padding=1)
        nn.init.trunc_normal_(self.conv.weight, std=0.02)
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)

    def forward(self, h):
        return self.conv(h)


# =============================================================================
# Embedding-only Generator (ablation #3: no source image)
# =============================================================================

class EmbeddingGenerator(nn.Module):
    """
    Generates a 128x128 native-modality image directly from the IJEPA
    embedding (B, 64, 16, 16) — WITHOUT ever seeing the source image.

    This is the "embedding -> image" ablation: the only information the
    generator receives about the scene is the IJEPA embedding, so its output
    quality is a direct measure of how much translatable content the learned
    embeddings carry. Conditioned on the target modality via FiLM.

    Flow (no skip connections):
        emb (B, 64, 16, 16) -> in_proj -> (B, 512, 16, 16)
        2x FiLM ResBlocks at 16x16
        Up 16->32,  FiLM ResBlock
        Up 32->64,  FiLM ResBlock
        Up 64->128, FiLM ResBlock
        -> (B, 64, 128, 128) -> per-modality OutputHead
    """
    def __init__(self, emb_channels: int = 64, cond_dim: int = 256):
        super().__init__()
        self.in_proj = nn.Conv2d(emb_channels, 512, 1)
        nn.init.trunc_normal_(self.in_proj.weight, std=0.02)
        nn.init.zeros_(self.in_proj.bias)

        self.b1 = FiLMResBlock(512, 512, cond_dim)
        self.b2 = FiLMResBlock(512, 512, cond_dim)

        self.up1 = Up(512, 256)          # 16 -> 32
        self.r1  = FiLMResBlock(256, 256, cond_dim)
        self.up2 = Up(256, 128)          # 32 -> 64
        self.r2  = FiLMResBlock(128, 128, cond_dim)
        self.up3 = Up(128, 64)           # 64 -> 128
        self.r3  = FiLMResBlock(64, 64, cond_dim)

        # Target modality FiLM cond.
        self.tgt_mod_emb = nn.Embedding(NUM_MODALITIES, cond_dim)
        nn.init.trunc_normal_(self.tgt_mod_emb.weight, std=0.02)

        # Per-modality output heads (64 -> native channels).
        self.output_heads = nn.ModuleDict({
            "optical": OutputHead(MOD_CHANNELS["optical"]),
            "s2":      OutputHead(MOD_CHANNELS["s2"]),
            "s1":      OutputHead(MOD_CHANNELS["s1"]),
        })

    def get_cond(self, tgt_mod: str, B: int, device):
        idx = torch.full((B,), MOD_INDEX[tgt_mod], device=device, dtype=torch.long)
        return self.tgt_mod_emb(idx)

    def forward(self, src_image, src_mod: str, tgt_mod: str, ijepa_pred_emb,
                google_emb=None):
        """
        Signature matches CascadeUNet for drop-in compatibility, but
        src_image and src_mod are IGNORED — generation is embedding-only.
        ijepa_pred_emb: (B, 64, 16, 16)
        """
        B = ijepa_pred_emb.shape[0]
        device = ijepa_pred_emb.device
        cond = self.get_cond(tgt_mod, B, device)

        h = self.in_proj(ijepa_pred_emb.float())   # (B, 512, 16, 16)
        h = self.b1(h, cond)
        h = self.b2(h, cond)
        h = self.r1(self.up1(h), cond)             # (B, 256, 32, 32)
        h = self.r2(self.up2(h), cond)             # (B, 128, 64, 64)
        h = self.r3(self.up3(h), cond)             # (B, 64, 128, 128)
        return self.output_heads[tgt_mod](h)


# =============================================================================
# Top-level CascadeUNet
# =============================================================================

MOD_INDEX = {"optical": 0, "s2": 1, "s1": 2}
NUM_MODALITIES = 3
MOD_CHANNELS = {"optical": 3, "s2": 12, "s1": 2}


class CascadeUNet(nn.Module):
    """
    Cross-modal coarse prediction network.

    Forward:
        src_image:      (B, C_src, 128, 128)
        src_mod:        string  (selects encoder)
        tgt_mod:        string  (selects FiLM cond + output head)
        ijepa_pred_emb: (B, 64, 16, 16)
    Returns:
        coarse_pred:    (B, C_tgt, 128, 128)
    """
    def __init__(self, s2_channels: int = 12, cond_dim: int = 256,
                 use_ijepa: bool = True):
        super().__init__()
        self.cond_dim = cond_dim
        self.s2_channels = s2_channels
        self.use_ijepa = use_ijepa

        # Target modality embedding (categorical -> FiLM cond vector).
        # We index into this by tgt_mod_idx and broadcast across spatial dims.
        self.tgt_mod_emb = nn.Embedding(NUM_MODALITIES, cond_dim)
        nn.init.trunc_normal_(self.tgt_mod_emb.weight, std=0.02)

        # Per-modality encoders.
        self.encoders = nn.ModuleDict({
            "optical": ModalityEncoder(in_channels=MOD_CHANNELS["optical"], cond_dim=cond_dim),
            "s2":      ModalityEncoder(in_channels=s2_channels,             cond_dim=cond_dim),
            "s1":      ModalityEncoder(in_channels=MOD_CHANNELS["s1"],      cond_dim=cond_dim),
        })

        # IJEPA fusion: combine bottleneck (512ch) with IJEPA pred_emb (64ch).
        # ABLATION: when use_ijepa=False, this path is removed entirely — the
        # bottleneck goes straight to the FiLM blocks with no IJEPA input.
        # This is the "U-Net only, no IJEPA" model. It is genuinely smaller
        # (no fuse conv, no IJEPA encoder called), which is the intended
        # comparison: does adding the IJEPA module help?
        if self.use_ijepa:
            self.ijepa_fuse = nn.Conv2d(512 + 64, 512, 1)
            nn.init.trunc_normal_(self.ijepa_fuse.weight, std=0.02)
            nn.init.zeros_(self.ijepa_fuse.bias)
        else:
            self.ijepa_fuse = None
        # Two FiLM ResBlocks on the fused bottleneck before decoding.
        self.bot_r1 = FiLMResBlock(512, 512, cond_dim)
        self.bot_r2 = FiLMResBlock(512, 512, cond_dim)

        # Shared decoder.
        self.decoder = SharedDecoder(cond_dim=cond_dim)

        # Per-modality output heads.
        self.output_heads = nn.ModuleDict({
            "optical": OutputHead(out_channels=MOD_CHANNELS["optical"]),
            "s2":      OutputHead(out_channels=s2_channels),
            "s1":      OutputHead(out_channels=MOD_CHANNELS["s1"]),
        })

    def get_cond(self, tgt_mod: str, batch_size: int, device):
        """Look up the target-modality FiLM conditioning vector."""
        idx = torch.tensor([MOD_INDEX[tgt_mod]] * batch_size,
                            device=device, dtype=torch.long)
        return self.tgt_mod_emb(idx)             # (B, cond_dim)

    def forward(self, src_image, src_mod: str, tgt_mod: str, ijepa_pred_emb):
        """
        src_image:       (B, C_src, 128, 128)
        src_mod:         'optical' | 's2' | 's1'
        tgt_mod:         'optical' | 's2' | 's1'
        ijepa_pred_emb:  (B, 64, 16, 16)  (already at bottleneck resolution)
        Returns:
            coarse_pred: (B, C_tgt, 128, 128)
        """
        B = src_image.shape[0]
        device = src_image.device
        cond = self.get_cond(tgt_mod, B, device)  # (B, cond_dim)

        # Encode source.
        f128, f64, f32, bot = self.encoders[src_mod](src_image, cond)

        if self.use_ijepa:
            # Resize IJEPA emb to bottleneck spatial size if needed.
            # In the standard config it is already 16x16.
            if ijepa_pred_emb.shape[-1] != bot.shape[-1]:
                ijepa_pred_emb = F.interpolate(
                    ijepa_pred_emb, size=bot.shape[-2:], mode="bilinear",
                    align_corners=False)
            # Fuse bottleneck with IJEPA semantic features.
            fused = self.ijepa_fuse(
                torch.cat([bot, ijepa_pred_emb.to(bot.dtype)], dim=1))
        else:
            # ABLATION: no IJEPA — bottleneck used directly.
            fused = bot
        fused = self.bot_r1(fused, cond)
        fused = self.bot_r2(fused, cond)

        # Decode with skip connections.
        h = self.decoder(fused, f32, f64, f128, cond)

        # Project to target modality channels.
        return self.output_heads[tgt_mod](h)

    def num_trainable_params(self):
        out = {}
        for k, mod in self.encoders.items():
            out[f"enc_{k}"] = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        out["ijepa_fuse"] = (
            sum(p.numel() for p in self.ijepa_fuse.parameters() if p.requires_grad)
            if self.ijepa_fuse is not None else 0)
        out["bot_blocks"] = sum(p.numel() for p in (
            list(self.bot_r1.parameters()) + list(self.bot_r2.parameters())
        ) if p.requires_grad)
        out["decoder"]   = sum(p.numel() for p in self.decoder.parameters() if p.requires_grad)
        for k, mod in self.output_heads.items():
            out[f"head_{k}"] = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        out["tgt_mod_emb"] = sum(p.numel() for p in self.tgt_mod_emb.parameters() if p.requires_grad)
        out["TOTAL"] = sum(out.values())
        return out


__all__ = ["CascadeUNet", "MOD_INDEX", "MOD_CHANNELS", "NUM_MODALITIES"]