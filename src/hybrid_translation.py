"""
Stage 2 — Sat-JEPA-Diff Hybrid (paper-style + multi-modality)
==============================================================
Paper: ICLR 2026 ML4RS — Sat-JEPA-Diff
Adapted for any-to-any cross-modal translation:

  optical/s2/s1 → I-JEPA encoder → embedding head → pred_embedding (64,16,16)
                                                  ↓
                                             [CONDITIONING ADAPTER]
                                                  ↑
  src_image → avg_pool(4) → coarse (C_src, 32, 32) → modality-specific projection

  Adapter outputs: h (token-level cross-attn), p (pooled global)

  Decoder for ALL target modalities (unified):
    SD3.5 LoRA -> 3-ch RGB -> ChannelExpander[tgt_mod] -> N-ch standardized
    - optical: 3-ch (identity-like)
    - s2:      12-ch (with NDVI/NDWI/NDBI/NDSI spectral consistency loss)
    - s1:      2-ch (VV, VH from RGB-like)

Loss:
  L = L_ijepa(pred_emb, true_emb) + L_decoder(target_specific)
"""

import os, json, math, time, logging
from collections import defaultdict
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torch.amp import autocast, GradScaler

# Direction A: deterministic + stochastic decomposition modules.
# These live alongside hybrid_translation.py in the same directory.
# Cascade architecture: U-Net coarse predictor (the primary path).
from cascade_unet import (CascadeUNet, EmbeddingGenerator,
                          MOD_CHANNELS as CASCADE_MOD_CHANNELS)

# Perceptual (VGG) + multi-resolution L1 losses. (GAN discriminators and
# hinge losses removed — no adversarial training in the IJEPA+U-Net model.)
from realism_losses import VGGPerceptual, multi_resolution_l1

logger = logging.getLogger("ijepa-v2")


# ===================================================================
# Modality stats
# ===================================================================
DEFAULT_MOD_STATS = {
    "optical":   {"mean": [0.4, 0.4, 0.35],  "std": [0.18, 0.16, 0.15]},
    "s2":        {"mean": [0.3]*13,           "std": [0.15]*13},
    "s1":        {"mean": [-12.0, -18.0],     "std": [4.0, 5.0]},
    "embedding": {"mean": [0.0]*64,           "std": [1.0]*64},
}
MOD_STATS = {k: {**v} for k, v in DEFAULT_MOD_STATS.items()}


def normalize_modality(arr, mod):
    stats = MOD_STATS[mod]
    mean = torch.as_tensor(stats["mean"], dtype=arr.dtype, device=arr.device)
    std = torch.as_tensor(stats["std"], dtype=arr.dtype, device=arr.device)
    n = min(arr.shape[0], mean.shape[0])
    out = arr.clone()
    out[:n] = (arr[:n] - mean[:n].view(n, 1, 1)) / (std[:n].view(n, 1, 1) + 1e-8)
    return out


def denormalize_modality(arr, mod):
    """Inverse of normalize_modality: standardized -> raw pixel range."""
    stats = MOD_STATS[mod]
    mean = torch.as_tensor(stats["mean"], dtype=arr.dtype, device=arr.device)
    std = torch.as_tensor(stats["std"], dtype=arr.dtype, device=arr.device)
    n = min(arr.shape[-3] if arr.dim() == 4 else arr.shape[0], mean.shape[0])
    out = arr.clone()
    if arr.dim() == 4:
        out[:, :n] = arr[:, :n] * std[:n].view(1, n, 1, 1) + mean[:n].view(1, n, 1, 1)
    else:
        out[:n] = arr[:n] * std[:n].view(n, 1, 1) + mean[:n].view(n, 1, 1)
    return out


def _rgb_to_modality(rgb, mod):
    """
    Inverse-ish of modality_to_rgb: cast a 3-ch RGB tensor into the target
    modality's native channel count. Intentionally simple — this is used
    only for the SD3.5 refinement path, which provides texture/detail that
    we want to ADD to the U-Net coarse output. Information loss is fine:
    the U-Net already carries the main structure; refinement is the cherry
    on top.

    Inputs:
      rgb: (B, 3, H, W) — values centered around 0 (residual, not pixel)
      mod: 'optical' | 's2' | 's1'
    Returns:
      (B, C_mod, H, W) in standardized modality space.
    """
    B, _, H, W = rgb.shape
    if mod == "optical":
        return rgb
    elif mod == "s2":
        # Put refinement RGB into S2's visual bands (B4 R, B3 G, B2 B at
        # indices 3, 2, 1) and leave the rest of the spectrum at zero.
        # The U-Net coarse already provides those bands; refinement adds
        # texture to the visible spectrum and nothing to the rest.
        # 0-indexed: B1=0, B2=1, B3=2, B4=3.
        zeros = rgb.new_zeros(B, 12, H, W)
        zeros[:, 3] = rgb[:, 0]   # R -> B4
        zeros[:, 2] = rgb[:, 1]   # G -> B3
        zeros[:, 1] = rgb[:, 2]   # B -> B2
        return zeros
    elif mod == "s1":
        # SAR is 2-channel. Use the average of R+G as VV refinement, B as VH.
        out = rgb.new_zeros(B, 2, H, W)
        out[:, 0] = 0.5 * (rgb[:, 0] + rgb[:, 1])   # VV
        out[:, 1] = rgb[:, 2]                       # VH
        return out
    else:
        raise ValueError(f"Unknown modality: {mod}")


def modality_to_rgb(arr, mod):
    """
    Convert any modality to 3-channel RGB representation in [0, 1] range.
    Used for both: (1) source image into VAE encode, (2) target hint for SD3.5.

    Input: standardized modality tensor (B, C, H, W) or (C, H, W)
    Output: (B, 3, H, W) or (3, H, W) in [0, 1] range

    Strategy:
      - optical (3ch): denormalize, clamp [0,1]
      - s2 (12-13ch): natural color = bands [3,2,1] (= B4,B3,B2 0-indexed), denorm
      - s1 (2ch): [VV, VH, (VV+VH)/2] denorm, then min-max stretch
    """
    is_batch = arr.dim() == 4
    if not is_batch:
        arr = arr.unsqueeze(0)
    B, C, H, W = arr.shape

    # Denormalize first
    den = denormalize_modality(arr, mod)

    if mod == "optical":
        rgb = den[:, :3].clamp(0, 1)
    elif mod == "s2":
        # Sentinel-2 natural color: B4 (red), B3 (green), B2 (blue) — 0-indexed 3, 2, 1
        # If only has 3 channels treat as already RGB-like
        if C >= 4:
            rgb = den[:, [3, 2, 1]]
        else:
            rgb = den[:, :3]
        rgb = rgb.clamp(0, 1)
    elif mod == "s1":
        # SAR: VV and VH are in dB, typically negative. Stretch to [0,1].
        vv = den[:, 0:1]
        vh = den[:, 1:2] if C >= 2 else vv
        avg = (vv + vh) / 2
        rgb = torch.cat([vv, vh, avg], dim=1)  # (B, 3, H, W) in dB units
        # Per-image min-max stretch using 2-98 percentile to avoid outliers
        for b in range(B):
            for ch in range(3):
                v = rgb[b, ch].flatten()
                lo = torch.quantile(v, 0.02)
                hi = torch.quantile(v, 0.98)
                rgb[b, ch] = ((rgb[b, ch] - lo) / (hi - lo + 1e-8)).clamp(0, 1)
    else:
        # Fallback: take first 3 channels, denorm, clamp
        rgb = den[:, :3].clamp(0, 1)

    return rgb if is_batch else rgb.squeeze(0)


# ===================================================================
# ChannelExpander REMOVED (Direction A refactor)
# ===================================================================
# The old ChannelExpander mapped (RGB + source_RGB + IJEPA_emb) -> N-ch.
# It is replaced by per-modality VAEs (modality_vae.py) which produce
# native-channel output directly from the SD3.5-compatible latent.
# ===================================================================


# ===================================================================
# I-JEPA → Google embedding head (mevcut)
# ===================================================================

class EmbeddingHead(nn.Module):
    """Tokens (B, 64, 768) → embedding (B, 64, 16, 16). Token grid 8×8, 2× upsample."""
    def __init__(self, token_dim=768, token_grid=8, out_channels=64):
        super().__init__()
        self.token_grid = token_grid
        self.proj1 = nn.Conv2d(token_dim, 256, kernel_size=1)
        self.norm1 = nn.GroupNorm(8, 256)
        self.conv1 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, 256)
        # 2× upsample: 8×8 → 16×16
        self.up_conv = nn.Conv2d(256, out_channels * 4, kernel_size=3, padding=1)
        self.up = nn.PixelShuffle(2)
        self.norm3 = nn.GroupNorm(8, out_channels)
        self.conv_out = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.act = nn.SiLU()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None: nn.init.zeros_(m.bias)
        nn.init.kaiming_normal_(self.conv_out.weight, nonlinearity="linear")
        with torch.no_grad():
            self.conv_out.weight.mul_(0.1)
        nn.init.zeros_(self.conv_out.bias)
        # ICNR for PixelShuffle conv
        out_ch = self.up_conv.weight.shape[0]
        sub = out_ch // 4
        if sub > 0:
            kernel = torch.empty(sub, *self.up_conv.weight.shape[1:])
            nn.init.kaiming_normal_(kernel, nonlinearity="relu")
            kernel = kernel.repeat_interleave(4, dim=0)
            with torch.no_grad():
                self.up_conv.weight.copy_(kernel[:out_ch])

    def forward(self, tokens):
        B, N, D = tokens.shape
        g = self.token_grid
        assert N == g * g, f"expected {g*g} tokens, got {N}"
        x = tokens.transpose(1, 2).reshape(B, D, g, g)
        x = self.act(self.norm1(self.proj1(x)))
        x = self.act(self.norm2(self.conv1(x)))
        x = self.up_conv(x)
        x = self.up(x)         # 8×8 → 16×16
        x = self.act(self.norm3(x))
        return self.conv_out(x)


# ===================================================================
# Top-level model
# ===================================================================

MOD_INDEX = {"optical": 0, "s2": 1, "s1": 2, "embedding": 3}


class SatJepaDiffHybrid(nn.Module):
    """
    Unified architecture: SD3.5 + LoRA + Direction-A decomposition for ALL targets.

    Pipeline:
      source (any modality) -> IJEPA encode -> EmbeddingHead -> pred_emb (B,64,16,16)
      pred_emb -> mu_head -> mu_lat (B, latent_ch, 16, 16)       [DETERMINISTIC]
      pred_emb -> ConditioningAdapter -> (h, p)                  [conditioning]
      target -> ModalityVAE[tgt_mod].encode -> true_lat          [target latent]
      diff_target = true_lat - mu_masked                         [STOCHASTIC]
      SD3.5 LoRA learns velocity on diff_target (not on true_lat directly)
      final_lat = mu_masked + diff_target
      ModalityVAE[tgt_mod].decode(final_lat) -> N-ch target output

    Outputs match target modality channel counts via per-modality VAE decoders:
      optical: 3-ch    s2: 12-ch    s1: 2-ch
    """
    def __init__(
        self,
        s2_channels: int = 12,
        token_dim: int = 768,
        token_grid: int = 8,
        cross_dim: int = 4096,
        pool_dim: int = 2048,
        latent_channels: int = 16,
        mu_mode: str = "soft",          # 'soft' | 'hard' | 'gauss'
        mu_gauss_sigma: float = 2.0,
        use_ijepa: bool = True,
        arch: str = "unet",   # 'unet' (encoder+emb) | 'embgen' (emb-only)
    ):
        super().__init__()
        self.s2_channels = s2_channels
        self.use_ijepa = use_ijepa
        self.arch = arch
        self.latent_channels = latent_channels

        # Embedding heads (one per source modality)
        self.heads = nn.ModuleDict({
            mod: EmbeddingHead(token_dim=token_dim, token_grid=token_grid)
            for mod in ["optical", "s2", "s1"]
        })

        # ----- Generative path -----
        # arch='unet'   : CascadeUNet — encodes the source image + fuses the
        #                 IJEPA embedding at the bottleneck (the main model).
        # arch='embgen' : EmbeddingGenerator — generates the target purely
        #                 from the IJEPA embedding, NEVER sees the source image
        #                 (ablation #3). Same attribute name + call signature
        #                 so the rest of the code is unchanged.
        if arch == "embgen":
            self.cascade_unet = EmbeddingGenerator(emb_channels=64, cond_dim=256)
        else:
            self.cascade_unet = CascadeUNet(s2_channels=s2_channels, cond_dim=256,
                                            use_ijepa=use_ijepa)

        # Perceptual loss (frozen VGG16) — used for LPIPS. KEPT.
        self.perceptual = VGGPerceptual()        # holds frozen VGG16
        for p in self.perceptual.parameters():
            p.requires_grad_(False)

    def encode_to_embedding(self, tokens, src_mod):
        return self.heads[src_mod](tokens)

    def num_trainable_params(self):
        out = {}
        for k in self.heads:
            out[f"head_{k}"] = sum(p.numel() for p in self.heads[k].parameters() if p.requires_grad)
        # Cascade U-Net components
        out["cascade_unet"] = sum(p.numel() for p in self.cascade_unet.parameters() if p.requires_grad)
        out["TOTAL"] = sum(out.values())
        return out


# ===================================================================
# Dataset (paired, all modalities per sample, choose tgt randomly per batch)
# ===================================================================

TARGETS = ("optical", "s2", "s1")
SOURCES = ("optical", "s2", "s1")
PAIRS = [(s, t) for s in SOURCES for t in TARGETS if s != t]  # 6 pairs


class HybridDataset(Dataset):
    """
    Each item picks a random (src, tgt) pair, returns:
      - src_image, tgt_image
      - true_embedding (for IJEPA loss)
      - coarse (32×32 edge map from src)
      - src_mod, tgt_mod
      - text_h, text_p (pre-computed caption embeddings)

    Caption: pre-computed embeddings loaded from .pt files, ONE of 3 types
    (informative/geometric/semantic) chosen randomly per sample as
    augmentation. Falls back to fixed embedding if file missing.
    """
    def __init__(self, base_ds, caption_store=None, fallback_h=None,
                  fallback_p=None, pairs=None):
        self.base = base_ds
        self.caption_store = caption_store
        self.fallback_h = fallback_h    # (77, 4096) bf16
        self.fallback_p = fallback_p    # (2048,) bf16
        self.pairs = pairs if pairs else PAIRS
        self.n_pairs = len(self.pairs)

    def __len__(self):
        return len(self.base) * self.n_pairs

    def __getitem__(self, idx):
        base_idx = idx // self.n_pairs
        pair_idx = idx % self.n_pairs
        src_mod, tgt_mod = self.pairs[pair_idx]

        optical, s2, s1, embedding, meta = self.base[base_idx]
        # Crop S2 to 12 channels (Stage 1 stem expects 12)
        if s2.shape[0] == 13:
            s2 = s2[:12]

        mods = {"optical": optical, "s2": s2, "s1": s1}
        src = normalize_modality(mods[src_mod], src_mod)
        tgt = normalize_modality(mods[tgt_mod], tgt_mod)
        emb = normalize_modality(embedding, "embedding")
        # Downsample embedding 128→16
        if emb.shape[-1] != 16:
            emb = F.avg_pool2d(emb.unsqueeze(0), kernel_size=emb.shape[-1] // 16).squeeze(0)
        # NOTE: edge coarse removed — adapter no longer uses structural hint.
        # Caption text + IJEPA semantic embedding provide all conditioning.

        # Caption embeddings: load from pre-computed .pt file, random type
        text_h, text_p = None, None
        if self.caption_store is not None and isinstance(meta, dict):
            region = meta.get("region")
            year = meta.get("year")
            x = meta.get("x")
            y = meta.get("y")
            if region and year is not None and x is not None and y is not None:
                # caption_type=None → random one of (informative/geometric/semantic)
                text_h, text_p = self.caption_store.get(region, year, x, y)
        if text_h is None:
            text_h = self.fallback_h
            text_p = self.fallback_p

        return {
            "src_img": src,
            "tgt_img": tgt,
            "true_emb": emb,
            "src_mod": src_mod,
            "tgt_mod": tgt_mod,
            "text_h": text_h,    # (77, 4096) bf16
            "text_p": text_p,    # (2048,) bf16
        }


class CaptionEmbeddingStore:
    """
    Loads pre-computed caption embeddings from .pt files (one per patch).

    Each .pt file contains 6 tensors (bfloat16):
      - informative_hidden: (77, 4096)
      - informative_pooled: (2048,)
      - geometric_hidden:   (77, 4096)
      - geometric_pooled:   (2048,)
      - semantic_hidden:    (77, 4096)
      - semantic_pooled:    (2048,)

    Strategy: lazy load from disk on demand, with a small in-memory LRU
    cache. Each .pt file is ~1.1MB, so a 2000-entry cache uses ~2GB RAM.

    File naming: {region}_{year}_x{x:04d}_y{y:04d}.pt
    """

    CAPTION_TYPES = ("informative", "geometric", "semantic")

    def __init__(self, embedding_dir: str, cache_size: int = 2000):
        self.embedding_dir = embedding_dir
        self.cache_size = cache_size
        self._cache = {}            # key → dict of 6 tensors
        self._access_order = []      # for LRU eviction
        self._bad_keys = set()       # corrupted/incomplete files (don't retry)

        if not os.path.isdir(embedding_dir):
            raise FileNotFoundError(
                f"Caption embedding dir not found: {embedding_dir}")

        # Build file index for fast lookup
        self._files = set(os.listdir(embedding_dir))
        # Strip .pt extension for fast match
        self._available_keys = {f[:-3] for f in self._files if f.endswith(".pt")}

    def _key(self, region, year, x, y):
        return f"{region}_{year}_x{x:04d}_y{y:04d}"

    def has(self, region, year, x, y):
        return self._key(region, year, x, y) in self._available_keys

    def _load(self, key):
        """
        Load .pt file with LRU eviction.
        Returns dict on success, None on corruption/missing (caller handles fallback).
        """
        if key in self._cache:
            # Mark as recently used
            try:
                self._access_order.remove(key)
            except ValueError:
                pass
            self._access_order.append(key)
            return self._cache[key]

        # Skip files we already know are corrupted (don't retry every epoch)
        if key in self._bad_keys:
            return None

        path = os.path.join(self.embedding_dir, key + ".pt")
        data = None
        try:
            try:
                data = torch.load(path, map_location="cpu", weights_only=True)
            except Exception:
                data = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:
            # Corrupted/incomplete file. Mark as bad, don't crash.
            self._bad_keys.add(key)
            try:
                # Use module logger if available, otherwise stderr
                logger.warning(f"corrupted caption embedding {key}: {e}. "
                                f"Total bad files: {len(self._bad_keys)}")
            except Exception:
                pass
            return None

        # Sanity check: must have all 6 expected tensors
        required = [f"{t}_{k}" for t in ("informative", "geometric", "semantic")
                                for k in ("hidden", "pooled")]
        if not all(r in data for r in required):
            self._bad_keys.add(key)
            return None

        # Evict oldest if cache full
        while len(self._cache) >= self.cache_size and self._access_order:
            old = self._access_order.pop(0)
            self._cache.pop(old, None)

        self._cache[key] = data
        self._access_order.append(key)
        return data

    def get(self, region, year, x, y, caption_type=None):
        """
        Get (hidden, pooled) for a patch. caption_type is one of
        'informative', 'geometric', 'semantic', or None (random).

        Returns (None, None) if patch has no embedding file or file is corrupt.
        """
        key = self._key(region, year, x, y)
        if key not in self._available_keys:
            return None, None

        data = self._load(key)
        if data is None:
            return None, None  # corrupted file → caller falls back to default
        if caption_type is None:
            caption_type = self.CAPTION_TYPES[
                torch.randint(0, len(self.CAPTION_TYPES), (1,)).item()]

        h = data[f"{caption_type}_hidden"]
        p = data[f"{caption_type}_pooled"]
        return h, p


def hybrid_collate(batch):
    """Group by dominant (src, tgt). Each batch processes ONE pair."""
    pc = defaultdict(int)
    for b in batch: pc[(b["src_mod"], b["tgt_mod"])] += 1
    dom = max(pc, key=pc.get)
    f = [b for b in batch if (b["src_mod"], b["tgt_mod"]) == dom]
    return {
        "src_img": torch.stack([b["src_img"] for b in f]),
        "tgt_img": torch.stack([b["tgt_img"] for b in f]),
        "true_emb": torch.stack([b["true_emb"] for b in f]),
        "src_mod": dom[0],
        "tgt_mod": dom[1],
        "text_h": torch.stack([b["text_h"] for b in f]),  # (B, 77, 4096) bf16
        "text_p": torch.stack([b["text_p"] for b in f]),  # (B, 2048) bf16
    }


# ===================================================================
# Visualization
# ===================================================================

def save_hybrid_vis(src_img, tgt_img, pred_img, true_emb, pred_emb,
                     src_mod, tgt_mod, path):
    """
    2x3 grid:
      Row 0: [src | tgt_GT | pred]                  — actual images
      Row 1: [(empty) | TRUE emb (PCA) | PRED emb (PCA)]  — semantic prior
    """
    from PIL import Image, ImageDraw

    def t2np(t):
        return (t.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    def to_rgb(arr):
        """
        Standardized image → [0,1] RGB for display.
        Per-channel percentile stretching (5-95%), gamma=1.0 — natural tones.
        """
        d = arr.detach().float()
        C = d.shape[0]
        if C >= 3:
            d3 = d[:3]
        elif C == 2:
            d3 = torch.stack([d[0], d[1], (d[0] + d[1]) / 2])
        else:
            d3 = d.expand(3, -1, -1)
        out = torch.zeros_like(d3)
        for ch in range(3):
            v = d3[ch].flatten()
            lo = torch.quantile(v, 0.05)
            hi = torch.quantile(v, 0.95)
            out[ch] = ((d3[ch] - lo) / (hi - lo + 1e-8)).clamp(0, 1)
        return out

    def emb_pca(emb, basis_emb=None):
        e = emb.detach().float()
        C, H, W = e.shape
        flat = e.reshape(C, -1).T
        ref = (basis_emb if basis_emb is not None else emb).detach().float()
        ref_flat = ref.reshape(ref.shape[0], -1).T
        mean = ref_flat.mean(0)
        try:
            _, _, Vt = torch.linalg.svd(ref_flat - mean, full_matrices=False)
            comp = Vt[:3]
        except Exception:
            cov = (ref_flat - mean).T @ (ref_flat - mean) / max(ref_flat.shape[0]-1, 1)
            _, vecs = torch.linalg.eigh(cov)
            comp = vecs[:, -3:].T.flip(0)
        proj = (flat - mean) @ comp.T
        proj = proj.T.reshape(3, H, W)
        lo, hi = torch.quantile(proj.flatten(), 0.02), torch.quantile(proj.flatten(), 0.98)
        proj = ((proj - lo) / (hi - lo + 1e-8)).clamp(0, 1)
        return F.interpolate(proj.unsqueeze(0), size=128, mode="nearest").squeeze(0)

    cell = 128
    rows = 2; cols = 3
    label_h = 24; gap = 2
    canvas = np.full((rows*(cell+label_h+gap), cols*(cell+gap), 3), 30, dtype=np.uint8)

    # Row 1 col 0: blank gray placeholder (could later show attention map)
    blank = torch.full((3, cell, cell), 0.15)

    cells_data = [
        (0, 0, t2np(to_rgb(src_img)), f"src ({src_mod})"),
        (0, 1, t2np(to_rgb(tgt_img)), f"tgt GT ({tgt_mod})"),
        (0, 2, t2np(to_rgb(pred_img)), f"pred ({tgt_mod})"),
        (1, 0, t2np(blank), ""),
        (1, 1, t2np(emb_pca(true_emb)), "TRUE emb (PCA)"),
        (1, 2, t2np(emb_pca(pred_emb, basis_emb=true_emb)), "PRED emb (PCA)"),
    ]
    for r, c, img, _ in cells_data:
        y0 = r*(cell+label_h+gap); x0 = c*(cell+gap)
        canvas[y0+label_h:y0+label_h+cell, x0:x0+cell] = img

    pil = Image.fromarray(canvas)
    try:
        d = ImageDraw.Draw(pil)
        for r, c, _, lab in cells_data:
            if lab:
                d.text((c*(cell+gap)+4, r*(cell+label_h+gap)+4), lab, fill=(255,255,255))
    except Exception: pass
    pil.save(path)


# ===================================================================
# Loss helpers — sharpness-promoting losses (paper Sec 3, B.3)
# ===================================================================

def gaussian_kernel_1d(window_size, sigma, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def ssim_loss(pred, target, window_size=11, sigma=1.5, data_range=2.0):
    """
    Multi-channel SSIM loss (1 - SSIM). Returns scalar.

    Operates per-channel then averages — works for any channel count
    (RGB 3-ch, S2 12-ch, S1 2-ch). Paper uses SSIM as regularization
    (λ_ssim = 0.1).

    pred, target: (B, C, H, W). data_range = max - min (~2 for standardized).
    """
    B, C, H, W = pred.shape
    device, dtype = pred.device, pred.dtype

    # Build separable Gaussian kernel
    k1d = gaussian_kernel_1d(window_size, sigma, device, dtype)
    kernel = (k1d.view(-1, 1) @ k1d.view(1, -1))  # (W, W)
    kernel = kernel.expand(C, 1, window_size, window_size).contiguous()

    pad = window_size // 2

    def _filt(x):
        return F.conv2d(x, kernel, padding=pad, groups=C)

    mu_p = _filt(pred)
    mu_t = _filt(target)
    mu_pt = mu_p * mu_t
    mu_pp = mu_p * mu_p
    mu_tt = mu_t * mu_t

    sigma_pp = _filt(pred * pred) - mu_pp
    sigma_tt = _filt(target * target) - mu_tt
    sigma_pt = _filt(pred * target) - mu_pt

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu_pt + C1) * (2 * sigma_pt + C2)) / \
               ((mu_pp + mu_tt + C1) * (sigma_pp + sigma_tt + C2) + 1e-12)
    ssim_val = ssim_map.mean()
    return 1 - ssim_val


def fourier_loss(pred, target):
    """
    Frequency-domain L1 loss on FFT magnitude.
    Forces high-frequency components (edges, fine textures) to match.
    Mitigates the L1 mean-prediction blur tendency.

    pred, target: (B, C, H, W). Returns scalar.
    """
    pred_fft = torch.fft.rfft2(pred.float(), norm="ortho")
    target_fft = torch.fft.rfft2(target.float(), norm="ortho")
    # Magnitude (energy at each freq) — phase ignored for stability
    pred_mag = torch.abs(pred_fft)
    target_mag = torch.abs(target_fft)
    return F.l1_loss(pred_mag, target_mag)


def spectral_indices_loss(pred, target, mod):
    """
    Physics-informed spectral consistency loss for Sentinel-2.

    Computes well-known spectral indices (NDVI, NDWI, NDBI, NDSI) from BOTH
    predicted and target imagery, then penalizes the L1 difference between
    them. This forces the network to produce 12-channel outputs whose
    cross-band ratios match real-world physics, even if individual band
    values drift.

    Sentinel-2 12-channel layout (B10 dropped; 0-indexed):
      0=B1   coastal aerosol
      1=B2   blue
      2=B3   green
      3=B4   red
      4-6=B5,B6,B7  red-edge
      7=B8   NIR
      8=B8A  narrow NIR
      9=B9   water vapor
      10=B11 SWIR1
      11=B12 SWIR2

    Indices:
      NDVI = (NIR - Red) / (NIR + Red)         vegetation
      NDWI = (Green - NIR) / (Green + NIR)     water
      NDBI = (SWIR1 - NIR) / (SWIR1 + NIR)     built-up
      NDSI = (Green - SWIR1) / (Green + SWIR1) snow/ice

    Inputs:
      pred, target: (B, 12, H, W) in standardized modality space
      mod: must be "s2"; else returns 0
    Returns: scalar loss (mean L1 across all indices)
    """
    if mod != "s2" or pred.shape[1] < 12:
        return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

    # Denormalize to pixel space — spectral indices are physical ratios.
    pred_pix = denormalize_modality(pred, "s2").clamp(0, 1)
    tgt_pix = denormalize_modality(target, "s2").clamp(0, 1)

    def safe_ndi(a, b):
        """Normalized difference index with epsilon."""
        return (a - b) / (a + b + 1e-6)

    # Slice band channels: keep dim for shape consistency
    p_red    = pred_pix[:, 3:4]
    p_green  = pred_pix[:, 2:3]
    p_nir    = pred_pix[:, 7:8]
    p_swir1  = pred_pix[:, 10:11]

    t_red    = tgt_pix[:, 3:4]
    t_green  = tgt_pix[:, 2:3]
    t_nir    = tgt_pix[:, 7:8]
    t_swir1  = tgt_pix[:, 10:11]

    p_ndvi = safe_ndi(p_nir, p_red)
    p_ndwi = safe_ndi(p_green, p_nir)
    p_ndbi = safe_ndi(p_swir1, p_nir)
    p_ndsi = safe_ndi(p_green, p_swir1)

    t_ndvi = safe_ndi(t_nir, t_red)
    t_ndwi = safe_ndi(t_green, t_nir)
    t_ndbi = safe_ndi(t_swir1, t_nir)
    t_ndsi = safe_ndi(t_green, t_swir1)

    l = (F.l1_loss(p_ndvi, t_ndvi) + F.l1_loss(p_ndwi, t_ndwi)
          + F.l1_loss(p_ndbi, t_ndbi) + F.l1_loss(p_ndsi, t_ndsi)) / 4.0
    return l


# ===================================================================
# Checkpoint helpers
# ===================================================================

def _save_safetensors(checkpoint_dict, path):
    """
    Save model weights as safetensors. Only weight tensors are written
    (epoch/step/best_val/config go in the .pth.tar twin file).

    Safetensors requires:
      - Flat (str → tensor) dict
      - All tensors contiguous, on CPU
      - No None entries (ijepa_state_dict can be None when frozen)
      - No nested dicts → we flatten with prefix

    Returns silently on failure (checkpoint .pth.tar still saved).
    """
    try:
        from safetensors.torch import save_file
    except ImportError:
        logger.warning(
            "safetensors not installed — skip .safetensors save. "
            "Install: pip install safetensors")
        return

    flat = {}

    def _add(prefix, sd):
        if sd is None:
            return
        for k, v in sd.items():
            if not isinstance(v, torch.Tensor):
                continue
            key = f"{prefix}.{k}" if prefix else k
            # safetensors needs contiguous CPU tensors
            t = v.detach().cpu().contiguous()
            # Avoid 0-element / scalar edge cases on some safetensors versions
            if t.numel() == 0:
                continue
            flat[key] = t

    _add("ijepa", checkpoint_dict.get("ijepa_state_dict"))
    _add("model", checkpoint_dict.get("model_state_dict"))
    _add("lora", checkpoint_dict.get("lora_state_dict"))

    if not flat:
        logger.warning(f"no tensors to save to {path}")
        return

    # Metadata: only str→str allowed by safetensors spec
    meta = {
        "epoch": str(checkpoint_dict.get("epoch", 0)),
        "global_step": str(checkpoint_dict.get("global_step", 0)),
        "best_val": str(checkpoint_dict.get("best_val", float("inf"))),
        "format": "sat-jepa-diff-hybrid-v1",
    }

    try:
        save_file(flat, path, metadata=meta)
    except Exception as e:
        logger.warning(f"safetensors save failed for {path}: {e}")


# ===================================================================
# Main training
# ===================================================================

def main(args):
    from train import thermal_wait, get_gpu_temp
    from jepa import build_crossmodal_ijepa
    from data.data import CrossModalGeoDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0); np.random.seed(0)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        torch.backends.cudnn.benchmark = True
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    meta = args.get("meta", {})
    data_cfg = args["data"]
    hcfg = args.get("hybrid", {})
    log_cfg = args.get("logging", {})
    mask_cfg = args.get("mask", {})

    crop = data_cfg.get("crop_size", 128)
    patch_size = mask_cfg.get("patch_size", 16)
    s2ch = int(meta.get("s2_channels", 12))
    hf_token = meta.get("hf_token")

    bs = hcfg.get("batch_size", 4)
    epochs = hcfg.get("epochs", 30)
    lr_encoder = float(hcfg.get("lr_encoder", 1e-5))
    lr_others = float(hcfg.get("lr_others", 5e-4))
    accum = int(hcfg.get("accum_steps", 4))
    max_iters = int(hcfg.get("max_iters_per_epoch", 0))
    ti = int(hcfg.get("thermal_check_interval", 10))
    tt = float(hcfg.get("thermal_target", 68))
    vi = int(hcfg.get("val_interval", 1))
    vis_interval = int(hcfg.get("vis_interval", 500))
    freeze_encoder = bool(hcfg.get("freeze_encoder", False))
    debug_max_samples = int(hcfg.get("debug_max_samples", 0))
    lora_rank = int(hcfg.get("lora_rank", 8))
    lora_alpha = int(hcfg.get("lora_alpha", 16))
    diff_steps_inference = int(hcfg.get("diffusion_steps", 20))
    img2img_strength = float(hcfg.get("img2img_strength", 0.35))
    w_emb = float(hcfg.get("w_embedding", 1.0))
    w_dec = float(hcfg.get("w_decoder", 1.0))

    folder = log_cfg.get("folder", "./experiments/any-to-any")
    tag = hcfg.get("write_tag", "hybrid")
    lf = int(log_cfg.get("log_freq", 50))
    os.makedirs(folder, exist_ok=True)
    vis_dir = os.path.join(folder, "hybrid_samples")
    os.makedirs(vis_dir, exist_ok=True)
    tw = lambda: thermal_wait(tt, 5)

    # ---------- Dataset ----------
    cap_dir = meta.get("caption_dir",
                        os.path.join(data_cfg["root_path"], "..", "captions"))
    base_ds = CrossModalGeoDataset(
        root_dir=data_cfg["root_path"],
        patch_size=crop,
        caption_dir=cap_dir if os.path.isdir(cap_dir) else None,
        allowed_regions=data_cfg.get("allowed_regions"),
        year_range=tuple(data_cfg["year_range"]) if data_cfg.get("year_range") else None,
    )
    logger.info(f"Base dataset: {len(base_ds)} patches")

    # Stats
    stats_path = os.path.join(folder, "modality_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path) as f: loaded = json.load(f)
        for k in MOD_STATS:
            if k in loaded: MOD_STATS[k] = loaded[k]
        logger.info(f"Loaded stats from {stats_path}")

    # NOTE: dataset and loaders are built AFTER the caption store is ready
    # (see "Caption embedding store" section below). This ensures captions are
    # available to every sample.
    nw = data_cfg.get("num_workers", 2)

    # ---------- I-JEPA encoder ----------
    logger.info("Building I-JEPA encoder...")
    bcfg = {
        "data": {"img_size": crop},
        "model": {
            "embed_dim": 768, "encoder_depth": 12, "encoder_heads": 12,
            "predictor_dim": meta.get("pred_emb_dim", 384),
            "predictor_depth": meta.get("pred_depth", 6),
            "predictor_heads": 6, "patch_size": patch_size, "pretrained": None,
            "optical_channels": 3, "s2_channels": s2ch,
            "s1_channels": 2, "embedding_channels": 64,
            "pairs_per_batch": 2,
        },
        "mask": {"num_target_blocks": 4,
                 "target_scale": mask_cfg.get("pred_mask_scale", [0.15, 0.2]),
                 "target_aspect_ratio": mask_cfg.get("aspect_ratio", [0.75, 1.5]),
                 "min_keep": mask_cfg.get("min_keep", 10)},
        "loss": {"smooth_l1_weight": 1, "cosine_weight": 2,
                 "variance_weight": 0.5, "covariance_weight": 0.1},
        "ema": {"start": 0.996, "end": 1.0},
    }
    ijepa = build_crossmodal_ijepa(bcfg).to(device)
    ckpt = meta.get("ijepa_checkpoint") or meta.get("read_checkpoint")
    if ckpt and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        sd = ck.get("model_state_dict", {})
        if sd:
            ijepa.load_state_dict(sd, strict=False)
            logger.info(f"I-JEPA: {len(sd)} keys loaded")

    if freeze_encoder:
        ijepa.eval()
        for p in ijepa.parameters(): p.requires_grad = False
        logger.info("I-JEPA FROZEN")
    else:
        ijepa.train()
        for p in ijepa.parameters(): p.requires_grad = True
        logger.info("I-JEPA UNFROZEN — fine-tune")

    # ---------- LITE MODE (unet_only): skip ALL diffusion machinery ----------
    # In unet_only we train IJEPA + CascadeUNet only. SD3.5, LoRA, the RGB VAE
    # seed, the modality VAEs' pretrained init, the system-caption embedding,
    # and the flow scheduler are ALL unnecessary. Skipping them frees ~6GB VRAM
    # and removes the HuggingFace download at startup.
    _stage_setup = str(hcfg.get("stage", "unet_only"))
    _lite = (_stage_setup == "unet_only")

    class _NoOpModule:
        """Stand-in for sd_transformer in lite mode. Absorbs .train()/.eval()
        and yields no parameters, so diffusion code paths that touch it don't
        crash. Diffusion is never actually executed in unet_only."""
        training = False
        def train(self, *a, **k): return self
        def eval(self, *a, **k): return self
        def parameters(self, *a, **k): return iter(())
        def named_parameters(self, *a, **k): return iter(())
        def to(self, *a, **k): return self
        def load_state_dict(self, *a, **k): return None

    sd_transformer = _NoOpModule() if _lite else None
    _rgb_vae_for_init = None
    sched = None
    sd_pipeline = None
    system_h = None
    system_p = None
    lora_n = 0            # no LoRA in lite mode
    cross_dim = 4096      # fixed defaults (only used by the adapter, which is
    pool_dim = 2048       # dormant in unet_only)

    if not _lite:
        # ---------- SD3.5 (frozen) + LoRA for optical ----------
        logger.info("Loading SD3.5 Medium...")
        from diffusers import (SD3Transformer2DModel, AutoencoderKL,
                                FlowMatchEulerDiscreteScheduler)
        from peft import LoraConfig, get_peft_model

        sdb = "stabilityai/stable-diffusion-3.5-medium"

        # ----- System caption embedding (loaded BEFORE transformer to save VRAM) -----
        # Fixed satellite-context prompt, encoded once and cached to disk.
        # Layout in conditioning: [system_77 | caption_77 | adapter_179] = 333 tokens.
        SYSTEM_PROMPT = (
            "High-resolution Sentinel-2 satellite image, "
            "top-down aerial view from low Earth orbit, "
            "remote sensing imagery, geographic landscape from above"
        )
        sys_path = hcfg.get("system_caption_path",
                              os.path.join(cap_dir, "system_caption_embedding.pt"))
        if not os.path.exists(sys_path):
            logger.info(f"System caption embedding not found at {sys_path}")
            logger.info(f"Generating one-time using SD3.5 text encoders...")
            logger.info(f"  Prompt: {SYSTEM_PROMPT!r}")
            from diffusers import StableDiffusion3Pipeline as _SDPipe
            # Load full pipeline (with text encoders), use briefly, then delete.
            # Done BEFORE loading our SD3.5 transformer to avoid double-VRAM.
            _gen_pipe = _SDPipe.from_pretrained(
                sdb, torch_dtype=torch.float16, token=hf_token,
                low_cpu_mem_usage=True,
            ).to(device)
            with torch.no_grad():
                _pe, _, _pp, _ = _gen_pipe.encode_prompt(
                    prompt=SYSTEM_PROMPT,
                    prompt_2=SYSTEM_PROMPT,
                    prompt_3=SYSTEM_PROMPT,
                    do_classifier_free_guidance=False,
                    device=device,
                )
            # Take first 77 tokens (CLIP-padded slot in SD3.5's 333-token layout).
            sys_h_77 = _pe[0, :77].cpu().to(torch.bfloat16).contiguous()
            sys_p_v = _pp[0].cpu().to(torch.bfloat16).contiguous()
            os.makedirs(os.path.dirname(sys_path) or ".", exist_ok=True)
            torch.save({
                "system_hidden": sys_h_77,
                "system_pooled": sys_p_v,
                "prompt_text": SYSTEM_PROMPT,
            }, sys_path)
            logger.info(f"  Saved system embedding to {sys_path}")
            # Free everything from the transient pipeline before continuing.
            del _gen_pipe, _pe, _pp
            torch.cuda.empty_cache()

        _sys = torch.load(sys_path, map_location="cpu", weights_only=False)
        system_h = _sys["system_hidden"].to(device)    # (77, 4096) bf16
        system_p = _sys["system_pooled"].to(device)    # (2048,) bf16
        logger.info(f"System caption: '{_sys.get('prompt_text', '?')}'")
        logger.info(f"  system_h={tuple(system_h.shape)}, system_p={tuple(system_p.shape)}")

        sd_transformer = SD3Transformer2DModel.from_pretrained(
            sdb, subfolder="transformer", torch_dtype=torch.float16, token=hf_token
        ).to(device)

        # Gradient checkpointing: trade compute for memory.
        # Re-computes activations during backward instead of storing them.
        # Saves ~2-3GB on SD3.5, costs ~20% slower training.
        try:
            sd_transformer.enable_gradient_checkpointing()
            logger.info("SD3.5: gradient checkpointing enabled")
        except Exception as e:
            logger.warning(f"SD3.5 gradient checkpointing failed: {e}")

        sd_transformer = get_peft_model(sd_transformer, LoraConfig(
            r=lora_rank, lora_alpha=lora_alpha, init_lora_weights="gaussian",
            target_modules=["to_q", "to_k", "to_v", "to_out.0", "net.0.proj", "net.2"]))
        lora_n = sum(p.numel() for p in sd_transformer.parameters() if p.requires_grad)
        logger.info(f"SD3.5 LoRA trainable: {lora_n:,}")

        # We still load SD3.5's RGB VAE — but ONLY to seed the modality VAEs
        # with pretrained weights where shapes match. After init it is freed.
        # ModalityVAEs now own the modality<->latent mapping (replacing both the
        # old SD3.5 VAE call AND the ChannelExpander).
        _rgb_vae_for_init = AutoencoderKL.from_pretrained(
            sdb, subfolder="vae", torch_dtype=torch.float32, token=hf_token
        )
        sched = FlowMatchEulerDiscreteScheduler.from_pretrained(
            sdb, subfolder="scheduler", token=hf_token)
        # vae_scale / vae_shift no longer used as globals — each ModalityVAE owns
        # its own learnable latent_scale / latent_shift parameters.

        # ---------- No SD3.5 pipeline needed (Direction A) ----------
        # We sample latents manually (rectified-flow Euler) and decode through
        # ModalityVAEs. The pipeline-based glue is no longer applicable since
        # the decoder is modality-specific, not the shared SD3.5 RGB VAE.
        sd_pipeline = None  # kept for backward-compat references; not used.
        logger.info("Direction-A path: SD3.5 transformer + ModalityVAE decoders (no SD pipeline).")

    # ---------- Hybrid model (heads + adapter + mu_head + modality VAEs) ----------
    if not _lite:
        cross_dim = getattr(sd_transformer.config, "joint_attention_dim", 4096)
        pool_dim = getattr(sd_transformer.config, "pooled_projection_dim", 2048)
    # (in lite mode cross_dim/pool_dim keep their 4096/2048 defaults set above)
    latent_channels = int(hcfg.get("latent_channels", 16))
    mu_mode = str(hcfg.get("mu_mode", "soft"))   # 'soft' | 'hard' | 'gauss'
    mu_gauss_sigma = float(hcfg.get("mu_gauss_sigma", 2.0))
    use_ijepa = bool(hcfg.get("use_ijepa", True))   # ABLATION: set false to
                                                    # remove the IJEPA path.
    arch = str(hcfg.get("arch", "unet"))            # 'unet' | 'embgen'
    logger.info(f"use_ijepa = {use_ijepa}  |  arch = {arch}")
    model = SatJepaDiffHybrid(
        s2_channels=s2ch,
        token_dim=768, token_grid=crop // patch_size,
        cross_dim=cross_dim, pool_dim=pool_dim,
        latent_channels=latent_channels,
        mu_mode=mu_mode, mu_gauss_sigma=mu_gauss_sigma,
        use_ijepa=use_ijepa, arch=arch,
    ).to(device)

    # (ModalityVAE seed and adapter_gain init removed — those modules are gone.)

    # Round-2 experimental scaffolding (input_stems, direct_inject) removed.
    # Direction-A pipeline replaces all of them; mu_head + ModalityVAEs are
    # the new path for everything those tried to fix.

    pc = model.num_trainable_params()
    ijepa_p = sum(p.numel() for p in ijepa.parameters() if p.requires_grad)
    logger.info("Trainable params:")
    logger.info(f"  ijepa:           {ijepa_p:>12,}")
    logger.info(f"  sd3.5 LoRA:      {lora_n:>12,}")
    for k, v in pc.items():
        logger.info(f"  {k:16s}: {v:>12,}")
    logger.info(f"  TOTAL:           {ijepa_p + lora_n + pc['TOTAL']:>12,}")

    # ---------- Caption embedding store (pre-computed, paper Sec B.7+B.3) ----------
    # User has pre-computed SD3.5-compatible text embeddings on disk:
    #   {caption_dir}/caption_embeddings/{region}_{year}_x{x:04d}_y{y:04d}.pt
    # Each file: 6 bf16 tensors (informative/geometric/semantic × hidden+pooled).
    # We DO NOT load text encoders → saves ~5GB VRAM.
    # Caption type chosen randomly per sample (natural augmentation across epochs).
    cap_emb_dir = meta.get("caption_emb_dir") or os.path.join(
        cap_dir, "caption_embeddings")
    caption_dropout_p = float(hcfg.get("caption_dropout_p", 0.15))

    if not os.path.isdir(cap_emb_dir):
        raise FileNotFoundError(
            f"Caption embedding dir not found: {cap_emb_dir}\n"
            f"Set 'caption_emb_dir' in meta or place .pt files in "
            f"<caption_dir>/caption_embeddings/")

    caption_store = CaptionEmbeddingStore(cap_emb_dir, cache_size=2000)
    logger.info(
        f"Caption embeddings: {len(caption_store._available_keys)} files in "
        f"{cap_emb_dir}, LRU cache=2000")

    # Build fallback embedding by averaging a small sample (used for caption
    # dropout AND for patches with no caption file). Average is a reasonable
    # "neutral" embedding that doesn't bias toward any specific caption.
    logger.info("Building fallback caption embedding from sample average...")
    sample_keys = list(caption_store._available_keys)[:100]
    if not sample_keys:
        raise RuntimeError("No caption embedding files found — cannot build fallback")

    fb_h_list, fb_p_list = [], []
    for k in sample_keys:
        try:
            d = torch.load(os.path.join(cap_emb_dir, k + ".pt"),
                            map_location="cpu", weights_only=False)
            for ct in ("informative", "geometric", "semantic"):
                fb_h_list.append(d[f"{ct}_hidden"].float())
                fb_p_list.append(d[f"{ct}_pooled"].float())
        except Exception as e:
            logger.warning(f"  skip {k}: {e}")
    fallback_h = torch.stack(fb_h_list).mean(dim=0).to(torch.bfloat16)  # (77, 4096)
    fallback_p = torch.stack(fb_p_list).mean(dim=0).to(torch.bfloat16)  # (2048,)
    logger.info(
        f"Fallback embedding: hidden={fallback_h.shape}, pooled={fallback_p.shape}")

    # Re-create dataset WITH caption store (was created earlier without it).
    # Old dataset still works but its samples won't have caption embeddings.
    ds = HybridDataset(base_ds, caption_store=caption_store,
                        fallback_h=fallback_h, fallback_p=fallback_p)
    if debug_max_samples and 0 < debug_max_samples < len(ds):
        rng = np.random.RandomState(0)
        chosen = rng.choice(len(ds), debug_max_samples, replace=False).tolist()
        tds = Subset(ds, chosen)
        vds = Subset(ds, chosen[:min(len(chosen), 16)])
    else:
        n = len(ds); nv = max(1, int(0.1 * n))
        tds, vds = random_split(ds, [n - nv, nv],
                                  generator=torch.Generator().manual_seed(0))
    train_loader = DataLoader(tds, batch_size=bs, shuffle=True, num_workers=nw,
                                pin_memory=True, drop_last=True,
                                collate_fn=hybrid_collate, persistent_workers=nw>0)
    val_loader = DataLoader(vds, batch_size=bs, shuffle=False, num_workers=nw,
                              pin_memory=True, collate_fn=hybrid_collate,
                              persistent_workers=nw>0)
    logger.info(
        f"Dataset re-built with caption store. Train: {len(tds)}, Val: {len(vds)}")

    # Caption dropout helper: applied in forward_step on already-loaded tensors
    def apply_caption_dropout(text_h, text_p, training):
        """Replace random samples in batch with fallback embedding."""
        if not training or caption_dropout_p <= 0:
            return text_h, text_p
        B = text_h.shape[0]
        mask = torch.rand(B, device=text_h.device) < caption_dropout_p
        if mask.any():
            fb_h_dev = fallback_h.to(text_h.device, dtype=text_h.dtype)
            fb_p_dev = fallback_p.to(text_p.device, dtype=text_p.dtype)
            text_h = torch.where(mask.view(B, 1, 1), fb_h_dev.unsqueeze(0), text_h)
            text_p = torch.where(mask.view(B, 1), fb_p_dev.unsqueeze(0), text_p)
        return text_h, text_p

    logger.info(f"Caption pipeline ready. Dropout p={caption_dropout_p}")

    # ---------- (GAN discriminators removed) ----------
    discriminators = None
    opt_d = None
    scaler_d = None

    # ---------- Optimizer (generator side) ----------
    encoder_params = [p for p in ijepa.parameters() if p.requires_grad]
    other_params = list(model.parameters())
    if sd_transformer is not None:
        other_params += [p for p in sd_transformer.parameters() if p.requires_grad]
    if encoder_params:
        opt = torch.optim.AdamW([
            {"params": encoder_params, "lr": lr_encoder, "name": "encoder"},
            {"params": other_params, "lr": lr_others, "name": "others"},
        ], weight_decay=0.01, betas=(0.9, 0.95))
    else:
        opt = torch.optim.AdamW([
            {"params": other_params, "lr": lr_others, "name": "others"},
        ], weight_decay=0.01, betas=(0.9, 0.95))
    scaler = GradScaler("cuda", enabled=True)

    ipe = len(train_loader)
    if max_iters > 0: ipe = min(ipe, max_iters)
    total_steps = max(1, ipe * epochs // accum)
    warmup_steps = min(500, total_steps // 20)

    def get_lr(step, base):
        if step < warmup_steps: return base * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return base * 0.5 * (1 + math.cos(math.pi * progress))

    logger.info(f"Iters/ep: {ipe}, EffBS: {bs*accum}, TotalSteps: {total_steps}")

    best_val = float("inf")
    gs = 0
    start_epoch = 0

    # ---------- Resume ----------
    resume = (hcfg.get("read_checkpoint")
              or os.path.join(folder, f"{tag}-latest.pth.tar"))
    if os.path.exists(resume):
        logger.info(f"Resuming: {resume}")
        rck = torch.load(resume, map_location=device, weights_only=False)
        if "ijepa_state_dict" in rck:
            ijepa.load_state_dict(rck["ijepa_state_dict"], strict=False)
        if "model_state_dict" in rck:
            model.load_state_dict(rck["model_state_dict"], strict=False)
        if "lora_state_dict" in rck:
            sd_transformer.load_state_dict(rck["lora_state_dict"], strict=False)
        start_epoch = rck.get("epoch", 0)
        gs = rck.get("global_step", 0)
        best_val = rck.get("best_val", float("inf"))
        logger.info(f"  epoch={start_epoch} step={gs} best={best_val:.4f}")

    # CFG and sampling config
    cfg_scale = float(hcfg.get("cfg_scale", 3.0))
    diff_steps_optical = int(hcfg.get("diffusion_steps", 50))

    # System caption embedding loaded above (before SD3.5 transformer to save VRAM).
    # Adapter token budget: 333 (SD3.5 layout) - 77 (system) - 77 (caption) = 179
    # ROUND-2: configurable via hcfg so we can probe the cross-attn bottleneck.
    ADAPTER_OUT_TOKENS = int(hcfg.get("adapter_out_tokens", 179))

    # ---------- Conditioning builder (single source of truth) ----------
    # Format: [system_77 | caption_77 | adapter_179_pooled] = (B, 333, 4096)
    # System provides "satellite imagery" context (always present).
    # Caption provides per-sample semantic info (Amazon forest, Sahara desert, etc).
    # Adapter provides IJEPA-derived spatial conditioning (warmup-gated).
    adapter_warmup_steps = int(hcfg.get("adapter_warmup_steps", 1500))
    adapter_ramp_steps = int(hcfg.get("adapter_ramp_steps", 1000))

    # ROUND-2 hyperparams removed (input_stems, direct_inject, infonce,
    # pair_loss_weights). Direction-A introduces its own:
    #   w_det, w_stoch, w_recon, w_vae_rec, w_vae_kl, w_spec, mu_mode,
    #   mu_gauss_sigma, latent_channels — all read inside forward_step.
    gain_log_interval = int(hcfg.get("gain_log_interval", 50))

    # ---------- Sampling ----------
    @torch.no_grad()
    def sample_target(tgt_mod, src_image, src_mod, pred_emb):
        """
        Returns the U-Net coarse prediction (the final output — no diffusion).
          src_image: (B, C_src, 128, 128)
          src_mod:   source modality string
          pred_emb:  (B, 64, 16, 16) — IJEPA embedding (zeros if use_ijepa=False)
          tgt_mod:   target modality string
        """
        was_training_m = model.training
        model.eval()
        try:
            coarse_pred = model.cascade_unet(
                src_image.float(), src_mod, tgt_mod, pred_emb.float())
        finally:
            if was_training_m: model.train()
        return coarse_pred

    # ---------- Forward step ----------
    def forward_step(batch):
        """
        Cascade forward step (3 stages, selected by config 'stage' key).

        STAGE 1 — 'unet_only' (typical: epochs 1-5)
          Train only U-Net (and IJEPA fine-tune).
          ModalityVAEs and SD3.5 LoRA are skipped.
          Loss = coarse L1 + LPIPS + spectral

        STAGE 2 — 'vae_warmup' (typical: epochs 6-10)
          Freeze U-Net (set freeze_unet=True in config or detach in code).
          Train ModalityVAEs on target reconstruction (so they can be used
          as the latent for residual diffusion in stage 3).
          SD3.5 still skipped.
          Loss = coarse L1 (frozen contribution) + L_vae_recon + L_vae_kl

        STAGE 3 — 'cascade' (typical: epochs 11+)
          Full cascade. Refinement of coarse_pred in the target modality's
          own latent space:
            1. coarse_pred -> ModalityVAE[tgt].encode -> coarse_lat
            2. tgt         -> ModalityVAE[tgt].encode -> tgt_lat
            3. residual_lat = tgt_lat - coarse_lat
            4. SD3.5 LoRA learns velocity for residual_lat
            5. residual_est = noisy - sig * out
            6. final_lat = coarse_lat + residual_est
            7. final_pred = ModalityVAE[tgt].decode(final_lat)
          Per-modality refinement, full channel coverage in every modality.
        """
        src = batch["src_img"].to(device, non_blocking=True)
        tgt = batch["tgt_img"].to(device, non_blocking=True)
        true_emb = batch["true_emb"].to(device, non_blocking=True)
        src_mod = batch["src_mod"]
        tgt_mod = batch["tgt_mod"]
        B = src.shape[0]

        stage = str(hcfg.get("stage", "unet_only"))    # unet_only | vae_warmup | cascade
        freeze_unet = bool(hcfg.get("freeze_unet", False))

        use_ijepa = getattr(model, "use_ijepa", True)

        if use_ijepa:
            # ----- I-JEPA forward (source -> tokens) -----
            if freeze_encoder:
                with torch.no_grad():
                    tokens = ijepa.encode(src_mod, src)
                tokens = tokens.detach()
            else:
                tokens = ijepa.encode(src_mod, src)

            # ----- Embedding head -----
            pred_emb = model.encode_to_embedding(tokens.float(), src_mod)
            # IJEPA embedding loss: L1 (magnitude) + cosine (direction/semantics).
            # L1 alone rewards predicting the *mean* embedding -> blurry, generic
            # predictions. The cosine term aligns the per-pixel feature DIRECTION,
            # which forces IJEPA to capture the discriminative semantic content.
            l_emb_l1 = F.l1_loss(pred_emb, true_emb)
            pe = pred_emb.float()
            te = true_emb.float()
            cos = F.cosine_similarity(pe, te, dim=1)        # (B, 16, 16)
            l_emb_cos = (1.0 - cos).mean()
            w_emb_cos = float(hcfg.get("w_embedding_cos", 0.5))
            l_emb = l_emb_l1 + w_emb_cos * l_emb_cos
        else:
            # ABLATION: no IJEPA. No encode, no embedding head, no l_emb.
            # A zero pred_emb is passed to the U-Net purely as a placeholder;
            # use_ijepa=False makes the U-Net ignore it entirely.
            pred_emb = torch.zeros(B, 64, 16, 16, device=device)
            zero = torch.zeros((), device=device)
            l_emb = zero
            l_emb_l1 = zero
            l_emb_cos = zero

        # ============================================================
        # CASCADE U-NET — coarse prediction (always runs)
        # ============================================================
        if freeze_unet:
            with torch.no_grad():
                coarse_pred = model.cascade_unet(
                    src.float(), src_mod, tgt_mod, pred_emb.float())
            coarse_pred = coarse_pred.detach()
        else:
            coarse_pred = model.cascade_unet(
                src.float(), src_mod, tgt_mod, pred_emb.float())

        # ----- Coarse losses (always computed; might be downweighted later) -----
        l_coarse_l1 = multi_resolution_l1(coarse_pred.float(), tgt.float(),
                                            scales=(1, 2, 4))

        l_lpips = coarse_pred.new_zeros(())
        w_lpips_cfg = float(hcfg.get("w_lpips", 0.02))
        if w_lpips_cfg > 0:
            l_lpips = model.perceptual(coarse_pred.float(), tgt.float(), tgt_mod)

        l_spec = spectral_indices_loss(coarse_pred.float(), tgt.float(), tgt_mod)

        # (Modality-VAE and SD3.5 refinement removed. These loss terms stay as
        #  zero tensors so the loss assembly below is unchanged; their weights
        #  are 0 in unet_only anyway.)
        l_vae_recon = coarse_pred.new_zeros(())
        l_vae_kl    = coarse_pred.new_zeros(())
        vae_active  = False
        l_diff_mse   = coarse_pred.new_zeros(())
        l_diff_ssim  = coarse_pred.new_zeros(())
        l_final_l1   = coarse_pred.new_zeros(())
        final_pred   = coarse_pred  # U-Net coarse IS the final output
        refine_active = False

        # ----- Loss assembly -----
        w_coarse  = float(hcfg.get("w_coarse",  1.0))
        w_lpips_w = w_lpips_cfg
        w_spec_h  = float(hcfg.get("w_spec",    1.0))
        w_vae_rec = float(hcfg.get("w_vae_rec", 0.5)) if vae_active else 0.0
        w_vae_kl  = float(hcfg.get("w_vae_kl",  1e-3)) if vae_active else 0.0
        w_diff    = float(hcfg.get("w_stoch",   1.0)) if refine_active else 0.0
        w_final   = float(hcfg.get("w_final",   1.0)) if refine_active else 0.0

        # If U-Net is frozen, downweight its loss component so the gradient
        # signal focuses on the active stage modules.
        if freeze_unet:
            w_coarse = 0.0
            w_lpips_w = 0.0
            w_spec_h = 0.0

        # Safety clamp on the diffusion term. With residual normalization the
        # MSE should sit near ~1, but an early bad batch can still spike it.
        # Clamping the *loss contribution* (not the logged value) stops one
        # outlier batch from producing huge gradients and a NaN epidemic.
        l_diff_term = (l_diff_mse + 0.1 * l_diff_ssim)
        if isinstance(l_diff_term, torch.Tensor):
            l_diff_term = l_diff_term.clamp(max=10.0)

        l_dec = (w_coarse  * l_coarse_l1
                 + w_lpips_w * l_lpips
                 + w_spec_h  * l_spec
                 + w_vae_rec * l_vae_recon
                 + w_vae_kl  * l_vae_kl
                 + w_diff    * l_diff_term
                 + w_final   * l_final_l1)

        l_dec_components = {
            "coarse_l1":  float(l_coarse_l1.item()),
            "lpips":      float(l_lpips.item()) if isinstance(l_lpips, torch.Tensor) else 0.0,
            "spectral":   float(l_spec.item())  if isinstance(l_spec, torch.Tensor)  else 0.0,
            "vae_recon":  float(l_vae_recon.item()) if isinstance(l_vae_recon, torch.Tensor) else 0.0,
            "vae_kl":     float(l_vae_kl.item())    if isinstance(l_vae_kl, torch.Tensor)    else 0.0,
            "diff_mse":   float(l_diff_mse.item()),
            "diff_ssim":  float(l_diff_ssim.item()),
            "final_l1":   float(l_final_l1.item()),
            "mask_mean":  1.0,
            # Legacy aliases for existing logging code
            "expand_l1":  float(l_coarse_l1.item()),
            "recon":      float(l_coarse_l1.item()),
            "recon_real": float(l_final_l1.item()) if refine_active else float(l_coarse_l1.item()),
        }

        skip_batch = False
        if torch.isnan(l_dec) or torch.isinf(l_dec):
            skip_batch = True
        if torch.isnan(l_emb) or torch.isinf(l_emb):
            skip_batch = True

        loss = w_emb * l_emb + w_dec * l_dec

        info = {
            "loss":  float(loss.item())  if not skip_batch else float("nan"),
            "l_emb": float(l_emb.item()) if not skip_batch else float("nan"),
            "l_emb_l1":  float(l_emb_l1.item())  if not skip_batch else float("nan"),
            "l_emb_cos": float(l_emb_cos.item()) if not skip_batch else float("nan"),
            "l_dec": float(l_dec.item()) if not skip_batch else float("nan"),
            "skip":  skip_batch,
            "_gan_active": False,
            "_refine_active": refine_active,
            "_stage": stage,
        }
        if not skip_batch:
            for k, v in l_dec_components.items():
                info[f"dec_{k}"] = float(v)

        tensors = {
            "src": src, "tgt": tgt, "true_emb": true_emb, "pred_emb": pred_emb,
            "pred_img": final_pred.detach(),
            "coarse_pred_detached": coarse_pred.detach(),
            "src_mod": src_mod, "tgt_mod": tgt_mod,
        }
        return loss, info, tensors

    # ---------- Health check ----------
    logger.info("\n" + "="*60 + "\nHYBRID HEALTH CHECK\n" + "="*60)
    try:
        hc = next(iter(train_loader))
        loss, info, tensors = forward_step(hc)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); opt.zero_grad()
        logger.info(f"[HC] {hc['src_mod']}→{hc['tgt_mod']} "
                    f"loss={info['loss']:.4f} emb={info['l_emb']:.4f} "
                    f"dec={info['l_dec']:.4f} "
                    f"VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB")
        torch.cuda.empty_cache()
        logger.info("HEALTH CHECK PASSED\n" + "="*60)
    except Exception as e:
        logger.error(f"HEALTH CHECK FAILED: {e}")
        import traceback; traceback.print_exc(); raise

    # ---------- Training loop ----------
    logger.info(f"\nHybrid training: {epochs} epochs\n")
    for epoch in range(start_epoch, epochs):
        if not freeze_encoder: ijepa.train()
        model.train(); sd_transformer.train()
        ep_acc = defaultdict(lambda: [0.0, 0])
        ep_pair = defaultdict(lambda: [0.0, 0])
        t0 = time.time()

        for itr, batch in enumerate(train_loader):
            if max_iters > 0 and itr >= max_iters: break
            if itr % ti == 0: tw()
            if itr % accum == 0: opt.zero_grad(set_to_none=True)

            for pg in opt.param_groups:
                base = lr_encoder if pg["name"] == "encoder" else lr_others
                pg["lr"] = get_lr(gs // accum, base)

            try:
                loss, info, tensors = forward_step(batch)
                loss = loss / accum
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    opt.zero_grad(set_to_none=True)
                    logger.warning(f"OOM iter {itr}, skipping")
                    continue
                raise

            # NaN/skip handling: zero ALL gradients, do NOT step optimizer.
            # Critical: if grads have NaN, optimizer state gets corrupted permanently.
            if info.get("skip", False) or torch.isnan(loss) or torch.isinf(loss):
                opt.zero_grad(set_to_none=True)
                # Track NaN frequency
                if not hasattr(forward_step, "_nan_count"):
                    forward_step._nan_count = 0
                forward_step._nan_count += 1
                if forward_step._nan_count % 50 == 1:
                    logger.warning(
                        f"NaN/skip iter {itr} ({batch['src_mod']}→{batch['tgt_mod']}). "
                        f"Total NaN skips: {forward_step._nan_count}")
                # Abort if NaN epidemic — saves time
                if forward_step._nan_count > 200:
                    logger.error("Too many NaN skips (>200). Training is unstable.")
                    logger.error("Likely cause: optimizer state already corrupted.")
                    logger.error("Recommend: delete checkpoint, restart from scratch.")
                    raise RuntimeError("NaN epidemic — training aborted")
                continue

            scaler.scale(loss).backward()
            for k, v in info.items():
                if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
                    ep_acc[k][0] += v; ep_acc[k][1] += 1
            pkey = f"{batch['src_mod']}→{batch['tgt_mod']}"
            if not math.isnan(info["l_dec"]):
                ep_pair[pkey][0] += info["l_dec"]; ep_pair[pkey][1] += 1
            gs += 1

            # Discriminator step is disabled in the cascade architecture.
            # GAN can be re-enabled in a later phase once cascade is stable.

            if (itr + 1) % accum == 0:
                # Unscale gradients for clipping
                scaler.unscale_(opt)

                # Check for NaN gradients (GradScaler will skip step automatically
                # if it finds inf/nan, but we want to log occurrences)
                grad_has_nan = False
                for pg in opt.param_groups:
                    for p in pg["params"]:
                        if p.grad is not None and (torch.isnan(p.grad).any()
                                                    or torch.isinf(p.grad).any()):
                            grad_has_nan = True
                            break
                    if grad_has_nan: break

                if grad_has_nan:
                    if not hasattr(forward_step, "_grad_nan_count"):
                        forward_step._grad_nan_count = 0
                    forward_step._grad_nan_count += 1
                    if forward_step._grad_nan_count % 20 == 1:
                        logger.warning(f"NaN gradients at iter {itr}. "
                                        f"Total: {forward_step._grad_nan_count}")
                else:
                    params_for_clip = (list(ijepa.parameters())
                                        + list(model.parameters())
                                        + list(sd_transformer.parameters()))
                    torch.nn.utils.clip_grad_norm_(params_for_clip, 1.0)

                # CRITICAL: Always call step + update, even if grads are NaN.
                # GradScaler.step() internally checks for inf/nan and skips
                # the optimizer.step() call if found. update() must be called
                # every iteration for the scaler state machine to work correctly.
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            if itr % lf == 0:
                gt = get_gpu_temp(); ts_ = f"{gt}°C" if gt else "?"
                logger.info(
                    f"[E{epoch+1}/{epochs} I{itr:5d}/{ipe}] "
                    f"{batch['src_mod']}→{batch['tgt_mod']} "
                    f"loss={info['loss']:.4f} emb={info['l_emb']:.4f} "
                    f"dec={info['l_dec']:.4f} "
                    f"GPU={ts_} mem={torch.cuda.max_memory_allocated()/1e9:.1f}GB")

            # ----- Mid-epoch quick visualization -----
            # Every vis_interval iters, sample ONE image from current batch using
            # reduced steps (faster). Lets us see progress without waiting for
            # epoch end (epochs can take hours with full dataset).
            if (vis_interval > 0 and itr > 0 and itr % vis_interval == 0):
                try:
                    model.eval()
                    if not freeze_encoder: ijepa.eval()
                    with torch.no_grad():
                        # Use first sample of current batch
                        src1 = batch["src_img"][:1].to(device)
                        tgt1 = batch["tgt_img"][:1].to(device)
                        true_emb1 = batch["true_emb"][:1].to(device)

                        if getattr(model, "use_ijepa", True):
                            toks1 = ijepa.encode(batch["src_mod"], src1)
                            pe1 = model.encode_to_embedding(toks1.float(), batch["src_mod"])
                        else:
                            pe1 = torch.zeros(1, 64, 16, 16, device=device)

                        sampled = sample_target(
                            tgt_mod=batch["tgt_mod"],
                            src_image=src1, src_mod=batch["src_mod"],
                            pred_emb=pe1,
                        )
                        # sampled is in standardized space (B, N_ch, H, W)
                        pred_vis = sampled[0]

                        save_hybrid_vis(
                            src1[0], tgt1[0], pred_vis, true_emb1[0], pe1[0],
                            batch["src_mod"], batch["tgt_mod"],
                            os.path.join(vis_dir,
                                          f"e{epoch+1}_i{itr}_{batch['src_mod']}_to_{batch['tgt_mod']}.png"))
                except Exception as e:
                    logger.warning(f"mid-epoch vis failed: {e}")
                finally:
                    model.train()
                    if not freeze_encoder: ijepa.train()

        logger.info(f"\nEpoch {epoch+1} ({time.time()-t0:.0f}s):")
        for k in sorted(ep_acc.keys()):
            s, c = ep_acc[k]
            if c > 0: logger.info(f"  {k:10s}: {s/c:.4f}")
        logger.info(f"  Per-pair l_dec:")
        for pk in sorted(ep_pair.keys()):
            s, c = ep_pair[pk]
            if c > 0: logger.info(f"    {pk:25s}: {s/c:.4f} (n={c})")

        # ---------- Validation ----------
        if (epoch + 1) % vi == 0:
            torch.cuda.empty_cache()
            model.eval(); sd_transformer.eval(); ijepa.eval()
            from metrics import compute_all_metrics, FIDAccumulator, to_rgb_for_fid
            vm = defaultdict(list)
            # Per-pair metrics: vm_metrics["s1->optical"]["psnr"] = [list of values]
            vm_metrics = defaultdict(lambda: defaultdict(list))
            # Per-pair FID accumulators (FID is batch-level, needs accumulation)
            fid_per_pair = defaultdict(lambda: FIDAccumulator(device=device))
            vis_saved = 0
            n_val_samples = int(hcfg.get("n_val_samples", 30))  # per-eval cap
            n_vis = int(hcfg.get("n_val_vis", 6))

            with torch.no_grad():
                for j, vb in enumerate(val_loader):
                    if j >= n_val_samples: break
                    tw()
                    try:
                        # 1. Forward (loss only, no sampling)
                        _, info, tensors = forward_step(vb)
                    except RuntimeError as e:
                        if "out of memory" in str(e).lower():
                            torch.cuda.empty_cache(); continue
                        raise
                    for k, v in info.items():
                        if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
                            vm[k].append(v)
                    pkey = f"{vb['src_mod']}->{vb['tgt_mod']}"
                    if not math.isnan(info["l_dec"]):
                        vm[f"{pkey}/l_dec"].append(info["l_dec"])

                    # 2. Sampling for metrics + viz
                    try:
                        src = vb["src_img"].to(device, non_blocking=True)
                        if getattr(model, "use_ijepa", True):
                            if freeze_encoder:
                                with torch.no_grad():
                                    toks = ijepa.encode(vb["src_mod"], src)
                            else:
                                toks = ijepa.encode(vb["src_mod"], src)
                            pe = model.encode_to_embedding(toks.float(), vb["src_mod"])
                        else:
                            pe = torch.zeros(src.shape[0], 64, 16, 16, device=device)

                        # Sample (U-Net coarse = final output)
                        sampled = sample_target(
                            tgt_mod=vb["tgt_mod"],
                            src_image=src[:1], src_mod=vb["src_mod"],
                            pred_emb=pe[:1],
                        )
                        # sampled is standardized space (1, N_ch, 128, 128)
                        # Normalize both to [0,1] by min-max for metrics
                        pred_metric = (sampled + 3) / 6
                        pred_metric = pred_metric.clamp(0, 1)
                        tgt_metric = (vb["tgt_img"][:1].to(device).float() + 3) / 6
                        tgt_metric = tgt_metric.clamp(0, 1)
                        pred_for_vis = sampled[0]

                        # Compute per-sample metrics on sampled output
                        if pred_metric.shape == tgt_metric.shape:
                            try:
                                ms = compute_all_metrics(
                                    pred_metric, tgt_metric,
                                    device=device, use_lpips=True,
                                )
                                for mname, mval in ms.items():
                                    if not (isinstance(mval, float) and math.isnan(mval)):
                                        vm_metrics[pkey][mname].append(mval)
                            except Exception as e:
                                logger.warning(f"metric compute failed: {e}")

                            # FID: convert to 3-ch RGB then accumulate
                            try:
                                pred_rgb = to_rgb_for_fid(pred_metric)
                                tgt_rgb = to_rgb_for_fid(tgt_metric)
                                fid_per_pair[pkey].add(pred_rgb, tgt_rgb)
                            except Exception as e:
                                logger.warning(f"FID accumulate failed: {e}")

                        # Save vis if quota left
                        if vis_saved < n_vis:
                            save_hybrid_vis(
                                vb["src_img"][0].to(device),
                                vb["tgt_img"][0].to(device),
                                pred_for_vis,
                                vb["true_emb"][0].to(device),
                                pe[0],
                                vb["src_mod"], vb["tgt_mod"],
                                os.path.join(vis_dir,
                                              f"val_e{epoch+1}_{vb['src_mod']}_to_{vb['tgt_mod']}_{j}.png"))
                            vis_saved += 1
                    except Exception as e:
                        logger.warning(f"sample/metric failed ({vb['src_mod']}->{vb['tgt_mod']}): {e}")
                        import traceback; traceback.print_exc()

            # ---- Logging ----
            logger.info(f"\n{'='*70}")
            logger.info(f"  VALIDATION — Epoch {epoch+1}")
            logger.info(f"{'='*70}")
            logger.info(f"  Loss components (training-style):")
            for k in sorted(vm.keys()):
                if "/" not in k:  # global metrics
                    logger.info(f"    {k:24s}: {np.mean(vm[k]):.4f}")

            logger.info(f"\n  Per-pair sampling metrics (on real samples):")
            logger.info(f"  {'pair':<20s} {'L1↓':>7s} {'MSE↓':>7s} {'PSNR↑':>7s} "
                        f"{'SSIM↑':>7s} {'GSSIM↑':>7s} {'LPIPS↓':>7s} {'FID↓':>8s}  (n)")
            for pk in sorted(vm_metrics.keys()):
                m = vm_metrics[pk]
                n = len(m.get("l1", []))
                if n == 0: continue
                fid_val = fid_per_pair[pk].compute()
                fid_str = f"{fid_val:>8.2f}" if not math.isnan(fid_val) else f"{'n/a':>8s}"
                logger.info(
                    f"  {pk:<20s} "
                    f"{np.mean(m.get('l1', [0])):>7.4f} "
                    f"{np.mean(m.get('mse', [0])):>7.4f} "
                    f"{np.mean(m.get('psnr', [0])):>7.2f} "
                    f"{np.mean(m.get('ssim', [0])):>7.4f} "
                    f"{np.mean(m.get('gssim', [0])):>7.4f} "
                    f"{np.mean(m.get('lpips', [0])):>7.4f} "
                    f"{fid_str}  ({n})"
                )
            logger.info(f"{'='*70}")

            v_loss = np.mean(vm["loss"]) if vm["loss"] else float("inf")
            cd = {
                "ijepa_state_dict": ijepa.state_dict() if not freeze_encoder else None,
                "model_state_dict": model.state_dict(),
                "lora_state_dict": {n: p.cpu()
                                      for n, p in sd_transformer.named_parameters()
                                      if "lora" in n.lower()},
                "epoch": epoch + 1, "global_step": gs,
                "best_val": min(best_val, v_loss),
                "config": args,
            }
            torch.save(cd, os.path.join(folder, f"{tag}-latest.pth.tar"))
            _save_safetensors(cd, os.path.join(folder, f"{tag}-latest.safetensors"))
            if v_loss < best_val:
                best_val = v_loss
                torch.save(cd, os.path.join(folder, f"{tag}-best.pth.tar"))
                _save_safetensors(cd, os.path.join(folder, f"{tag}-best.safetensors"))
                logger.info(f"★ Best: {best_val:.4f}")

    logger.info(f"\nTRAINING COMPLETE. Best: {best_val:.4f}")


# ===================================================================
# Smoke test
# ===================================================================
if __name__ == "__main__":
    print("IJEPA + U-Net smoke test...")
    model = SatJepaDiffHybrid(s2_channels=12)
    pc = model.num_trainable_params()
    print("Model params:")
    for k, v in pc.items():
        print(f"  {k:18s}: {v:>12,}")
    B = 2
    tokens = torch.randn(B, 64, 768)
    pe = model.encode_to_embedding(tokens, "optical")
    print(f"  pred_emb = {tuple(pe.shape)}")
    print("OK")