"""
Cross-Modal I-JEPA v2 — Improved Architecture
==============================================
Key improvements over v1:

1. VICReg-inspired loss: Adds variance + covariance regularization to the
   Smooth L1 loss. This directly addresses the silhouette score decay 
   observed in v1 — the model was learning cross-modal alignment but 
   losing discriminative power (uniformity-alignment tradeoff).

2. Weighted modality sampling: S1↔optical pairs are harder (SAR is noisy),
   so we upweight them during training. This forces the backbone to learn
   better SAR-invariant features instead of taking the easy optical↔S2 path.

3. Multi-loss formulation: smooth_l1 + cosine + variance + covariance,
   each with configurable weights from YAML config. This is the VICReg
   insight: explicit regularizers prevent collapse without needing negative
   pairs (InfoNCE) or stop-gradient tricks (BYOL beyond EMA).

4. All hyperparameters from config file (no CLI args needed).
"""

import math
import copy
from typing import List, Optional, Tuple, Dict
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


# ===================================================================
# Transformer Building Blocks
# ===================================================================

class Attention(nn.Module):
    def __init__(self, dim, num_heads=12, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim=None, drop=0.):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True, drop=0., attn_drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads, qkv_bias, attn_drop, drop)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# ===================================================================
# Context Encoder (Shared ViT)
# ===================================================================

class ContextEncoder(nn.Module):
    """Shared ViT backbone with gradient checkpointing support."""

    def __init__(self, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0,
                 qkv_bias=True, drop_rate=0.0, attn_drop_rate=0.0,
                 use_grad_checkpoint=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.use_grad_checkpoint = use_grad_checkpoint
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, qkv_bias, drop_rate, attn_drop_rate)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def load_pretrained(self, state_dict, strict=False):
        own = self.state_dict()
        loaded, skipped = 0, 0
        for name, param in state_dict.items():
            if name in own and own[name].shape == param.shape:
                own[name].copy_(param); loaded += 1
            elif name in own:
                skipped += 1
        print(f"[ContextEncoder] Loaded {loaded}, skipped {skipped}")

    def forward(self, tokens):
        for blk in self.blocks:
            if self.use_grad_checkpoint and self.training:
                tokens = grad_checkpoint(blk, tokens, use_reentrant=False)
            else:
                tokens = blk(tokens)
        return self.norm(tokens)


# ===================================================================
# Predictor
# ===================================================================

class Predictor(nn.Module):
    """Shallow transformer predictor for I-JEPA."""

    def __init__(self, embed_dim=768, predictor_dim=384, depth=6,
                 num_heads=6, num_patches=64):
        super().__init__()
        self.predictor_dim = predictor_dim
        self.num_patches = num_patches
        self.input_proj = nn.Linear(embed_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, predictor_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([
            TransformerBlock(predictor_dim, num_heads, 4.0) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(predictor_dim, eps=1e-6)
        self.output_proj = nn.Linear(predictor_dim, embed_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, context_tokens, context_indices, target_indices):
        B = context_tokens.shape[0]
        ctx = self.input_proj(context_tokens)
        N_tgt = target_indices.shape[1]
        mask_tokens = self.mask_token.expand(B, N_tgt, -1)

        ctx_pos = self.pos_embed.expand(B, -1, -1).gather(
            1, context_indices.unsqueeze(-1).expand(-1, -1, self.predictor_dim))
        tgt_pos = self.pos_embed.expand(B, -1, -1).gather(
            1, target_indices.unsqueeze(-1).expand(-1, -1, self.predictor_dim))

        full_seq = torch.cat([ctx + ctx_pos, mask_tokens + tgt_pos], dim=1)
        for blk in self.blocks:
            full_seq = blk(full_seq)
        return self.output_proj(self.norm(full_seq[:, -N_tgt:, :]))


# ===================================================================
# Modality Stem (inline — avoids import issues)
# ===================================================================

class ModalityStem(nn.Module):
    """Conv2D patchifier + positional + modality embeddings."""

    def __init__(self, in_channels, embed_dim=768, patch_size=16,
                 img_size=128, modality_id=0, num_modalities=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.modality_id = modality_id
        self.num_patches = (img_size // patch_size) ** 2

        mid_dim = max(embed_dim // 4, in_channels * 4)
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, mid_dim, kernel_size=patch_size // 2,
                      stride=patch_size // 2, padding=0),
            nn.BatchNorm2d(mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, embed_dim, kernel_size=2, stride=2, padding=0),
            nn.BatchNorm2d(embed_dim),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.modality_embed = nn.Embedding(num_modalities, embed_dim)
        nn.init.trunc_normal_(self.modality_embed.weight, std=0.02)

        for m in self.proj.modules():
            if isinstance(m, nn.Conv2d):
                fan_in = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
                nn.init.trunc_normal_(m.weight, std=math.sqrt(2.0 / fan_in))
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        tokens = self.proj(x).flatten(2).transpose(1, 2)
        N = tokens.shape[1]
        if N == self.num_patches:
            pos = self.pos_embed
        else:
            h0 = w0 = int(math.sqrt(self.num_patches))
            h1 = w1 = int(math.sqrt(N))
            pos = self.pos_embed.reshape(1, h0, w0, self.embed_dim).permute(0, 3, 1, 2)
            pos = F.interpolate(pos, size=(h1, w1), mode="bicubic", align_corners=False)
            pos = pos.permute(0, 2, 3, 1).reshape(1, N, self.embed_dim)
        mod = self.modality_embed(torch.tensor(self.modality_id, device=x.device))
        return tokens + pos + mod.unsqueeze(0).unsqueeze(0)


# ===================================================================
# Weighted Modality Sampler
# ===================================================================

class WeightedModalitySampler:
    """
    Samples context/target modality pairs with configurable weights.
    
    Why weighted?  In v1, uniform random sampling meant S1 pairs appeared
    only ~25% of the time as context and ~25% as target. Since S1 (SAR) is
    the hardest modality, the encoder never got enough gradient signal from
    it. Upweighting S1 as context forces the backbone to extract useful
    features from SAR data.
    """

    def __init__(self, context_weights=None, target_weights=None):
        self.modalities = ["optical", "s2", "s1", "embedding"]
        # Default: uniform
        self.ctx_w = self._normalize(context_weights or {m: 1.0 for m in self.modalities})
        self.tgt_w = self._normalize(target_weights or {m: 1.0 for m in self.modalities})

    def _normalize(self, w):
        vals = torch.tensor([w.get(m, 1.0) for m in self.modalities])
        return vals / vals.sum()

    def sample(self):
        """Return (context_modality, target_modality) ensuring they differ."""
        ctx_idx = torch.multinomial(self.ctx_w, 1).item()
        # Sample target, excluding context modality
        tgt_w = self.tgt_w.clone()
        tgt_w[ctx_idx] = 0.0
        if tgt_w.sum() == 0:
            tgt_w = torch.ones(len(self.modalities))
            tgt_w[ctx_idx] = 0.0
        tgt_w = tgt_w / tgt_w.sum()
        tgt_idx = torch.multinomial(tgt_w, 1).item()
        return self.modalities[ctx_idx], self.modalities[tgt_idx]


# ===================================================================
# Block Mask Generator
# ===================================================================

class CrossModalMaskGenerator:
    """Multi-block mask generator following I-JEPA."""

    def __init__(self, num_patches=64, num_target_blocks=4,
                 target_aspect_ratio=(0.75, 1.5), target_scale=(0.15, 0.2),
                 min_keep=10):
        self.num_patches = num_patches
        self.num_target_blocks = num_target_blocks
        self.target_aspect_ratio = target_aspect_ratio
        self.target_scale = target_scale
        self.min_keep = min_keep
        self.h = self.w = int(math.sqrt(num_patches))

    def _sample_block(self):
        area = torch.empty(1).uniform_(*self.target_scale).item()
        aspect = torch.empty(1).uniform_(*self.target_aspect_ratio).item()
        bh = min(self.h, max(1, int(round(math.sqrt(area * self.num_patches * aspect)))))
        bw = min(self.w, max(1, int(round(math.sqrt(area * self.num_patches / aspect)))))
        top = torch.randint(0, self.h - bh + 1, (1,)).item()
        left = torch.randint(0, self.w - bw + 1, (1,)).item()
        mask = torch.zeros(self.h, self.w, dtype=torch.bool)
        mask[top:top+bh, left:left+bw] = True
        return mask.flatten()

    def __call__(self, batch_size, device=None):
        all_ctx, all_tgt = [], []
        for _ in range(batch_size):
            target_mask = torch.zeros(self.num_patches, dtype=torch.bool)
            for _ in range(self.num_target_blocks):
                target_mask = target_mask | self._sample_block()
            if target_mask.sum() > self.num_patches - self.min_keep:
                masked_idx = target_mask.nonzero(as_tuple=True)[0]
                n_unmask = target_mask.sum().item() - (self.num_patches - self.min_keep)
                unmask = masked_idx[torch.randperm(len(masked_idx))[:n_unmask]]
                target_mask[unmask] = False
            all_ctx.append((~target_mask).nonzero(as_tuple=True)[0])
            all_tgt.append(target_mask.nonzero(as_tuple=True)[0])

        max_ctx = max(c.shape[0] for c in all_ctx)
        max_tgt = max(t.shape[0] for t in all_tgt)
        ctx_pad = torch.zeros(batch_size, max_ctx, dtype=torch.long)
        tgt_pad = torch.zeros(batch_size, max_tgt, dtype=torch.long)
        for b in range(batch_size):
            nc, nt = all_ctx[b].shape[0], all_tgt[b].shape[0]
            ctx_pad[b, :nc] = all_ctx[b]
            tgt_pad[b, :nt] = all_tgt[b]
            if nc < max_ctx: ctx_pad[b, nc:] = all_ctx[b][-1]
            if nt < max_tgt: tgt_pad[b, nt:] = all_tgt[b][-1]

        if device:
            ctx_pad = ctx_pad.to(device)
            tgt_pad = tgt_pad.to(device)
        return ctx_pad, tgt_pad


# ===================================================================
# VICReg-Style Loss for I-JEPA
# ===================================================================

class IJEPALoss(nn.Module):
    """
    Multi-component loss for cross-modal I-JEPA.

    Components:
        1. Smooth L1 (reconstruction): Primary I-JEPA objective
        2. Cosine similarity: Enforces directional alignment
        3. Variance regularizer (VICReg): Prevents feature collapse
        4. Covariance regularizer (VICReg): Decorrelates feature dimensions

    Why VICReg additions?
        Standard I-JEPA with just SmoothL1 can suffer from the 
        uniformity-alignment tradeoff: the model learns to align cross-modal
        representations (good cosine sim) but at the cost of collapsing the
        representation space (low effective rank, declining silhouette score).
        VICReg regularizers explicitly maintain feature diversity.
    """

    def __init__(self, smooth_l1_weight=1.0, cosine_weight=2.0,
                 variance_weight=0.5, covariance_weight=0.1):
        super().__init__()
        self.w_l1 = smooth_l1_weight
        self.w_cos = cosine_weight
        self.w_var = variance_weight
        self.w_cov = covariance_weight

    def _variance_loss(self, z):
        """
        VICReg variance: force std(z) along batch dimension to be >= 1.
        This prevents all representations from collapsing to a single point.
        """
        # z: (B*N, D) or (B, N, D)
        if z.dim() == 3:
            z = z.reshape(-1, z.shape[-1])
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        return F.relu(1.0 - std).mean()

    def _covariance_loss(self, z):
        """
        VICReg covariance: decorrelate feature dimensions.
        Prevents redundant features (all dimensions encoding same info).
        """
        if z.dim() == 3:
            z = z.reshape(-1, z.shape[-1])
        B, D = z.shape
        z = z - z.mean(dim=0)
        cov = (z.T @ z) / max(B - 1, 1)
        # Off-diagonal elements should be zero
        off_diag = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        return off_diag / D

    def forward(self, predictions, targets):
        """
        Args:
            predictions: (B, N_tgt, D) from predictor
            targets:     (B, N_tgt, D) from EMA target encoder (detached)
        """
        # 1. Smooth L1 (primary)
        l1_loss = F.smooth_l1_loss(predictions, targets)

        # 2. Cosine similarity
        pred_norm = F.normalize(predictions, dim=-1)
        tgt_norm = F.normalize(targets, dim=-1)
        cos_sim = (pred_norm * tgt_norm).sum(dim=-1).mean()
        cos_loss = 1.0 - cos_sim

        # 3. Variance regularizer (on predictions only — targets are EMA, already stable)
        var_loss = self._variance_loss(predictions)

        # 4. Covariance regularizer
        cov_loss = self._covariance_loss(predictions)

        # Total
        total = (self.w_l1 * l1_loss +
                 self.w_cos * cos_loss +
                 self.w_var * var_loss +
                 self.w_cov * cov_loss)

        metrics = {
            "loss": total.item(),
            "l1": l1_loss.item(),
            "cos_sim": cos_sim.item(),
            "cos_loss": cos_loss.item(),
            "var_loss": var_loss.item(),
            "cov_loss": cov_loss.item(),
        }
        return total, metrics


# ===================================================================
# Full Cross-Modal I-JEPA
# ===================================================================

class CrossModalIJEPA(nn.Module):
    """
    Complete Cross-Modal I-JEPA v2 with VICReg regularization.
    """

    def __init__(self, embed_dim=768, encoder_depth=12, encoder_heads=12,
                 predictor_dim=384, predictor_depth=6, predictor_heads=6,
                 patch_size=16, img_size=128, ema_momentum=0.996,
                 use_grad_checkpoint=True,
                 # Band counts (configurable from YAML)
                 optical_channels=3, s2_channels=12,
                 s1_channels=2, embedding_channels=64,
                 # Mask config
                 num_target_blocks=4, target_scale=(0.15, 0.2),
                 target_aspect_ratio=(0.75, 1.5), min_keep=10,
                 # Modality sampling weights
                 context_weights=None, target_weights=None,
                 # Loss weights
                 smooth_l1_weight=1.0, cosine_weight=2.0,
                 variance_weight=0.5, covariance_weight=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.img_size = img_size
        self.num_patches = (img_size // patch_size) ** 2
        self.ema_momentum = ema_momentum

        # --- Stems (configurable band counts) ---
        self.stems = nn.ModuleDict({
            "optical": ModalityStem(optical_channels, embed_dim, patch_size, img_size, 0),
            "s2":      ModalityStem(s2_channels, embed_dim, patch_size, img_size, 1),
            "s1":      ModalityStem(s1_channels, embed_dim, patch_size, img_size, 2),
            "embedding": ModalityStem(embedding_channels, embed_dim, patch_size, img_size, 3),
        })

        # --- Context Encoder ---
        self.context_encoder = ContextEncoder(
            embed_dim, encoder_depth, encoder_heads,
            use_grad_checkpoint=use_grad_checkpoint)

        # --- Target Encoder (EMA) ---
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        # --- Predictor ---
        self.predictor = Predictor(
            embed_dim, predictor_dim, predictor_depth,
            predictor_heads, self.num_patches)

        # --- Mask Generator ---
        self.mask_generator = CrossModalMaskGenerator(
            self.num_patches, num_target_blocks, target_aspect_ratio,
            target_scale, min_keep)

        # --- Modality Sampler ---
        self.modality_sampler = WeightedModalitySampler(
            context_weights, target_weights)

        # --- Loss ---
        self.loss_fn = IJEPALoss(
            smooth_l1_weight, cosine_weight, variance_weight, covariance_weight)

        # --- Target normalization ---
        self.target_norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.target_norm.weight.requires_grad = False
        self.target_norm.bias.requires_grad = False

    @torch.no_grad()
    def update_target_encoder(self, momentum=None):
        m = momentum if momentum is not None else self.ema_momentum
        for p_ctx, p_tgt in zip(self.context_encoder.parameters(),
                                 self.target_encoder.parameters()):
            p_tgt.data.mul_(m).add_((1.0 - m) * p_ctx.detach().data)

    def _get_tokens(self, name, optical, s2, s1, embedding):
        data = {"optical": optical, "s2": s2, "s1": s1, "embedding": embedding}
        return self.stems[name](data[name])

    def forward(self, optical, s2, s1, embedding,
                context_modality=None, target_modality=None):
        B = optical.shape[0]
        device = optical.device

        # 1. Sample modality pair
        if context_modality is None or target_modality is None:
            ctx_mod, tgt_mod = self.modality_sampler.sample()
        else:
            ctx_mod, tgt_mod = context_modality, target_modality

        # 2. Generate masks
        ctx_indices, tgt_indices = self.mask_generator(B, device)

        # 3. Get tokens
        ctx_tokens_full = self._get_tokens(ctx_mod, optical, s2, s1, embedding)
        tgt_tokens_full = self._get_tokens(tgt_mod, optical, s2, s1, embedding)

        # 4. Target encoder (no grad)
        with torch.no_grad():
            target_repr = self.target_norm(self.target_encoder(tgt_tokens_full))
            target_at_mask = target_repr.gather(
                1, tgt_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim))

        # 5. Context encoder (only visible patches)
        ctx_subset = ctx_tokens_full.gather(
            1, ctx_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim))
        ctx_encoded = self.context_encoder(ctx_subset)

        # 6. Predictor
        predictions = self.predictor(ctx_encoded, ctx_indices, tgt_indices)

        # 7. Loss (multi-component)
        loss, metrics = self.loss_fn(predictions, target_at_mask)
        metrics["ctx_mod"] = ctx_mod
        metrics["tgt_mod"] = tgt_mod

        return {"loss": loss, "predictions": predictions, "targets": target_at_mask,
                "context_modality": ctx_mod, "target_modality": tgt_mod,
                "context_tokens": ctx_encoded,
                "l1": metrics["l1"], "cos_sim": metrics["cos_sim"],
                "cos_loss": metrics["cos_loss"], "var_loss": metrics["var_loss"],
                "cov_loss": metrics["cov_loss"],
                "ctx_mod": ctx_mod, "tgt_mod": tgt_mod}

    def encode(self, modality_name, data):
        tokens = self.stems[modality_name](data)
        return self.context_encoder(tokens)

    @torch.no_grad()
    def encode_ema(self, modality_name, data):
        tokens = self.stems[modality_name](data)
        return self.target_encoder(tokens)


# ===================================================================
# Builder
# ===================================================================

def build_crossmodal_ijepa(cfg) -> CrossModalIJEPA:
    """Build model from config dict (parsed from YAML)."""
    mcfg = cfg["model"]
    mask_cfg = cfg.get("mask", {})
    loss_cfg = cfg.get("loss", {})

    model = CrossModalIJEPA(
        embed_dim=mcfg.get("embed_dim", 768),
        encoder_depth=mcfg.get("encoder_depth", 12),
        encoder_heads=mcfg.get("encoder_heads", 12),
        predictor_dim=mcfg.get("predictor_dim", 384),
        predictor_depth=mcfg.get("predictor_depth", 6),
        predictor_heads=mcfg.get("predictor_heads", 6),
        patch_size=mcfg.get("patch_size", 16),
        img_size=cfg["data"].get("img_size", 128),
        ema_momentum=cfg.get("ema", {}).get("start", 0.996),
        use_grad_checkpoint=True,
        optical_channels=mcfg.get("optical_channels", 3),
        s2_channels=mcfg.get("s2_channels", 12),
        s1_channels=mcfg.get("s1_channels", 2),
        embedding_channels=mcfg.get("embedding_channels", 64),
        num_target_blocks=mask_cfg.get("num_target_blocks", 4),
        target_scale=tuple(mask_cfg.get("target_scale", [0.15, 0.2])),
        target_aspect_ratio=tuple(mask_cfg.get("target_aspect_ratio", [0.75, 1.5])),
        min_keep=mask_cfg.get("min_keep", 10),
        context_weights=mask_cfg.get("context_weights"),
        target_weights=mask_cfg.get("target_weights"),
        smooth_l1_weight=loss_cfg.get("smooth_l1_weight", 1.0),
        cosine_weight=loss_cfg.get("cosine_weight", 2.0),
        variance_weight=loss_cfg.get("variance_weight", 0.5),
        covariance_weight=loss_cfg.get("covariance_weight", 0.1),
    )

    # Load pretrained
    pretrained = mcfg.get("pretrained")
    if pretrained:
        print(f"[IJEPA] Loading pretrained from {pretrained}")
        sd = torch.load(pretrained, map_location="cpu", weights_only=True)
        if "context_encoder" in sd:
            model.context_encoder.load_pretrained(sd["context_encoder"])
        elif "encoder" in sd:
            model.context_encoder.load_pretrained(sd["encoder"])
        else:
            model.context_encoder.load_pretrained(sd)
        model.target_encoder = copy.deepcopy(model.context_encoder)
        for p in model.target_encoder.parameters():
            p.requires_grad = False

    return model