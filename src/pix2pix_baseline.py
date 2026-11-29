#!/usr/bin/env python
# ============================================================================
# pix2pix_baseline.py — Standalone Pix2Pix baseline for cross-modal translation.
#
# Trains ONE Pix2Pix model per direction (6 total), using the project's own
# CrossModalGeoDataset (data.py) and compute_all_metrics (metrics.py) so the
# comparison against AURA is apples-to-apples.
#
# Pix2Pix = U-Net generator + PatchGAN discriminator + (cGAN + lambda*L1).
# Channel counts are read dynamically from the data (optical=3, s2=13, s1=2).
#
# Usage:
#   python pix2pix_baseline.py --direction s1:optical --epochs 40
#   python pix2pix_baseline.py --all --epochs 40         # loops all 6 directions
#
# Outputs per direction:
#   - checkpoint  pix2pix_<src>_<tgt>.pth
#   - metrics     printed + appended to pix2pix_metrics.json
# ============================================================================

import os
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# Project modules (must be run from src/)
from data.data import CrossModalGeoDataset, crossmodal_collate_fn
from metrics import compute_all_metrics

# Modality index in the dataset tuple (optical, s2, s1, embedding, meta)
MOD_SLOT = {"optical": 0, "s2": 1, "s1": 2}
DIRECTIONS = [
    ("optical", "s1"), ("optical", "s2"),
    ("s1", "optical"), ("s1", "s2"),
    ("s2", "optical"), ("s2", "s1"),
]


# ---------------------------------------------------------------------------
# Pix2Pix U-Net generator (standard 8-down / 8-up, dynamic in/out channels)
# ---------------------------------------------------------------------------
class UNetDown(nn.Module):
    def __init__(self, in_c, out_c, normalize=True, dropout=0.0):
        super().__init__()
        layers = [nn.Conv2d(in_c, out_c, 4, 2, 1, bias=False)]
        if normalize:
            layers.append(nn.InstanceNorm2d(out_c))
        layers.append(nn.LeakyReLU(0.2))
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class UNetUp(nn.Module):
    def __init__(self, in_c, out_c, dropout=0.0):
        super().__init__()
        layers = [nn.ConvTranspose2d(in_c, out_c, 4, 2, 1, bias=False),
                  nn.InstanceNorm2d(out_c), nn.ReLU(inplace=True)]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = self.model(x)
        return torch.cat([x, skip], 1)


class GeneratorUNet(nn.Module):
    """Standard Pix2Pix U-Net for 128x128 inputs (7 down / 7 up)."""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.d1 = UNetDown(in_c, 64, normalize=False)   # 128->64
        self.d2 = UNetDown(64, 128)                      # 64->32
        self.d3 = UNetDown(128, 256)                     # 32->16
        self.d4 = UNetDown(256, 512, dropout=0.5)        # 16->8
        self.d5 = UNetDown(512, 512, dropout=0.5)        # 8->4
        self.d6 = UNetDown(512, 512, dropout=0.5)        # 4->2
        self.d7 = UNetDown(512, 512, normalize=False, dropout=0.5)  # 2->1

        self.u1 = UNetUp(512, 512, dropout=0.5)
        self.u2 = UNetUp(1024, 512, dropout=0.5)
        self.u3 = UNetUp(1024, 512, dropout=0.5)
        self.u4 = UNetUp(1024, 256)
        self.u5 = UNetUp(512, 128)
        self.u6 = UNetUp(256, 64)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_c, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        d1 = self.d1(x); d2 = self.d2(d1); d3 = self.d3(d2); d4 = self.d4(d3)
        d5 = self.d5(d4); d6 = self.d6(d5); d7 = self.d7(d6)
        u1 = self.u1(d7, d6); u2 = self.u2(u1, d5); u3 = self.u3(u2, d4)
        u4 = self.u4(u3, d3); u5 = self.u5(u4, d2); u6 = self.u6(u5, d1)
        return self.final(u6)


# ---------------------------------------------------------------------------
# PatchGAN discriminator (conditional: sees src + tgt concatenated)
# ---------------------------------------------------------------------------
class Discriminator(nn.Module):
    def __init__(self, in_c_src, in_c_tgt):
        super().__init__()
        def block(i, o, norm=True):
            layers = [nn.Conv2d(i, o, 4, 2, 1)]
            if norm:
                layers.append(nn.InstanceNorm2d(o))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        self.model = nn.Sequential(
            *block(in_c_src + in_c_tgt, 64, norm=False),
            *block(64, 128), *block(128, 256), *block(256, 512),
            nn.Conv2d(512, 1, 4, padding=1),
        )

    def forward(self, src, tgt):
        return self.model(torch.cat([src, tgt], 1))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def to_tanh_range(x):
    """Normalize a modality tensor to [-1,1] per-sample (robust min-max)."""
    B = x.shape[0]
    flat = x.view(B, -1)
    mn = flat.min(1)[0].view(B, 1, 1, 1)
    mx = flat.max(1)[0].view(B, 1, 1, 1)
    return 2 * (x - mn) / (mx - mn + 1e-6) - 1


def get_pair(batch, src_mod, tgt_mod, device):
    src = batch[MOD_SLOT[src_mod]].float().to(device)
    tgt = batch[MOD_SLOT[tgt_mod]].float().to(device)
    return to_tanh_range(src), to_tanh_range(tgt)


# ---------------------------------------------------------------------------
# Train + evaluate one direction
# ---------------------------------------------------------------------------
def run_direction(src_mod, tgt_mod, args, device):
    print(f"\n=== Pix2Pix {src_mod} -> {tgt_mod} ===")

    ds = CrossModalGeoDataset(root_dir=args.root, patch_size=128)
    n_val = max(1, int(len(ds) * 0.1))
    n_tr = len(ds) - n_val
    g = torch.Generator().manual_seed(42)
    tr, va = random_split(ds, [n_tr, n_val], generator=g)
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                    num_workers=2, collate_fn=crossmodal_collate_fn, drop_last=True)
    vl = DataLoader(va, batch_size=args.batch_size, shuffle=False,
                    num_workers=2, collate_fn=crossmodal_collate_fn)

    # Peek one batch to get channel counts.
    b0 = next(iter(tl))
    src0, tgt0 = get_pair(b0, src_mod, tgt_mod, device)
    in_c, out_c = src0.shape[1], tgt0.shape[1]
    print(f"channels: {src_mod}={in_c} -> {tgt_mod}={out_c}")

    G = GeneratorUNet(in_c, out_c).to(device)
    D = Discriminator(in_c, out_c).to(device)
    optG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    gan_loss = nn.MSELoss()      # LSGAN
    l1_loss = nn.L1Loss()
    lam = args.lambda_l1

    for ep in range(args.epochs):
        G.train(); D.train()
        for i, batch in enumerate(tl):
            src, tgt = get_pair(batch, src_mod, tgt_mod, device)

            # ---- Generator ----
            optG.zero_grad()
            fake = G(src)
            pred_fake = D(src, fake)
            valid = torch.ones_like(pred_fake)
            fake_lbl = torch.zeros_like(pred_fake)
            loss_G = gan_loss(pred_fake, valid) + lam * l1_loss(fake, tgt)
            loss_G.backward(); optG.step()

            # ---- Discriminator ----
            optD.zero_grad()
            pred_real = D(src, tgt)
            pred_fake = D(src, fake.detach())
            loss_D = 0.5 * (gan_loss(pred_real, valid) +
                            gan_loss(pred_fake, fake_lbl))
            loss_D.backward(); optD.step()

            if i % args.log_freq == 0:
                temp = ""
                if torch.cuda.is_available():
                    try:
                        import pynvml  # noqa
                        temp = ""
                    except Exception:
                        temp = ""
                print(f"[{src_mod}->{tgt_mod}] ep{ep+1}/{args.epochs} "
                      f"it{i}/{len(tl)} G={loss_G.item():.3f} D={loss_D.item():.3f}")

        # optional thermal courtesy pause
        if args.cool_secs > 0:
            import time; time.sleep(args.cool_secs)

    # ---- Evaluate on val ----
    G.eval()
    agg = {}
    n = 0
    with torch.no_grad():
        for batch in vl:
            src, tgt = get_pair(batch, src_mod, tgt_mod, device)
            fake = G(src)
            # metrics expect [0,1]; compute_all_metrics re-normalizes anyway
            m = compute_all_metrics(fake, tgt, device=device, use_lpips=args.lpips)
            bs = src.shape[0]
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v * bs
            n += bs
    metrics = {k: v / max(n, 1) for k, v in agg.items()}
    print(f"[{src_mod}->{tgt_mod}] VAL metrics: " +
          " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    # save checkpoint + metrics
    ckpt = f"pix2pix_{src_mod}_{tgt_mod}.pth"
    torch.save({"G": G.state_dict(), "D": D.state_dict(),
                "direction": [src_mod, tgt_mod], "metrics": metrics}, ckpt)
    _append_metrics(src_mod, tgt_mod, metrics, args.out_json)
    return metrics


def _append_metrics(src, tgt, metrics, path):
    data = {}
    if os.path.exists(path):
        try: data = json.load(open(path))
        except Exception: data = {}
    data[f"{src}->{tgt}"] = metrics
    json.dump(data, open(path, "w"), indent=2)
    print(f"  metrics -> {path}")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./downloads")
    ap.add_argument("--direction", default=None, help="e.g. s1:optical")
    ap.add_argument("--all", action="store_true", help="run all 6 directions")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lambda_l1", type=float, default=100.0)
    ap.add_argument("--lpips", action="store_true", help="compute LPIPS in eval")
    ap.add_argument("--log_freq", type=int, default=50)
    ap.add_argument("--cool_secs", type=int, default=0, help="pause between epochs (thermal)")
    ap.add_argument("--out_json", default="pix2pix_metrics.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    if args.all:
        dirs = DIRECTIONS
    elif args.direction:
        s, t = args.direction.split(":")
        dirs = [(s, t)]
    else:
        raise SystemExit("specify --direction src:tgt  or  --all")

    all_metrics = {}
    for s, t in dirs:
        all_metrics[f"{s}->{t}"] = run_direction(s, t, args, device)

    print("\n===== SUMMARY =====")
    for d, m in all_metrics.items():
        print(d, {k: round(v, 4) for k, v in m.items()})


if __name__ == "__main__":
    main()