#!/usr/bin/env python
# ============================================================================
# bbdm_baseline.py — Standalone pixel-space BBDM baseline.
#
# Brownian Bridge Diffusion Model (Li et al., CVPR 2023), pixel-space variant,
# trained per-direction (6 models) like Pix2Pix, using the project's
# CrossModalGeoDataset (data.py) and compute_all_metrics (metrics.py).
#
# Brownian bridge (target x0, source y as the bridge endpoint):
#   forward:  x_t = (1 - m_t) x0 + m_t y + sqrt(delta_t) * eps
#             m_t = t/T,   delta_t = 2 s (m_t - m_t^2)   (variance schedule)
#   model:    a time-conditioned U-Net predicts x0 from (x_t, y, t)
#   reverse:  ancestral sampling from y (t=T) back to x0 (t=0)
#
# NOTE: source y and target x0 must share spatial size (they do: 128x128).
# Channel counts differ per modality; the U-Net in/out channels are set
# dynamically (in = C_src + C_tgt for conditioning-by-concat, out = C_tgt).
#
# Usage:
#   python bbdm_baseline.py --direction s1:optical --epochs 40
#   python bbdm_baseline.py --all --epochs 40
# ============================================================================

import os
import json
import math
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from data.data import CrossModalGeoDataset, crossmodal_collate_fn
from metrics import compute_all_metrics

MOD_SLOT = {"optical": 0, "s2": 1, "s1": 2}
DIRECTIONS = [
    ("optical", "s1"), ("optical", "s2"),
    ("s1", "optical"), ("s1", "s2"),
    ("s2", "optical"), ("s2", "s1"),
]


# ---------------------------------------------------------------------------
# Thermal control (shared with cyclegan_baseline)
# ---------------------------------------------------------------------------
_NVML = {"h": None}

def _gpu_temp():
    try:
        import pynvml
        if _NVML["h"] is None:
            pynvml.nvmlInit(); _NVML["h"] = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetTemperature(_NVML["h"], pynvml.NVML_TEMPERATURE_GPU)
    except Exception:
        return None

def _thermal_wait(max_temp, floor_temp, poll=2.0, max_wait=120.0):
    import time
    t = _gpu_temp()
    if t is None or t < max_temp:
        return
    waited = 0.0
    print(f"[thermal] {t}C >= {max_temp}C — pausing to cool to {floor_temp}C...")
    while waited < max_wait:
        time.sleep(poll); waited += poll
        t = _gpu_temp()
        if t is None or t <= floor_temp:
            break
    print(f"[thermal] resumed at {t}C (waited {waited:.0f}s)")


# ---------------------------------------------------------------------------
# Time-conditioned U-Net (small, for 128x128)
# ---------------------------------------------------------------------------
def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class Block(nn.Module):
    def __init__(self, in_c, out_c, t_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_c) if in_c >= 8 else nn.GroupNorm(1, in_c)
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.temb = nn.Linear(t_dim, out_c)
        self.norm2 = nn.GroupNorm(8, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x, t):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(t)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """Predicts x0 from concatenated (x_t, y) plus timestep."""
    def __init__(self, in_c, out_c, base=64, t_dim=256):
        super().__init__()
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(),
                                   nn.Linear(t_dim, t_dim))
        self.t_dim = t_dim
        self.in_conv = nn.Conv2d(in_c, base, 3, padding=1)
        self.d1 = Block(base, base, t_dim)
        self.d2 = Block(base, base*2, t_dim)
        self.d3 = Block(base*2, base*4, t_dim)
        self.pool = nn.AvgPool2d(2)
        self.mid = Block(base*4, base*4, t_dim)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.u3 = Block(base*4 + base*4, base*2, t_dim)
        self.u2 = Block(base*2 + base*2, base, t_dim)
        self.u1 = Block(base + base, base, t_dim)
        self.out_conv = nn.Conv2d(base, out_c, 3, padding=1)

    def forward(self, x_t, y, t):
        temb = self.t_mlp(timestep_embedding(t, self.t_dim))
        x = torch.cat([x_t, y], dim=1)
        h0 = self.in_conv(x)
        h1 = self.d1(h0, temb)
        h2 = self.d2(self.pool(h1), temb)
        h3 = self.d3(self.pool(h2), temb)
        m = self.mid(h3, temb)
        u3 = self.u3(torch.cat([m, h3], 1), temb)
        u2 = self.u2(torch.cat([self.up(u3), h2], 1), temb)
        u1 = self.u1(torch.cat([self.up(u2), h1], 1), temb)
        return self.out_conv(u1)


# ---------------------------------------------------------------------------
# Brownian bridge schedule
# ---------------------------------------------------------------------------
class BrownianBridge:
    def __init__(self, T=1000, max_var=1.0, device="cuda"):
        self.T = T
        t = torch.arange(1, T + 1, device=device).float() / T   # m_t = t/T
        self.m = t
        # variance peaks at t=T/2: delta_t = 2*max_var*(m - m^2)
        self.delta = 2 * max_var * (self.m - self.m ** 2)
        self.delta = self.delta.clamp(min=1e-6)

    def q_sample(self, x0, y, t_idx, eps):
        m = self.m[t_idx].view(-1, 1, 1, 1)
        d = self.delta[t_idx].view(-1, 1, 1, 1)
        return (1 - m) * x0 + m * y + torch.sqrt(d) * eps


def to_tanh_range(x):
    B = x.shape[0]
    flat = x.view(B, -1)
    mn = flat.min(1)[0].view(B, 1, 1, 1)
    mx = flat.max(1)[0].view(B, 1, 1, 1)
    return 2 * (x - mn) / (mx - mn + 1e-6) - 1


def get_pair(batch, src, tgt, device):
    s = to_tanh_range(batch[MOD_SLOT[src]].float().to(device))
    t = to_tanh_range(batch[MOD_SLOT[tgt]].float().to(device))
    return s, t


# ---------------------------------------------------------------------------
# Train + evaluate one direction
# ---------------------------------------------------------------------------
def run_direction(src, tgt, args, device):
    print(f"\n=== BBDM {src} -> {tgt} ===")
    ds = CrossModalGeoDataset(root_dir=args.root, patch_size=128)
    n_val = max(1, int(len(ds) * 0.1))
    tr, va = random_split(ds, [len(ds) - n_val, n_val],
                          generator=torch.Generator().manual_seed(42))
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=2,
                    collate_fn=crossmodal_collate_fn, drop_last=True)
    vl = DataLoader(va, batch_size=args.batch_size, shuffle=False, num_workers=2,
                    collate_fn=crossmodal_collate_fn)

    b0 = next(iter(tl))
    s0, t0 = get_pair(b0, src, tgt, device)
    c_src, c_tgt = s0.shape[1], t0.shape[1]
    print(f"channels: {src}={c_src} -> {tgt}={c_tgt}")

    # y and x0 may differ in channels; if source has fewer/more channels than
    # target, project y to c_tgt so the bridge endpoints share shape.
    y_proj = nn.Conv2d(c_src, c_tgt, 1).to(device) if c_src != c_tgt else nn.Identity().to(device)

    net = UNet(in_c=c_tgt * 2, out_c=c_tgt).to(device)   # (x_t || y_proj)
    bb = BrownianBridge(T=args.timesteps, device=device)
    params = list(net.parameters()) + list(y_proj.parameters()) if c_src != c_tgt else net.parameters()
    opt = torch.optim.Adam(params, lr=2e-4)

    for ep in range(args.epochs):
        net.train()
        for i, batch in enumerate(tl):
            src_img, x0 = get_pair(batch, src, tgt, device)
            y = y_proj(src_img)                       # bridge endpoint (c_tgt)
            B = x0.shape[0]
            t_idx = torch.randint(0, bb.T, (B,), device=device)
            eps = torch.randn_like(x0)
            x_t = bb.q_sample(x0, y, t_idx, eps)
            pred_x0 = net(x_t, y, t_idx.float())
            loss = F.l1_loss(pred_x0, x0)             # x0-prediction objective
            opt.zero_grad(); loss.backward(); opt.step()

            if i % args.log_freq == 0:
                print(f"[{src}->{tgt}] ep{ep+1}/{args.epochs} it{i}/{len(tl)} "
                      f"loss={loss.item():.4f}")
            if args.max_temp > 0 and i % args.temp_check == 0:
                _thermal_wait(args.max_temp, args.temp_floor)
        if args.cool_secs > 0:
            import time; time.sleep(args.cool_secs)

    # ---- sampling (reverse) + eval ----
    net.eval()
    agg, n = {}, 0

    @torch.no_grad()
    def sample(y, steps=args.sample_steps):
        # start at bridge endpoint (t=T => x_T = y), walk back to x0
        x = y.clone()
        idxs = torch.linspace(bb.T - 1, 0, steps, device=device).long()
        for j, ti in enumerate(idxs):
            tvec = torch.full((y.shape[0],), int(ti), device=device)
            pred_x0 = net(x, y, tvec.float())
            if j < len(idxs) - 1:
                tnext = idxs[j + 1]
                m_n = bb.m[tnext]; d_n = bb.delta[tnext]
                x = (1 - m_n) * pred_x0 + m_n * y + torch.sqrt(d_n) * torch.randn_like(x)
            else:
                x = pred_x0
        return x

    with torch.no_grad():
        for batch in vl:
            src_img, x0 = get_pair(batch, src, tgt, device)
            y = y_proj(src_img)
            pred = sample(y)
            m = compute_all_metrics(pred, x0, device=device, use_lpips=args.lpips)
            bs = x0.shape[0]
            for k, v in m.items(): agg[k] = agg.get(k, 0.0) + v * bs
            n += bs
            if args.max_temp > 0:
                _thermal_wait(args.max_temp, args.temp_floor)
    metrics = {k: v / max(n, 1) for k, v in agg.items()}
    print(f"[{src}->{tgt}] VAL: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    torch.save({"net": net.state_dict(), "direction": [src, tgt],
                "metrics": metrics}, f"bbdm_{src}_{tgt}.pth")
    _append_metrics(src, tgt, metrics, args.out_json)
    return metrics


def _append_metrics(src, tgt, metrics, path):
    data = {}
    if os.path.exists(path):
        try: data = json.load(open(path))
        except Exception: data = {}
    data[f"{src}->{tgt}"] = metrics
    json.dump(data, open(path, "w"), indent=2)
    print(f"  metrics -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./downloads")
    ap.add_argument("--direction", default=None, help="e.g. s1:optical")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--sample_steps", type=int, default=50)
    ap.add_argument("--lpips", action="store_true")
    ap.add_argument("--log_freq", type=int, default=50)
    ap.add_argument("--cool_secs", type=int, default=0)
    ap.add_argument("--max_temp", type=int, default=67)
    ap.add_argument("--temp_floor", type=int, default=60)
    ap.add_argument("--temp_check", type=int, default=10)
    ap.add_argument("--out_json", default="bbdm_metrics.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    if args.all:
        dirs = DIRECTIONS
    elif args.direction:
        s, t = args.direction.split(":"); dirs = [(s, t)]
    else:
        raise SystemExit("specify --direction src:tgt  or  --all")

    for s, t in dirs:
        run_direction(s, t, args, device)


if __name__ == "__main__":
    main()