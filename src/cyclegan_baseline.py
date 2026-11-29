#!/usr/bin/env python
# ============================================================================
# cyclegan_baseline.py — Standalone CycleGAN baseline for cross-modal translation.
#
# CycleGAN is inherently BIDIRECTIONAL: one trained model covers A->B AND B->A.
# So 3 models cover all 6 directions:
#     optical<->s1,  optical<->s2,  s1<->s2
#
# Uses the project's CrossModalGeoDataset (data.py) and compute_all_metrics
# (metrics.py) for an apples-to-apples comparison with AURA and Pix2Pix.
#
# Architecture (standard CycleGAN):
#   - 2 ResNet generators  G_AB (A->B), G_BA (B->A)
#   - 2 PatchGAN discriminators D_A, D_B
#   - losses: LSGAN adversarial + cycle-consistency (L1) + identity (L1)
#
# Usage:
#   python cyclegan_baseline.py --pair optical:s1 --epochs 40
#   python cyclegan_baseline.py --all --epochs 40      # loops the 3 pairs
# ============================================================================

import os
import json
import argparse
import itertools
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from data.data import CrossModalGeoDataset, crossmodal_collate_fn
from metrics import compute_all_metrics

MOD_SLOT = {"optical": 0, "s2": 1, "s1": 2}
# The 3 bidirectional pairs that cover all 6 directions.
PAIRS = [("optical", "s1"), ("optical", "s2"), ("s1", "s2")]


# ---------------------------------------------------------------------------
# ResNet generator (standard CycleGAN, 6 residual blocks for 128x128)
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c),
        )

    def forward(self, x):
        return x + self.block(x)


class ResnetG(nn.Module):
    def __init__(self, in_c, out_c, n_res=6, ngf=64):
        super().__init__()
        layers = [nn.ReflectionPad2d(3), nn.Conv2d(in_c, ngf, 7),
                  nn.InstanceNorm2d(ngf), nn.ReLU(inplace=True)]
        # downsample x2
        c = ngf
        for _ in range(2):
            layers += [nn.Conv2d(c, c*2, 3, 2, 1), nn.InstanceNorm2d(c*2),
                       nn.ReLU(inplace=True)]
            c *= 2
        # residual blocks
        layers += [ResBlock(c) for _ in range(n_res)]
        # upsample x2
        for _ in range(2):
            layers += [nn.ConvTranspose2d(c, c//2, 3, 2, 1, output_padding=1),
                       nn.InstanceNorm2d(c//2), nn.ReLU(inplace=True)]
            c //= 2
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, out_c, 7), nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class PatchD(nn.Module):
    """70x70 PatchGAN discriminator."""
    def __init__(self, in_c, ndf=64):
        super().__init__()
        def blk(i, o, s=2, norm=True):
            l = [nn.Conv2d(i, o, 4, s, 1)]
            if norm: l.append(nn.InstanceNorm2d(o))
            l.append(nn.LeakyReLU(0.2, inplace=True))
            return l
        self.model = nn.Sequential(
            *blk(in_c, ndf, norm=False),
            *blk(ndf, ndf*2), *blk(ndf*2, ndf*4),
            *blk(ndf*4, ndf*8, s=1),
            nn.Conv2d(ndf*8, 1, 4, 1, 1),
        )

    def forward(self, x):
        return self.model(x)


# ---------------------------------------------------------------------------
# Helpers (shared with Pix2Pix logic)
# ---------------------------------------------------------------------------
def to_tanh_range(x):
    B = x.shape[0]
    flat = x.view(B, -1)
    mn = flat.min(1)[0].view(B, 1, 1, 1)
    mx = flat.max(1)[0].view(B, 1, 1, 1)
    return 2 * (x - mn) / (mx - mn + 1e-6) - 1


# --- thermal control -------------------------------------------------------
_NVML = {"h": None}

def _gpu_temp():
    """Return current GPU temperature (C), or None if unavailable."""
    try:
        import pynvml
        if _NVML["h"] is None:
            pynvml.nvmlInit()
            _NVML["h"] = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetTemperature(_NVML["h"], pynvml.NVML_TEMPERATURE_GPU)
    except Exception:
        return None

def _thermal_wait(max_temp, floor_temp, poll=2.0, max_wait=120.0):
    """If GPU is at/above max_temp, sleep until it cools to floor_temp
    (or until max_wait seconds elapse)."""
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



def get_mod(batch, mod, device):
    return to_tanh_range(batch[MOD_SLOT[mod]].float().to(device))


# ---------------------------------------------------------------------------
# Train one bidirectional pair, evaluate BOTH directions
# ---------------------------------------------------------------------------
def run_pair(modA, modB, args, device):
    print(f"\n=== CycleGAN {modA} <-> {modB} ===")

    ds = CrossModalGeoDataset(root_dir=args.root, patch_size=128)
    n_val = max(1, int(len(ds) * 0.1))
    tr, va = random_split(ds, [len(ds) - n_val, n_val],
                          generator=torch.Generator().manual_seed(42))
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=2,
                    collate_fn=crossmodal_collate_fn, drop_last=True)
    vl = DataLoader(va, batch_size=args.batch_size, shuffle=False, num_workers=2,
                    collate_fn=crossmodal_collate_fn)

    # channel counts from one batch
    b0 = next(iter(tl))
    cA = get_mod(b0, modA, device).shape[1]
    cB = get_mod(b0, modB, device).shape[1]
    print(f"channels: {modA}={cA}, {modB}={cB}")

    G_AB = ResnetG(cA, cB).to(device)   # A -> B
    G_BA = ResnetG(cB, cA).to(device)   # B -> A
    D_A = PatchD(cA).to(device)
    D_B = PatchD(cB).to(device)

    optG = torch.optim.Adam(itertools.chain(G_AB.parameters(), G_BA.parameters()),
                            lr=2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam(itertools.chain(D_A.parameters(), D_B.parameters()),
                            lr=2e-4, betas=(0.5, 0.999))
    gan = nn.MSELoss(); l1 = nn.L1Loss()
    lam_cyc, lam_id = args.lambda_cyc, args.lambda_id

    for ep in range(args.epochs):
        G_AB.train(); G_BA.train(); D_A.train(); D_B.train()
        for i, batch in enumerate(tl):
            real_A = get_mod(batch, modA, device)
            real_B = get_mod(batch, modB, device)

            # ---- Generators ----
            optG.zero_grad()
            fake_B = G_AB(real_A); fake_A = G_BA(real_B)
            # adversarial
            valid_B = torch.ones_like(D_B(fake_B))
            valid_A = torch.ones_like(D_A(fake_A))
            loss_gan = gan(D_B(fake_B), valid_B) + gan(D_A(fake_A), valid_A)
            # cycle
            rec_A = G_BA(fake_B); rec_B = G_AB(fake_A)
            loss_cyc = l1(rec_A, real_A) + l1(rec_B, real_B)
            # identity (only if channel counts match the target generator input)
            loss_id = torch.tensor(0.0, device=device)
            if cA == cB:
                loss_id = l1(G_BA(real_A), real_A) + l1(G_AB(real_B), real_B)
            loss_G = loss_gan + lam_cyc * loss_cyc + lam_id * loss_id
            loss_G.backward(); optG.step()

            # ---- Discriminators ----
            optD.zero_grad()
            loss_D_A = 0.5 * (gan(D_A(real_A), torch.ones_like(D_A(real_A))) +
                              gan(D_A(fake_A.detach()), torch.zeros_like(D_A(fake_A.detach()))))
            loss_D_B = 0.5 * (gan(D_B(real_B), torch.ones_like(D_B(real_B))) +
                              gan(D_B(fake_B.detach()), torch.zeros_like(D_B(fake_B.detach()))))
            (loss_D_A + loss_D_B).backward(); optD.step()

            if i % args.log_freq == 0:
                print(f"[{modA}<->{modB}] ep{ep+1}/{args.epochs} it{i}/{len(tl)} "
                      f"G={loss_G.item():.3f} cyc={loss_cyc.item():.3f} "
                      f"D={(loss_D_A+loss_D_B).item():.3f}")

            # ---- thermal throttle (keep GPU <= max_temp) ----
            if args.max_temp > 0 and i % args.temp_check == 0:
                _thermal_wait(args.max_temp, args.temp_floor)
        if args.cool_secs > 0:
            import time; time.sleep(args.cool_secs)

    # ---- Evaluate BOTH directions ----
    G_AB.eval(); G_BA.eval()
    results = {}
    for (src, tgt, G) in [(modA, modB, G_AB), (modB, modA, G_BA)]:
        agg, n = {}, 0
        with torch.no_grad():
            for batch in vl:
                real_src = get_mod(batch, src, device)
                real_tgt = get_mod(batch, tgt, device)
                fake = G(real_src)
                m = compute_all_metrics(fake, real_tgt, device=device, use_lpips=args.lpips)
                bs = real_src.shape[0]
                for k, v in m.items(): agg[k] = agg.get(k, 0.0) + v * bs
                n += bs
        metrics = {k: v / max(n, 1) for k, v in agg.items()}
        results[f"{src}->{tgt}"] = metrics
        print(f"[{src}->{tgt}] VAL: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        _append_metrics(src, tgt, metrics, args.out_json)

    torch.save({"G_AB": G_AB.state_dict(), "G_BA": G_BA.state_dict(),
                "pair": [modA, modB], "metrics": results},
               f"cyclegan_{modA}_{modB}.pth")
    return results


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
    ap.add_argument("--pair", default=None, help="e.g. optical:s1")
    ap.add_argument("--all", action="store_true", help="run all 3 bidirectional pairs")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lambda_cyc", type=float, default=10.0)
    ap.add_argument("--lambda_id", type=float, default=5.0)
    ap.add_argument("--lpips", action="store_true")
    ap.add_argument("--log_freq", type=int, default=50)
    ap.add_argument("--cool_secs", type=int, default=0)
    ap.add_argument("--max_temp", type=int, default=67,
                    help="pause training when GPU reaches this temp (C); 0=off")
    ap.add_argument("--temp_floor", type=int, default=60,
                    help="resume once GPU cools to this temp (C)")
    ap.add_argument("--temp_check", type=int, default=10,
                    help="check temperature every N iterations")
    ap.add_argument("--out_json", default="cyclegan_metrics.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    if args.all:
        pairs = PAIRS
    elif args.pair:
        a, b = args.pair.split(":")
        pairs = [(a, b)]
    else:
        raise SystemExit("specify --pair A:B  or  --all")

    for a, b in pairs:
        run_pair(a, b, args, device)


if __name__ == "__main__":
    main()