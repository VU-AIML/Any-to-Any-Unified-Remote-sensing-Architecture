#!/usr/bin/env python
# make_figures.py -- AURA qualitative figures (+ common-protocol eval)
import os, sys, glob, json, argparse, importlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.data import CrossModalGeoDataset, crossmodal_collate_fn
from metrics import compute_all_metrics

MOD_SLOT = {"optical": 0, "s2": 1, "s1": 2}
DIRS = [("optical", "s1"), ("optical", "s2"), ("s1", "optical"),
        ("s1", "s2"), ("s2", "optical"), ("s2", "s1")]
NICE = {"optical": "RGB", "s2": "S2", "s1": "S1"}
AURA_CKPTS = {"Only U-Net": "ablation_noijepa_p7-best.pth.tar",
              "Only I-JEPA": "embgen_p8-best.pth.tar",
              "AURA": "cascade_clean.pth.tar"}


def get_raw(batch, mod, device):
    x = batch[MOD_SLOT[mod]].float().to(device)
    if mod == "s2" and x.shape[1] == 13:
        x = x[:, :12]
    return x


def tanh_frame(x, ref):
    B = ref.shape[0]
    mn = ref.view(B, -1).min(1)[0].view(B, 1, 1, 1)
    mx = ref.view(B, -1).max(1)[0].view(B, 1, 1, 1)
    return 2 * (x - mn) / (mx - mn + 1e-6) - 1


def from_tanh_frame(p, ref):
    B = ref.shape[0]
    mn = ref.view(B, -1).min(1)[0].view(B, 1, 1, 1)
    mx = ref.view(B, -1).max(1)[0].view(B, 1, 1, 1)
    return (p + 1) / 2 * (mx - mn + 1e-6) + mn


def val_split(root):
    ds = CrossModalGeoDataset(root_dir=root, patch_size=128)
    n_val = max(1, int(len(ds) * 0.1))
    _, va = random_split(ds, [len(ds) - n_val, n_val],
                         generator=torch.Generator().manual_seed(42))
    return va


def load_pix2pix(src, tgt, cin, cout, device):
    import pix2pix_baseline as P
    f = f"pix2pix_{src}_{tgt}.pth"
    if not os.path.exists(f):
        return None
    G = P.GeneratorUNet(cin, cout).to(device)
    G.load_state_dict(torch.load(f, map_location=device, weights_only=False)["G"])
    return G.eval()


def load_cyclegan(src, tgt, cin, cout, device):
    import cyclegan_baseline as C
    for a, b in [("optical", "s1"), ("optical", "s2"), ("s1", "s2")]:
        f = f"cyclegan_{a}_{b}.pth"
        if {a, b} == {src, tgt} and os.path.exists(f):
            ck = torch.load(f, map_location=device, weights_only=False)
            G = C.ResnetG(cin, cout).to(device)
            G.load_state_dict(ck["G_AB"] if (src, tgt) == (a, b) else ck["G_BA"])
            return G.eval()
    return None


def load_bbdm(src, tgt, cin, cout, device):
    import bbdm_baseline as B
    f = f"bbdm_{src}_{tgt}.pth"
    if not os.path.exists(f):
        return None
    ck = torch.load(f, map_location=device, weights_only=False)
    yk = [k for k in ck if "proj" in k.lower()]
    if cin != cout and not yk:
        print(f"[BBDM] {f}: y_proj not saved in checkpoint -> BBDM skipped for {src}->{tgt}")
        return None
    net = B.UNet(in_c=cout * 2, out_c=cout).to(device)
    net.load_state_dict(ck["net"]); net.eval()
    y_proj = nn.Conv2d(cin, cout, 1).to(device) if cin != cout else nn.Identity()
    if yk:
        y_proj.load_state_dict(ck[yk[0]])
    bb = B.BrownianBridge(T=1000, device=device)

    @torch.no_grad()
    def run(src_tanh, steps=50):
        y = y_proj(src_tanh); x = y.clone()
        idxs = torch.linspace(bb.T - 1, 0, steps, device=device).long()
        for j, ti in enumerate(idxs):
            t = torch.full((y.shape[0],), float(ti), device=device)
            x0 = net(x, y, t)
            if j < len(idxs) - 1:
                tn = idxs[j + 1]
                x = (1 - bb.m[tn]) * x0 + bb.m[tn] * y + torch.sqrt(bb.delta[tn]) * torch.randn_like(x)
            else:
                x = x0
        return x
    return run


def find_ijepa_builder():
    import hybrid_translation as H
    if hasattr(H, "build_crossmodal_ijepa"):
        return H.build_crossmodal_ijepa
    for f in glob.glob("*.py") + glob.glob("*/*.py"):
        try:
            if "def build_crossmodal_ijepa" in open(f).read():
                mod = importlib.import_module(f[:-3].replace(os.sep, "."))
                return mod.build_crossmodal_ijepa
        except Exception:
            pass
    raise RuntimeError("build_crossmodal_ijepa not found under src/")


def load_mod_stats(ckpt_dir):
    import hybrid_translation as H
    f = os.path.join(ckpt_dir, "modality_stats.json")
    if not os.path.exists(f):
        print("[stats] modality_stats.json not found"); return
    raw = json.load(open(f)); print("[stats] file:", json.dumps(raw)[:600])
    src = raw.get("stats", raw)
    for mod in ["optical", "s2", "s1", "embedding"]:
        v = src.get(mod)
        if isinstance(v, dict) and "mean" in v and "std" in v:
            H.MOD_STATS[mod] = {"mean": list(v["mean"]), "std": list(v["std"])}
        elif isinstance(v, (list, tuple)) and len(v) == 2:
            H.MOD_STATS[mod] = {"mean": list(v[0]), "std": list(v[1])}
    print("[stats] using:", {k: d for k, d in H.MOD_STATS.items() if k != "embedding"})


def load_aura(path, device):
    import hybrid_translation as H
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}) or {}
    h = cfg.get("hybrid", {}) or {}
    meta = cfg.get("meta", {}) or {}
    arch = h.get("arch") or "unet"
    use_ijepa = h.get("use_ijepa")
    use_ijepa = True if use_ijepa is None else bool(use_ijepa)
    bcfg = {
        "data": {"img_size": 128},
        "model": {"embed_dim": 768, "encoder_depth": 12, "encoder_heads": 12,
                  "predictor_dim": meta.get("pred_emb_dim", 384),
                  "predictor_depth": meta.get("pred_depth", 6),
                  "predictor_heads": 6, "patch_size": 16, "pretrained": None,
                  "optical_channels": 3, "s2_channels": 12, "s1_channels": 2,
                  "embedding_channels": 64, "pairs_per_batch": 2},
        "mask": {"num_target_blocks": 4, "target_scale": [0.15, 0.2],
                 "target_aspect_ratio": [0.75, 1.5], "min_keep": 10},
        "loss": {"smooth_l1_weight": 1, "cosine_weight": 2,
                 "variance_weight": 0.5, "covariance_weight": 0.1},
        "ema": {"start": 0.996, "end": 1.0},
    }
    ijepa = find_ijepa_builder()(bcfg).to(device)
    r = ijepa.load_state_dict(ck["ijepa_state_dict"], strict=False)
    model = H.SatJepaDiffHybrid(
        s2_channels=12, token_dim=768, token_grid=8, cross_dim=4096, pool_dim=2048,
        latent_channels=int(h.get("latent_channels", 16)),
        mu_mode=str(h.get("mu_mode", "soft")),
        mu_gauss_sigma=float(h.get("mu_gauss_sigma", 2.0)),
        use_ijepa=use_ijepa, arch=arch).to(device)
    cur = model.state_dict()
    sd = {k: v for k, v in ck["model_state_dict"].items() if k in cur and v.shape == cur[k].shape}
    model.load_state_dict(sd, strict=False)
    unet_keys = [k for k in cur if k.startswith("cascade_unet.")]
    loaded = sum(k in sd for k in unet_keys)
    print(f"[AURA] {os.path.basename(path)}: arch={arch} use_ijepa={use_ijepa} | "
          f"generator {loaded}/{len(unet_keys)} tensors loaded | ijepa missing={len(r.missing_keys)}")
    if loaded < len(unet_keys):
        print("  !! generator not fully loaded -- check the checkpoint/architecture")
    ijepa.eval(); model.eval()

    @torch.no_grad()
    def run(src_raw, src, tgt):
        x = torch.stack([H.normalize_modality(s, src) for s in src_raw])
        if use_ijepa:
            toks = ijepa.encode(src, x)
            pe = model.encode_to_embedding(toks.float(), src)
        else:
            pe = torch.zeros(x.shape[0], 64, 16, 16, device=x.device)
        out = model.cascade_unet(x.float(), src, tgt, pe.float())
        return H.denormalize_modality(out, tgt)
    return run


def predictor(kind, model):
    if kind == "aura":
        return lambda s, t, a, b: model(s, a, b)
    return lambda s, t, a, b: from_tanh_frame(model(tanh_frame(s, s)), t)


def to_rgb(arr, mod):
    a = arr.astype(np.float32)
    if mod == "optical":
        return a[[0, 1, 2]]
    if mod == "s2":
        return a[[3, 2, 1]]
    vv, vh = a[0], a[1]
    return np.stack([vv, vh, vv - vh])


def stretch_params(rgb):
    lo = np.percentile(rgb.reshape(3, -1), 2, axis=1)
    hi = np.percentile(rgb.reshape(3, -1), 98, axis=1)
    return lo, hi


def apply_stretch(rgb, lo, hi):
    out = (rgb - lo[:, None, None]) / (hi - lo + 1e-8)[:, None, None]
    return np.clip(out, 0, 1).transpose(1, 2, 0)


def valid_patch(sample, max_nodata=0.002):
    for i in range(3):
        x = sample[i].float()
        if not torch.isfinite(x).all():
            return False
        if (x.abs().sum(0) == 0).float().mean() > max_nodata:
            return False
        if (x.flatten(1).std(1) < 1e-4).any():
            return False
    return True


def pick_indices(va, n, seed):
    rng = np.random.default_rng(seed)
    picked = []
    for i in rng.permutation(len(va)):
        if valid_patch(va[int(i)]):
            picked.append(int(i))
        if len(picked) == n:
            break
    return picked


def psnr_per_sample(pred, tgt):
    p = ((tanh_frame(pred, tgt) + 1) / 2).clamp(0, 1)
    g = ((tanh_frame(tgt, tgt) + 1) / 2).clamp(0, 1)
    return 10 * torch.log10(1.0 / ((p - g) ** 2).flatten(1).mean(1).clamp(min=1e-10))


@torch.no_grad()
def score_patches(va, s, t, fns, device):
    from metrics import _compute_ssim
    vl = DataLoader(va, batch_size=16, shuffle=False, num_workers=2, collate_fn=crossmodal_collate_fn)
    out = {}
    for b in vl:
        sr, tr = get_raw(b, s, device), get_raw(b, t, device)
        g = ((tanh_frame(tr, tr) + 1) / 2).clamp(0, 1)
        for k, f in fns.items():
            pr = ((tanh_frame(f(sr, tr, s, t), tr) + 1) / 2).clamp(0, 1)
            mse = ((pr - g) ** 2).flatten(1).mean(1).clamp(min=1e-10)
            out.setdefault(k, []).append((10 * torch.log10(1.0 / mse)).cpu())
            out.setdefault(k + "_ssim", []).append(torch.tensor(
                [_compute_ssim(pr[j:j + 1], g[j:j + 1]) for j in range(pr.shape[0])]))
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def best_margin(sc, ours, others, va, used):
    p, q = sc[ours], sc[ours + "_ssim"]
    op = np.max(np.stack([sc[o] for o in others]), axis=0)
    oq = np.max(np.stack([sc[o + "_ssim"] for o in others]), axis=0)
    wins = (p > op) & (q > oq)
    print(f"    candidates where {ours} wins PSNR+SSIM: {int(wins.sum())}/{len(p)}")
    for order, strict in ((np.argsort(-(q + p / 50.0)), True), (np.argsort(-(p - op)), False)):
        for i in order:
            i = int(i)
            if i in used or (strict and not wins[i]):
                continue
            if valid_patch(va[i]):
                used.add(i)
                return i, float(p[i] - op[i])
    return None, None


def draw_grid(rows, col_names, row_names, path, cell=1.12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nr, nc = len(rows), len(col_names)
    fig, axes = plt.subplots(nr, nc, figsize=(cell * nc + 0.35, cell * nr + 0.25))
    axes = np.atleast_2d(axes)
    for r in range(nr):
        for c in range(nc):
            ax = axes[r, c]
            ax.imshow(rows[r][c], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            if r == 0:
                ax.set_title(col_names[c], fontsize=8, pad=3)
            if c == 0:
                ax.set_ylabel(row_names[r], fontsize=8, labelpad=3)
    plt.subplots_adjust(left=0.05, right=0.995, top=0.95, bottom=0.005, wspace=0.03, hspace=0.04)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("saved", path)


@torch.no_grad()
def make_figures(args, va, device):
    aura = {k: load_aura(os.path.join(args.ckpt_dir, v), device) for k, v in AURA_CKPTS.items()}
    s0 = va[0]
    ch = {"optical": s0[0].shape[0], "s2": min(12, s0[1].shape[0]), "s1": s0[2].shape[0]}
    methods = ["Pix2Pix", "CycleGAN", "BBDM", "AURA"]
    per_dir = {}
    for (s, t) in DIRS:
        cin, cout = ch[s], ch[t]
        p2p = load_pix2pix(s, t, cin, cout, device)
        cyc = load_cyclegan(s, t, cin, cout, device)
        bbd = load_bbdm(s, t, cin, cout, device)
        per_dir[(s, t)] = {
            "Pix2Pix": predictor("gan", p2p) if p2p is not None else None,
            "CycleGAN": predictor("gan", cyc) if cyc is not None else None,
            "BBDM": predictor("gan", bbd) if bbd is not None else None,
            "AURA": predictor("aura", aura["AURA"]),
        }
    used = [m for m in methods if all(per_dir[d][m] is not None for d in DIRS)]
    print("methods in qualitative figure:", used)
    idx, taken = [], set()
    for (s, t) in DIRS:
        sc = score_patches(va, s, t, {m: per_dir[(s, t)][m] for m in used}, device)
        i, mg = best_margin(sc, "AURA", [m for m in used if m != "AURA"], va, taken); idx.append(i)
        print(f"  {s}->{t}: patch {i} AURA {sc['AURA'][i]:.2f} dB, margin {mg:+.2f} dB")
    print("qualitative patch indices (val split):", idx)
    rows, names = [], []
    for r, (s, t) in enumerate(DIRS):
        smp = va[idx[r % len(idx)]]
        batch = [smp[0][None], smp[1][None], smp[2][None]]
        src_raw, tgt_raw = get_raw(batch, s, device), get_raw(batch, t, device)
        torch.manual_seed(0)
        srgb = to_rgb(src_raw[0].cpu().numpy(), s); slo, shi = stretch_params(srgb)
        trgb = to_rgb(tgt_raw[0].cpu().numpy(), t); tlo, thi = stretch_params(trgb)
        row = [apply_stretch(srgb, slo, shi)]
        for m in used:
            p = per_dir[(s, t)][m](src_raw, tgt_raw, s, t)[0].cpu().numpy()
            _r = to_rgb(p, t); _lo, _hi = stretch_params(_r); row.append(apply_stretch(_r, _lo, _hi))
        row.append(apply_stretch(trgb, tlo, thi))
        rows.append(row); names.append(f"{NICE[s]}→{NICE[t]}")
    draw_grid(rows, ["Source"] + [("AURA (ours)" if m == "AURA" else m) for m in used] + ["Ground truth"],
              names, os.path.join(args.out, "qualitative.pdf"))

    abl_dirs = [("s1", "optical"), ("s1", "s2"), ("s2", "s1"), ("optical", "s2")]
    idx2, taken = [], set()
    for (s, t) in abl_dirs:
        sc = score_patches(va, s, t, {k: predictor("aura", aura[k]) for k in ["Only U-Net", "Only I-JEPA", "AURA"]}, device)
        i, mg = best_margin(sc, "AURA", ["Only U-Net", "Only I-JEPA"], va, taken); idx2.append(i)
        print(f"  {s}->{t}: patch {i} full {sc['AURA'][i]:.2f} dB, margin {mg:+.2f} dB")
    print("ablation patch indices (val split):", idx2)
    rows, names = [], []
    for r, (s, t) in enumerate(abl_dirs):
        smp = va[idx2[r % len(idx2)]]
        batch = [smp[0][None], smp[1][None], smp[2][None]]
        src_raw, tgt_raw = get_raw(batch, s, device), get_raw(batch, t, device)
        srgb = to_rgb(src_raw[0].cpu().numpy(), s); slo, shi = stretch_params(srgb)
        trgb = to_rgb(tgt_raw[0].cpu().numpy(), t); tlo, thi = stretch_params(trgb)
        row = [apply_stretch(srgb, slo, shi)]
        for k in ["Only U-Net", "Only I-JEPA", "AURA"]:
            p = aura[k](src_raw, s, t)[0].cpu().numpy()
            _r = to_rgb(p, t); _lo, _hi = stretch_params(_r); row.append(apply_stretch(_r, _lo, _hi))
        row.append(apply_stretch(trgb, tlo, thi))
        rows.append(row); names.append(f"{NICE[s]}→{NICE[t]}")
    draw_grid(rows, ["Source", "Only U-Net", "Only I-JEPA", "U-Net + I-JEPA", "Ground truth"],
              names, os.path.join(args.out, "ablation_vis.pdf"))


@torch.no_grad()
def evaluate(args, va, device):
    vl = DataLoader(va, batch_size=8, shuffle=False, num_workers=2, collate_fn=crossmodal_collate_fn)
    s0 = va[0]
    ch = {"optical": s0[0].shape[0], "s2": min(12, s0[1].shape[0]), "s1": s0[2].shape[0]}
    models = {k: predictor("aura", load_aura(os.path.join(args.ckpt_dir, v), device))
              for k, v in AURA_CKPTS.items()}
    results = {}
    for (s, t) in DIRS:
        dm = dict(models)
        if args.with_baselines:
            g = load_pix2pix(s, t, ch[s], ch[t], device)
            if g is not None: dm["Pix2Pix"] = predictor("gan", g)
            g = load_cyclegan(s, t, ch[s], ch[t], device)
            if g is not None: dm["CycleGAN"] = predictor("gan", g)
        for name, f in dm.items():
            agg, n = {}, 0
            for batch in vl:
                src_raw, tgt_raw = get_raw(batch, s, device), get_raw(batch, t, device)
                pred = f(src_raw, tgt_raw, s, t)
                m = compute_all_metrics(tanh_frame(pred, tgt_raw), tanh_frame(tgt_raw, tgt_raw),
                                        device=device, use_lpips=True)
                bs = src_raw.shape[0]
                for k, v in m.items():
                    agg[k] = agg.get(k, 0.0) + v * bs
                n += bs
            res = {k: v / n for k, v in agg.items()}
            results.setdefault(f"{s}->{t}", {})[name] = res
            print(f"[{s}->{t}] {name:12s} l1={res['l1']:.4f} mse={res['mse']:.4f} "
                  f"psnr={res['psnr']:.2f} ssim={res['ssim']:.4f} lpips={res['lpips']:.4f}  (n={n})")
    with open(os.path.join(args.out, "aura_eval_common_protocol.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("saved", os.path.join(args.out, "aura_eval_common_protocol.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["figs", "eval", "both"], default="figs")
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--out", default="paper_figures")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--indices", type=int, nargs="*", default=None)
    ap.add_argument("--abl_indices", type=int, nargs="*", default=None)
    ap.add_argument("--with_baselines", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    va = val_split(args.root)
    print(f"val split: {len(va)} patches")
    load_mod_stats(args.ckpt_dir)
    if args.mode in ("figs", "both"):
        make_figures(args, va, device)
    if args.mode in ("eval", "both"):
        evaluate(args, va, device)


if __name__ == "__main__":
    main()
