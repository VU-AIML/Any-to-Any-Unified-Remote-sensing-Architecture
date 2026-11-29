# AURA: Any-to-Any Unified Remote-sensing Architecture

Official code for **"AURA: Any-to-Any Cross-Modal Translation of Sentinel-1 and Sentinel-2 Imagery Through an AlphaEarth-Grounded Predictive Embedding"** (submitted to IEEE J-STARS).

AURA is a **single model** that translates in all six directions among three Sentinel data products:

| Modality | Content | Channels |
|---|---|---|
| `s1` | Sentinel-1 GRD backscatter, VV + VH (dB), annual median | 2 |
| `s2` | Sentinel-2 L2A surface reflectance, B1–B9, B8A, B11, B12, annual median | 12 |
| `optical` | Sentinel-2 true-color RGB (B4, B3, B2), annual mosaic | 3 |

Instead of learning one pixel-to-pixel mapping per direction, every translation is routed through a shared **predictive embedding**:

```
source (S1 | S2 | RGB) ─► modality stem ─► shared ViT encoder (I-JEPA init.) ─► embedding head ─► e_s (64×16×16)
                                                                                     │   ▲
                                                                                     │   └── L_emb vs. AlphaEarth embedding
source ─► U-Net encoder ─► bottleneck ⊕ e_s ─► decoder (FiLM on target modality) ─► target (S1 | S2 | RGB)
```

The embedding head is supervised with the pre-computed [AlphaEarth Foundations](https://arxiv.org/abs/2507.22291) embedding of the same location (ℓ1 + 0.5·cosine), which anchors the latent space in a sensor-independent representation.

## Repository layout

```
src/
  hybrid_translation.py   AURA training (all three ablation variants, selected by config)
  train.py                stage 1: cross-modal I-JEPA pretraining of the encoder
  cascade_unet.py         U-Net generator (FiLM-conditioned) and embedding-only generator
  data/data.py            CrossModalGeoDataset (co-registered S1 / S2 / RGB / AlphaEarth patches)
  metrics.py              L1, MSE, PSNR, SSIM, LPIPS
  pix2pix_baseline.py     direction-specific Pix2Pix baseline
  cyclegan_baseline.py    CycleGAN baseline (one bidirectional model per modality pair)
  bbdm_baseline.py        pixel-space Brownian bridge diffusion baseline
  make_figures.py         common-protocol evaluation and the qualitative figures of the paper
data/
  get_Data_s1_s2.py       Google Earth Engine download of Sentinel-1 and Sentinel-2
  get_Data.py             Google Earth Engine download of the RGB product and AlphaEarth embeddings
  locations.csv           the 100 regions of interest
configs/
  stage1_ijepa_pretrain.yaml   stage-1 I-JEPA pretraining
  aura_full.yaml               U-Net + I-JEPA (full model)
  aura_only_unet.yaml          ablation: source pixels only
  aura_only_ijepa.yaml         ablation: embedding only
  modality_stats.json          per-band normalization statistics used in training
```

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Data

The dataset covers 100 regions worldwide (`data/locations.csv`), 2017–2024, on a 10 m grid (≈7.7 × 7.7 km per region and year). It is downloaded from Google Earth Engine; you need an Earth Engine account and a Cloud project.

```bash
# set your Earth Engine project and output folder at the top of each script, then:
python data/get_Data.py          # RGB product + AlphaEarth embeddings
python data/get_Data_s1_s2.py    # Sentinel-1 (VV, VH) and Sentinel-2 (12 bands)
```

Expected structure:

```
downloads/
  <Region_Name>/
    s2_rgb_<Region_Name>_<YEAR>_10km.tif
    s2_allbands_<Region_Name>_<YEAR>_10km.tif
    s1_vvh_<Region_Name>_<YEAR>_10km.tif
    embedding_<Region_Name>_<YEAR>_10km.tif
```

The RGB images and AlphaEarth embeddings of the same 100 regions are also available from our earlier work: [Zenodo, DOI 10.5281/zenodo.18868643](https://doi.org/10.5281/zenodo.18868643).

`CrossModalGeoDataset` tiles every region-year into non-overlapping 128 × 128 patches and keeps those for which all four layers exist (7,398 patches). All methods use a 90/10 random split.

## Training

Set the data root, output folder and (if you use the diffusion components) your Hugging Face token in the config files first.

```bash
cd src
# stage 1: cross-modal I-JEPA pretraining of the encoder
python train.py --fname ../configs/stage1_ijepa_pretrain.yaml

# stage 2: AURA translation model (full model and the two ablations)
python hybrid_translation.py --fname ../configs/aura_full.yaml
python hybrid_translation.py --fname ../configs/aura_only_unet.yaml
python hybrid_translation.py --fname ../configs/aura_only_ijepa.yaml
```

Baselines (one model per direction; CycleGAN one bidirectional model per pair):

```bash
python pix2pix_baseline.py  --all --epochs 40 --lpips --root /path/to/downloads
python cyclegan_baseline.py --all --epochs 40 --lpips --root /path/to/downloads
python bbdm_baseline.py     --all --epochs 40 --lpips --sample_steps 50 --root /path/to/downloads
```

## Evaluation and figures

`make_figures.py` evaluates the three AURA variants on the full validation split with exactly the protocol of the baseline scripts (same seed, same 739 patches, same normalization), and produces the qualitative figures of the paper.

```bash
cd src
python make_figures.py --mode both --root /path/to/downloads \
       --ckpt_dir /path/to/checkpoints --out paper_figures
```

The checkpoint folder must contain `cascade_clean.pth.tar` (full model), `ablation_noijepa_p7-best.pth.tar`, `embgen_p8-best.pth.tar` and `modality_stats.json`; the baseline checkpoints (`pix2pix_*.pth`, `cyclegan_*.pth`) are read from the working directory.

## Citation

```bibtex
@article{komurcu2026aura,
  title   = {{AURA}: Any-to-Any Cross-Modal Translation of {Sentinel-1} and {Sentinel-2} Imagery Through an {AlphaEarth}-Grounded Predictive Embedding},
  author  = {K{\"o}m{\"u}rc{\"u}, K{\"u}r{\c{s}}at and Petkevicius, Linas},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  note    = {under review},
  year    = {2026}
}

@article{komurcu2026satjepadiff,
  title   = {{Sat-JEPA-Diff}: Caption-Guided Zero-{RGB} Satellite Image Forecasting via Self-Supervised Diffusion},
  author  = {K{\"o}m{\"u}rc{\"u}, K{\"u}r{\c{s}}at and Petkevicius, Linas},
  journal = {IEEE Geoscience and Remote Sensing Letters},
  volume  = {23},
  pages   = {6014405},
  year    = {2026},
  doi     = {10.1109/LGRS.2026.3708464}
}
```

## Acknowledgment

This work was supported by the European Union (project No S-ITP-25-3) under the agreement with the Research Council of Lithuania (LMTLT). Computations were performed on the high-performance computing resources of Vilnius University.
