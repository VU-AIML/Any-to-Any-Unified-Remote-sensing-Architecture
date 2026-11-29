"""
Cross-Modal I-JEPA Dataset — Multimodal Geospatial Foundation Model (Stage 1)
==============================================================================
Handles synchronized loading of 4 co-registered geospatial modalities from
the same geographic patch:

  1. Optical (RGB):            X_opt  ∈ R^{H×W×3}   — prefix "s2_rgb_"
  2. Sentinel-2 (Multispectral): X_s2 ∈ R^{H×W×13}  — prefix "s2_allbands_"
  3. Sentinel-1 (SAR):           X_s1 ∈ R^{H×W×2}   — prefix "s1_vvh_"
  4. Google Earth Embeddings:    X_ge ∈ R^{H×W×64}   — prefix "embedding_"

Each sample also carries 3 text captions (informative, geometric, semantic)
which are loaded but NOT used in Stage 1 (I-JEPA focuses on visual
representation learning). They are returned cleanly for Stage 2 integration.

Why this design?
- All modalities share the same geographic extent and pixel grid, enabling
  direct cross-modal pairing without resampling or alignment.
- The dataset returns ALL modalities per sample so the training loop can
  dynamically choose context/target pairs (e.g., S1→Optical, S2→Embedding).
- Caption strings are threaded through the pipeline untouched so that
  Stage 2 (text-conditioned generation) can pick them up without dataset
  changes.

File naming convention (from uploaded screenshot):
    embedding_Amazon_Deforestation_Arc_Brazil_2017_10km.tif
    s1_vvh_Amazon_Deforestation_Arc_Brazil_2017_10km.tif
    s2_allbands_Amazon_Deforestation_Arc_Brazil_2017_10km.tif
    s2_rgb_Amazon_Deforestation_Arc_Brazil_2017_10km.tif
"""

import os
import re
import json
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from rasterio.windows import Window
import rasterio
rasterio.errors.NotGeoreferencedWarning  # already silent
import warnings
warnings.filterwarnings("ignore")

os.environ["CPL_LOG"] = "/dev/null"
os.environ["GDAL_PAM_ENABLED"] = "NO"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

YEAR_REGEX = re.compile(r"_(\d{4})_")

# File prefixes — must match the naming convention in your data directory
OPTICAL_PREFIX = "s2_rgb_"         # 3 bands (R, G, B)
S2_PREFIX      = "s2_allbands_"    # 13 bands (full Sentinel-2)
S1_PREFIX      = "s1_vvh_"         # 2 bands (VV, VH)
EMBED_PREFIX   = "embedding_"      # 64 bands (Google Earth embedding)

# Expected band counts (used for zero-fallback on read errors)
BAND_COUNTS = {
    OPTICAL_PREFIX: 3,
    S2_PREFIX: 13,
    S1_PREFIX: 2,
    EMBED_PREFIX: 64,
}

EMPTY_CAPTIONS = {
    "informative": "",
    "geometric": "",
    "semantic": "",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_year(path: str) -> Optional[int]:
    """Extract 4-digit year from filename using the pattern _YYYY_."""
    m = YEAR_REGEX.search(os.path.basename(path))
    return int(m.group(1)) if m else None


def _make_patch_key(region: str, year: int, x: int, y: int) -> str:
    """Unique key for caption lookup, matching generate_captions.py."""
    return f"{region}_{year}_x{x:04d}_y{y:04d}"


# ---------------------------------------------------------------------------
# Caption Store (reused from existing codebase)
# ---------------------------------------------------------------------------

class CaptionStore:
    """
    Fast lookup for patch-level captions stored as JSON.
    Supports unified captions.json or per-patch JSON files.
    """

    def __init__(self, caption_dir: str):
        self.caption_dir = caption_dir
        self.captions: Dict[str, Dict[str, str]] = {}
        self._load(caption_dir)

    def _load(self, caption_dir: str):
        unified_path = os.path.join(caption_dir, "captions.json")
        if os.path.exists(unified_path):
            with open(unified_path, "r") as f:
                data = json.load(f)
            for entry in data:
                key = _make_patch_key(
                    entry["region"], entry["year"], entry["x"], entry["y"]
                )
                self.captions[key] = {
                    "informative": entry.get("informative", ""),
                    "geometric": entry.get("geometric", ""),
                    "semantic": entry.get("semantic", ""),
                }
            print(f"[CaptionStore] Loaded {len(self.captions)} captions from {unified_path}")
        else:
            print(f"[CaptionStore] No captions.json found in {caption_dir}")

    def get(self, region: str, year: int, x: int, y: int) -> Dict[str, str]:
        key = _make_patch_key(region, year, x, y)
        if key in self.captions:
            return self.captions[key]
        # Per-patch fallback
        patch_file = os.path.join(
            self.caption_dir, "captions_by_patch",
            region, f"{year}_x{x:04d}_y{y:04d}.json"
        )
        if os.path.exists(patch_file):
            try:
                with open(patch_file, "r") as f:
                    entry = json.load(f)
                result = {k: entry.get(k, "") for k in ["informative", "geometric", "semantic"]}
                self.captions[key] = result
                return result
            except Exception:
                pass
        return dict(EMPTY_CAPTIONS)


# ---------------------------------------------------------------------------
# Main Dataset
# ---------------------------------------------------------------------------

class CrossModalGeoDataset(Dataset):
    """
    Multimodal geospatial dataset for Cross-Modal I-JEPA training.

    For each region and year, loads all 4 modalities from co-registered TIF
    files and creates patch-level samples. Every __getitem__ returns ALL
    modalities for the same geographic patch, enabling the training loop to
    dynamically choose which modality acts as context and which as target.

    Returns:
        optical:   (3, H, W)   float32, Sentinel-2 RGB
        s2:        (13, H, W)  float32, Sentinel-2 all bands
        s1:        (2, H, W)   float32, Sentinel-1 VV+VH
        embedding: (64, H, W)  float32, Google Earth embedding
        meta: dict with region, year, patch coords, and captions
    """

    def __init__(
        self,
        root_dir: str,
        patch_size: int = 128,
        transform: Optional[Callable] = None,
        allowed_regions: Optional[List[str]] = None,
        year_range: Optional[Tuple[int, int]] = None,
        caption_dir: Optional[str] = None,
    ) -> None:
        """
        Args:
            root_dir:        Root directory containing region sub-folders.
            patch_size:      Square patch size in pixels.
            transform:       Optional transform applied to all modalities.
            allowed_regions: Whitelist of region folder names.
            year_range:      (min_year, max_year) inclusive filter.
            caption_dir:     Path to caption JSON directory (optional).
        """
        self.root_dir = root_dir
        self.patch_size = patch_size
        self.transform = transform
        self.allowed_regions = set(allowed_regions) if allowed_regions else None
        self.year_range = year_range

        # Caption loading (optional — Stage 1 loads but doesn't use them)
        self.caption_store: Optional[CaptionStore] = None
        if caption_dir and os.path.isdir(caption_dir):
            self.caption_store = CaptionStore(caption_dir)
        elif caption_dir:
            print(f"[Dataset] Caption dir not found: {caption_dir}")

        self.samples: List[Dict] = []
        self._build_index()

    def _build_index(self) -> None:
        """
        Scan region folders and build patch-level sample index.

        For each (region, year) tuple, we require ALL 4 modality files to
        exist. If any modality is missing for a given year, that year is
        skipped. This ensures every sample has complete cross-modal data.
        """
        root = self.root_dir
        if not os.path.isdir(root):
            raise ValueError(f"root_dir does not exist: {root}")

        for region_name in sorted(os.listdir(root)):
            region_dir = os.path.join(root, region_name)
            if not os.path.isdir(region_dir):
                continue
            if self.allowed_regions and region_name not in self.allowed_regions:
                continue

            # Collect file paths by (prefix, year)
            files_by_prefix_year: Dict[str, Dict[int, str]] = {
                OPTICAL_PREFIX: {},
                S2_PREFIX: {},
                S1_PREFIX: {},
                EMBED_PREFIX: {},
            }

            for fname in os.listdir(region_dir):
                if not fname.lower().endswith(".tif"):
                    continue
                year = extract_year(fname)
                if year is None:
                    continue
                if self.year_range:
                    mn, mx = self.year_range
                    if not (mn <= year <= mx):
                        continue

                fpath = os.path.join(region_dir, fname)
                for prefix in files_by_prefix_year:
                    if fname.startswith(prefix):
                        files_by_prefix_year[prefix][year] = fpath
                        break

            # Find years where ALL 4 modalities are available
            all_year_sets = [set(d.keys()) for d in files_by_prefix_year.values()]
            if not all_year_sets:
                continue
            common_years = sorted(set.intersection(*all_year_sets))

            for year in common_years:
                # Get spatial extent from optical (arbitrary choice — all co-registered)
                opt_path = files_by_prefix_year[OPTICAL_PREFIX][year]
                try:
                    with rasterio.open(opt_path) as src:
                        width, height = src.width, src.height
                except Exception as e:
                    print(f"[WARN] Cannot open {opt_path}: {e}")
                    continue

                ps = self.patch_size
                n_x = width // ps
                n_y = height // ps

                if n_x == 0 or n_y == 0:
                    print(f"[WARN] Image too small for patch_size={ps}: {opt_path}")
                    continue

                for iy in range(n_y):
                    for ix in range(n_x):
                        x0 = ix * ps
                        y0 = iy * ps
                        self.samples.append({
                            "region": region_name,
                            "year": year,
                            "x": x0,
                            "y": y0,
                            "optical_path": files_by_prefix_year[OPTICAL_PREFIX][year],
                            "s2_path": files_by_prefix_year[S2_PREFIX][year],
                            "s1_path": files_by_prefix_year[S1_PREFIX][year],
                            "embed_path": files_by_prefix_year[EMBED_PREFIX][year],
                        })

        if not self.samples:
            raise RuntimeError(
                "No samples found. Ensure root_dir contains region folders "
                "with all 4 modality TIF files."
            )

        # Caption stats
        if self.caption_store:
            n_cap = sum(
                1 for s in self.samples
                if self.caption_store.get(s["region"], s["year"], s["x"], s["y"])["semantic"] != ""
            )
            print(f"[CrossModalGeoDataset] {len(self.samples)} patches, {n_cap} with captions")
        else:
            print(f"[CrossModalGeoDataset] {len(self.samples)} patches (no captions)")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_patch(self, path: str, x: int, y: int, prefix: str) -> np.ndarray:
        """
        Load a single patch from a GeoTIFF file.

        Returns:
            np.ndarray of shape (C, patch_size, patch_size), float32
        """
        ps = self.patch_size
        window = Window(x, y, ps, ps)
        try:
            with rasterio.open(path) as src:
                arr = src.read(window=window).astype(np.float32)
            return arr
        except Exception as e:
            print(f"[WARN] Failed to read {path} at ({x},{y}): {e}")
            nbands = BAND_COUNTS.get(prefix, 3)
            return np.zeros((nbands, ps, ps), dtype=np.float32)

    def __getitem__(self, idx: int):
        s = self.samples[idx]

        # Load all 4 modalities for this patch
        optical = torch.from_numpy(
            self._load_patch(s["optical_path"], s["x"], s["y"], OPTICAL_PREFIX)
        )
        s2 = torch.from_numpy(
            self._load_patch(s["s2_path"], s["x"], s["y"], S2_PREFIX)
        )
        s1 = torch.from_numpy(
            self._load_patch(s["s1_path"], s["x"], s["y"], S1_PREFIX)
        )
        embedding = torch.from_numpy(
            self._load_patch(s["embed_path"], s["x"], s["y"], EMBED_PREFIX)
        )

        # Metadata + captions
        meta = {
            "region": s["region"],
            "year": s["year"],
            "x": s["x"],
            "y": s["y"],
        }

        if self.caption_store:
            meta["captions"] = self.caption_store.get(
                s["region"], s["year"], s["x"], s["y"]
            )
        else:
            meta["captions"] = dict(EMPTY_CAPTIONS)

        if self.transform is not None:
            optical, s2, s1, embedding, meta = self.transform(
                optical, s2, s1, embedding, meta
            )

        return optical, s2, s1, embedding, meta


# ---------------------------------------------------------------------------
# Collate Function
# ---------------------------------------------------------------------------

def crossmodal_collate_fn(batch):
    """
    Collate function that stacks modality tensors and extracts captions
    from meta dicts (standard collate can't handle dicts of strings).

    Returns:
        optical:   (B, 3, H, W)
        s2:        (B, 13, H, W)
        s1:        (B, 2, H, W)
        embedding: (B, 64, H, W)
        captions:  {informative: [str]*B, geometric: [str]*B, semantic: [str]*B}
        meta_list: list of remaining meta fields
    """
    optical   = torch.stack([b[0] for b in batch])
    s2        = torch.stack([b[1] for b in batch])
    s1        = torch.stack([b[2] for b in batch])
    embedding = torch.stack([b[3] for b in batch])

    captions = {"informative": [], "geometric": [], "semantic": []}
    meta_list = []
    for b in batch:
        m = b[4]
        cap = m.get("captions", EMPTY_CAPTIONS)
        for k in captions:
            captions[k].append(cap.get(k, ""))
        meta_list.append({k: v for k, v in m.items() if k != "captions"})

    return optical, s2, s1, embedding, captions, meta_list


# ---------------------------------------------------------------------------
# Quick Test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    root = sys.argv[1] if len(sys.argv) > 1 else "downloads"
    ds = CrossModalGeoDataset(root_dir=root, patch_size=128)
    print(f"\nTotal samples: {len(ds)}")

    opt, s2, s1, emb, meta = ds[0]
    print(f"Optical:   {opt.shape} range=[{opt.min():.3f}, {opt.max():.3f}]")
    print(f"S2:        {s2.shape}  range=[{s2.min():.3f}, {s2.max():.3f}]")
    print(f"S1:        {s1.shape}  range=[{s1.min():.3f}, {s1.max():.3f}]")
    print(f"Embedding: {emb.shape} range=[{emb.min():.3f}, {emb.max():.3f}]")
    print(f"Region: {meta['region']}, Year: {meta['year']}")
    print(f"Caption (semantic): {meta['captions']['semantic'][:100]}")