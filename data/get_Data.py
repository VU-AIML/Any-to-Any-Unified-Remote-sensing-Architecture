import ee
import requests
import os
import csv
import rasterio
from rasterio.io import MemoryFile

# ============================
# AUTH & INIT
# ============================

ee.Authenticate()
ee.Initialize(project="download-456709")

# ============================
# PARAMETERS
# ============================

CSV_PATH = "./locations.csv"
OUT_DIR = "./downloads"
os.makedirs(OUT_DIR, exist_ok=True)

# Download ONLY this region
TARGET_REGION = "Chaco_Paraguay"

START_YEAR = 2017
END_YEAR = 2024

# ~7.68 km x 7.68 km
HALF_SIZE_M = 3840  # meters
SCALE = 10  # meters

EMB_COLLECTION_ID = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
S2_COLLECTION_ID = "COPERNICUS/S2_SR_HARMONIZED"

emb_col = ee.ImageCollection(EMB_COLLECTION_ID)
s2_col = ee.ImageCollection(S2_COLLECTION_ID)

EMB_BANDS_PER_FILE = 5

# Slightly relaxed cloud threshold to reduce "no images" cases
S2_CLOUD_PCT_MAX = 80


def chunk_list(lst, n):
    """Yield successive n-sized chunks from list."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def mask_s2_clouds(image):
    """Cloud mask for Sentinel-2 SR (HARMONIZED), keeping only RGB bands."""
    scl = image.select("SCL")

    # Remove cloud shadow, clouds, cirrus, snow/ice
    mask = (
        scl.neq(3)    # cloud shadow
        .And(scl.neq(8))    # medium probability cloud
        .And(scl.neq(9))    # high probability cloud
        .And(scl.neq(10))   # thin cirrus
        .And(scl.neq(11))   # snow/ice
    )

    # Select RGB bands and scale to [0, 1]
    rgb = image.select(["B4", "B3", "B2"])
    rgb = rgb.updateMask(mask).divide(10000)

    return rgb


def download_file(url, out_path):
    """Download a file from a URL to a local path (no timeout)."""
    print(f"  -> Downloading to: {out_path}")
    try:
        with requests.get(url, stream=True) as r:
            if r.status_code != 200:
                print("  !! HTTP error:", r.status_code)
                print("  !! Response (first 500 chars):", r.text[:500])
                return False
            r.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        return True
    except Exception as e:
        print("  !! Download exception:", e)
        return False


def download_embedding_for_year(point, region_for_download, region_dir, region_name, year):
    """Download annual embedding for a specific year into a single multi-band GeoTIFF."""
    start_date = ee.Date.fromYMD(year, 1, 1)
    end_date = start_date.advance(1, "year")

    emb_filename = f"embedding_{region_name}_{year}_10km.tif"
    emb_path = os.path.join(region_dir, emb_filename)

    if os.path.exists(emb_path):
        print(f"  Embedding file already exists, skipping: {emb_path}")
        return

    emb_year = (
        emb_col
        .filterDate(start_date, end_date)
        .filterBounds(point)
    )

    emb_count = emb_year.size().getInfo()
    print(f"  Embedding image count: {emb_count}")

    if emb_count == 0:
        print("  >> No embedding for this year, skipping.")
        return

    embedding_image = emb_year.mosaic()

    all_emb_bands = embedding_image.bandNames().getInfo()
    total_bands = len(all_emb_bands)
    print(f"  Total embedding bands: {total_bands}")

    if total_bands == 0:
        print("  >> No embedding bands found, skipping.")
        return

    band_chunks = list(chunk_list(all_emb_bands, EMB_BANDS_PER_FILE))
    print(f"  Creating combined embedding file: {emb_path}")

    # ---- First chunk: init output ----
    first_chunk = band_chunks[0]
    print(f"  -> Downloading first embedding band chunk with bands: {first_chunk}")

    try:
        first_subset = embedding_image.select(first_chunk)
        first_url = first_subset.getDownloadURL({
            "scale": SCALE,
            "region": region_for_download,
            "format": "GEO_TIFF"
        })
    except Exception as e:
        print("  !! Error creating download URL for first chunk:", e)
        print("  >> Skipping embedding for this year.")
        return

    try:
        r = requests.get(first_url)
    except Exception as e:
        print("  !! Exception on first embedding chunk request:", e)
        print("  >> Skipping embedding for this year.")
        return

    if r.status_code != 200:
        print("  !! HTTP error on first embedding chunk:", r.status_code)
        print("  !! Response (first 500 chars):", r.text[:500])
        print("  >> Skipping embedding for this year.")
        return

    r.raise_for_status()
    with MemoryFile(r.content) as memfile:
        with memfile.open() as src:
            profile = src.profile
            profile.update(count=total_bands)

            with rasterio.open(emb_path, "w", **profile) as dst:
                band_index = 1

                # Write bands from first chunk
                data = src.read()
                for i in range(data.shape[0]):
                    dst.write(data[i, :, :], band_index)
                    band_index += 1

                # ---- Remaining chunks ----
                for chunk_idx, band_chunk in enumerate(band_chunks[1:], start=1):
                    print(f"  -> Downloading embedding band chunk {chunk_idx} with bands: {band_chunk}")

                    try:
                        subset = embedding_image.select(band_chunk)
                        url = subset.getDownloadURL({
                            "scale": SCALE,
                            "region": region_for_download,
                            "format": "GEO_TIFF"
                        })
                    except Exception as e:
                        print("  !! Error creating download URL for chunk", chunk_idx, ":", e)
                        print("  >> Skipping remaining chunks for this year.")
                        break

                    try:
                        r_chunk = requests.get(url)
                    except Exception as e:
                        print("  !! Exception on embedding chunk", chunk_idx, ":", e)
                        print("  >> Skipping remaining chunks for this year.")
                        break

                    if r_chunk.status_code != 200:
                        print("  !! HTTP error on embedding chunk:", chunk_idx, r_chunk.status_code)
                        print("  !! Response (first 500 chars):", r_chunk.text[:500])
                        print("  >> Skipping remaining chunks for this year.")
                        break

                    r_chunk.raise_for_status()
                    with MemoryFile(r_chunk.content) as memfile_chunk:
                        with memfile_chunk.open() as src_chunk:
                            data_chunk = src_chunk.read()
                            for i in range(data_chunk.shape[0]):
                                if band_index > total_bands:
                                    break
                                dst.write(data_chunk[i, :, :], band_index)
                                band_index += 1

    print("  Combined embedding file written.")


def download_s2_for_year(point, region_for_download, region_dir, region_name, year):
    """Download annual Sentinel-2 RGB composite for a specific year."""
    start_date = ee.Date.fromYMD(year, 1, 1)
    end_date = start_date.advance(1, "year")

    s2_filename = f"s2_rgb_{region_name}_{year}_10km.tif"
    s2_path = os.path.join(region_dir, s2_filename)

    if os.path.exists(s2_path):
        print(f"  Sentinel-2 file already exists, skipping: {s2_path}")
        return

    s2_year = (
        s2_col
        .filterBounds(point)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", S2_CLOUD_PCT_MAX))
        .map(mask_s2_clouds)
    )

    s2_count = s2_year.size().getInfo()
    print(f"  Sentinel-2 image count: {s2_count}")

    if s2_count == 0:
        print("  >> No Sentinel-2 images for this year, skipping.")
        return

    # mosaic() is usually more robust than median() when masks remove lots of pixels
    s2_composite = s2_year.mosaic()

    try:
        s2_url = s2_composite.getDownloadURL({
            "scale": SCALE,
            "region": region_for_download,
            "format": "GEO_TIFF"
        })
    except Exception as e:
        print("  !! Error creating Sentinel-2 download URL:", e)
        print("  >> Skipping Sentinel-2 for this year.")
        return

    print("  Sentinel-2 URL created.")
    ok = download_file(s2_url, s2_path)
    if not ok:
        print("  >> Sentinel-2 download failed for this year.")


# ============================
# MAIN: ONLY TARGET REGION
# ============================

found = False

with open(CSV_PATH, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)

    for row in reader:
        region_name = row["region"].strip()

        if region_name != TARGET_REGION:
            continue

        found = True
        lat = float(row["latitute"])
        lon = float(row["longitute"])

        print("\n======================================")
        print(f"Region: {region_name} (ONLY TARGET REGION)  lat={lat}, lon={lon}")

        point = ee.Geometry.Point([lon, lat])
        region_geom = point.buffer(HALF_SIZE_M).bounds()
        region_for_download = region_geom

        region_dir = os.path.join(OUT_DIR, region_name)
        os.makedirs(region_dir, exist_ok=True)

        for year in range(START_YEAR, END_YEAR + 1):
            print(f"\n--- Year {year} ---")
            download_embedding_for_year(point, region_for_download, region_dir, region_name, year)
            download_s2_for_year(point, region_for_download, region_dir, region_name, year)

        print(f"\nFinished region: {region_name}")
        break

if not found:
    raise RuntimeError(f"TARGET_REGION not found in CSV: {TARGET_REGION}")
