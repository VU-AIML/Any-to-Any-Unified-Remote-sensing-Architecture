import ee
import requests
import os
import csv

# ============================
# 1. AUTH & INIT
# ============================
try:
    ee.Initialize(project="download-456709")
except Exception:
    ee.Authenticate()
    ee.Initialize(project="download-456709")

# ============================
# 2. PARAMETERS
# ============================

CSV_PATH = "./locations.csv"
OUT_DIR = "./downloads"
os.makedirs(OUT_DIR, exist_ok=True)

START_YEAR = 2017
END_YEAR = 2024

# ~7.68 km x 7.68 km bounding box radius
HALF_SIZE_M = 3840  # meters
SCALE = 10  # meters

# Satellite Collections
S1_COLLECTION_ID = "COPERNICUS/S1_GRD"
S2_COLLECTION_ID = "COPERNICUS/S2_SR_HARMONIZED"

s1_col = ee.ImageCollection(S1_COLLECTION_ID)
s2_col = ee.ImageCollection(S2_COLLECTION_ID)

# Cloud tolerance for Sentinel-2
S2_CLOUD_PCT_MAX = 80

# ============================
# 3. HELPER FUNCTIONS
# ============================

def mask_s2_clouds_all_bands(image):
    """
    Cloud mask for Sentinel-2 SR (HARMONIZED).
    Keeps all reflectance bands instead of just RGB.
    """
    scl = image.select("SCL")

    # Remove cloud shadow, clouds, cirrus, and snow/ice
    mask = (
        scl.neq(3)    # cloud shadow
        .And(scl.neq(8))    # medium probability cloud
        .And(scl.neq(9))    # high probability cloud
        .And(scl.neq(10))   # thin cirrus
        .And(scl.neq(11))   # snow/ice
    )

    # 12 bands available in L2A (B10 is missing due to atmospheric correction)
    bands = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12']
    
    # Apply mask and scale to [0, 1] range
    img_masked = image.select(bands).updateMask(mask).divide(10000)

    return img_masked

def download_file(url, out_path):
    """Downloads a file from a URL and writes it to disk."""
    print(f"  -> Downloading to: {out_path}")
    try:
        with requests.get(url, stream=True) as r:
            if r.status_code != 200:
                print("  !! HTTP error:", r.status_code)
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

# ============================
# 4. DOWNLOAD FUNCTIONS
# ============================

def download_s1_for_year(point, region_for_download, region_dir, region_name, year):
    """Downloads Sentinel-1 (VV and VH) data for a specific year."""
    start_date = ee.Date.fromYMD(year, 1, 1)
    end_date = start_date.advance(1, "year")

    s1_filename = f"s1_vvh_{region_name}_{year}_10km.tif"
    s1_path = os.path.join(region_dir, s1_filename)

    if os.path.exists(s1_path):
        print(f"  Sentinel-1 file already exists, skipping: {s1_path}")
        return

    # Filter S1 data: IW mode, VV and VH polarizations
    s1_year = (
        s1_col
        .filterBounds(point)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.eq('instrumentMode', 'IW'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
        .select(['VV', 'VH'])
    )

    s1_count = s1_year.size().getInfo()
    print(f"  Sentinel-1 image count: {s1_count}")

    if s1_count == 0:
        print("  >> No Sentinel-1 images found for this year.")
        return

    # Use median to reduce speckle noise in radar data
    s1_composite = s1_year.median()

    try:
        s1_url = s1_composite.getDownloadURL({
            "scale": SCALE,
            "region": region_for_download,
            "format": "GEO_TIFF"
        })
        print("  Sentinel-1 URL created.")
        download_file(s1_url, s1_path)
    except Exception as e:
        print("  !! Error creating Sentinel-1 URL:", e)


def download_s2_for_year(point, region_for_download, region_dir, region_name, year):
    """Downloads Sentinel-2 (All Bands) data for a specific year."""
    start_date = ee.Date.fromYMD(year, 1, 1)
    end_date = start_date.advance(1, "year")

    s2_filename = f"s2_allbands_{region_name}_{year}_10km.tif"
    s2_path = os.path.join(region_dir, s2_filename)

    if os.path.exists(s2_path):
        print(f"  Sentinel-2 file already exists, skipping: {s2_path}")
        return

    s2_year = (
        s2_col
        .filterBounds(point)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", S2_CLOUD_PCT_MAX))
        .map(mask_s2_clouds_all_bands)
    )

    s2_count = s2_year.size().getInfo()
    print(f"  Sentinel-2 image count: {s2_count}")

    if s2_count == 0:
        print("  >> No Sentinel-2 images found for this year.")
        return

    # Use median to get the best cloud-free pixels annually
    s2_composite = s2_year.median()

    try:
        s2_url = s2_composite.getDownloadURL({
            "scale": SCALE,
            "region": region_for_download,
            "format": "GEO_TIFF"
        })
        print("  Sentinel-2 URL created.")
        download_file(s2_url, s2_path)
    except Exception as e:
        print("  !! Error creating Sentinel-2 URL:", e)


# ============================
# 5. MAIN LOOP
# ============================

with open(CSV_PATH, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)

    for row in reader:
        region_name = row["region"].strip()

        # Note: Using column names exactly as they appeared in the original CSV
        lat = float(row["latitute"]) 
        lon = float(row["longitute"])

        print("\n======================================")
        print(f"Processing Region: {region_name} | Lat={lat}, Lon={lon}")

        point = ee.Geometry.Point([lon, lat])
        region_geom = point.buffer(HALF_SIZE_M).bounds()
        region_for_download = region_geom

        region_dir = os.path.join(OUT_DIR, region_name)
        os.makedirs(region_dir, exist_ok=True)

        for year in range(START_YEAR, END_YEAR + 1):
            print(f"\n--- Year {year} ---")
            
            download_s1_for_year(point, region_for_download, region_dir, region_name, year)
            download_s2_for_year(point, region_for_download, region_dir, region_name, year)

        print(f"\nFinished processing region: {region_name}")

print("\nAll regions have been successfully processed!")