import os
import sys

# --- FIX: WINDOWS PROJ CONFLICT ---
try:
    import pyproj
    proj_path = pyproj.datadir.get_data_dir()
    os.environ['PROJ_LIB'] = proj_path
except ImportError:
    pass

import zipfile
import glob
import numpy as np
import rasterio
import xmltodict
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
from rasterio.transform import from_gcps
from scipy.interpolate import RegularGridInterpolator

# --- CONFIGURATION ---
RAW_DATA_DIR = "./raw_satellite_data"
PROCESSED_DIR = "./processed_tensors"
os.makedirs(PROCESSED_DIR, exist_ok=True)

# *** IMPORTANT: MUST MATCH YOUR DOWNLOAD ROI ***
# Format: (min_lon, min_lat, max_lon, max_lat)
target_roi = (0.1394,50.78417,0.169364,50.80915)

# --- HELPER: ROBUST WINDOW CALCULATION ---
def get_crop_window(src, roi_latlon):
    """
    Calculates the pixel window to read based on Lat/Lon ROI.
    Handles both Projected CRS (S2) and GCP-based Geolocation (S1).
    """
    min_lon, min_lat, max_lon, max_lat = roi_latlon
    
    # CASE 1: Standard CRS (Sentinel-2)
    if src.crs is not None:
        try:
            left, bottom, right, top = transform_bounds(
                "EPSG:4326", 
                src.crs, 
                min_lon, min_lat, max_lon, max_lat
            )
            window = from_bounds(left, bottom, right, top, transform=src.transform)
        except Exception as e:
            print(f"  CRS Transform failed: {e}")
            return rasterio.windows.Window(0, 0, 0, 0) # Empty window
            
    # CASE 2: Ground Control Points (Sentinel-1 GRD)
    elif src.gcps[0]: 
        # S1 has no CRS, but it has GCPs mapping Pixels <-> Lat/Lon
        gcps, gcp_crs = src.gcps
        
        # Create an approximate affine transform from the GCPs
        # This allows us to map Lat/Lon -> Pixel Row/Col
        # Note: S1 GRD is roughly linear locally, so this approximation works for cropping
        aff = from_gcps(gcps)
        
        # Invert the affine to map Lat/Lon -> Pixels
        # (~aff) is the inverse transform
        try:
            inv_aff = ~aff
            
            # Project the 4 corners of the ROI to find pixel bounds
            # Order: (Lon, Lat)
            corners = [
                (min_lon, min_lat),
                (min_lon, max_lat),
                (max_lon, min_lat),
                (max_lon, max_lat)
            ]
            
            rows = []
            cols = []
            
            for lon, lat in corners:
                col, row = inv_aff * (lon, lat)
                rows.append(row)
                cols.append(col)
                
            # Find bounds
            row_start, row_stop = min(rows), max(rows)
            col_start, col_stop = min(cols), max(cols)
            
            # Create Window
            window = rasterio.windows.Window(
                col_off=col_start,
                row_off=row_start,
                width=col_stop - col_start,
                height=row_stop - row_start
            )
        except Exception as e:
            print(f"  GCP Transform failed: {e}")
            return rasterio.windows.Window(0, 0, 0, 0)
    else:
        print("  Error: Source has no CRS and no GCPs.")
        return rasterio.windows.Window(0, 0, 0, 0)
    
    # 3. Clean up the window (Integer rounding + Intersection with image size)
    window = window.round_offsets().round_shape()
    full_window = rasterio.windows.Window(0, 0, src.width, src.height)
    intersection = window.intersection(full_window)
    
    return intersection

# --- HELPER: UNZIP LOGIC ---
def find_and_unzip(zip_path, extract_to):
    """Robust unzip logic."""
    expected_folder = os.path.basename(zip_path).replace('.zip', '')
    potential_path = os.path.join(extract_to, expected_folder)
    
    # Quick Check
    if os.path.exists(os.path.join(potential_path, 'manifest.safe')):
        return potential_path
    
    print(f"Unzipping: {zip_path}")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
            
        # Robust search for manifest
        manifests = glob.glob(os.path.join(extract_to, '**', 'manifest.safe'), recursive=True)
        if not manifests:
             # Case insensitive fallback
             for root, dirs, files in os.walk(extract_to):
                if 'manifest.safe' in [f.lower() for f in files]:
                     manifests.append(os.path.join(root, 'manifest.safe'))
        
        # Find relevant manifest
        zip_base = os.path.basename(zip_path).split('.')[0]
        target = next((m for m in manifests if zip_base in m), None)
        if not target and manifests: target = manifests[0]
            
        return os.path.dirname(target) if target else potential_path
    except Exception as e:
        print(f"  Zip Error: {e}")
        return None

# --- SENTINEL-1 PROCESSOR ---
def process_sentinel1(safe_folder):
    if safe_folder is None or not os.path.exists(safe_folder): return None
    print(f"Processing Sentinel-1: {os.path.basename(safe_folder)}")
    
    # Paths
    annotation_dir = os.path.join(safe_folder, 'annotation')
    calibration_dir = os.path.join(safe_folder, 'annotation', 'calibration')
    measurement_dir = os.path.join(safe_folder, 'measurement')
    
    # Robust folder search
    if not os.path.exists(annotation_dir):
        for root, dirs, files in os.walk(safe_folder):
            if 'annotation' in dirs: annotation_dir = os.path.join(root, 'annotation')
            if 'calibration' in dirs: calibration_dir = os.path.join(root, 'calibration') # Logic fix
            # Sometimes calibration is inside annotation, handled by path join above but verify
            if os.path.exists(os.path.join(annotation_dir, 'calibration')):
                 calibration_dir = os.path.join(annotation_dir, 'calibration')
            if 'measurement' in dirs: measurement_dir = os.path.join(root, 'measurement')

    # Find Metadata XMLs
    ann_candidates = glob.glob(os.path.join(annotation_dir, '*.xml'))
    cal_candidates = glob.glob(os.path.join(calibration_dir, '*.xml'))
    
    ann_xml = next((x for x in ann_candidates if 'vv' in os.path.basename(x).lower() and 'calibration' not in os.path.basename(x).lower()), None)
    cal_xml = next((x for x in cal_candidates if 'calibration' in os.path.basename(x).lower() and 'vv' in os.path.basename(x).lower()), None)

    if not ann_xml or not cal_xml:
        print("  WARNING: Missing metadata XMLs.")
        return None

    # --- 1. BUILD INTERPOLATORS ---
    # Angle Interpolator
    with open(ann_xml, 'rb') as f:
        meta_ann = xmltodict.parse(f)
    try:
        prod = meta_ann['product']
        # Robust Grid Finding
        if 'geolocationGrid' in prod: grid = prod['geolocationGrid']
        elif 'generalAnnotation' in prod: grid = prod['generalAnnotation']['geolocationGrid']
        else: raise KeyError("No Grid")
            
        pts = grid['geolocationGridPointList']['geolocationGridPoint'] if 'geolocationGridPointList' in grid else grid['geolocationGridPoint']
        
        lines = [int(p['line']) for p in pts]
        pixels = [int(p['pixel']) for p in pts]
        angles = [float(p['incidenceAngle']) for p in pts]
        
        u_lines, u_pixels = sorted(list(set(lines))), sorted(list(set(pixels)))
        angle_grid = np.array(angles).reshape(len(u_lines), len(u_pixels))
        angle_interp = RegularGridInterpolator((u_lines, u_pixels), angle_grid, bounds_error=False, fill_value=None)
    except Exception as e:
        print(f"Error parsing Angle Grid: {e}"); return None

    # Calibration Interpolator
    with open(cal_xml, 'rb') as f:
        meta_cal = xmltodict.parse(f)
    try:
        cal_root = meta_cal['calibration']
        vecs = cal_root['calibrationVectorList']['calibrationVector'] if 'calibrationVectorList' in cal_root else cal_root['calibrationVector']
        
        c_lines, c_pixels, c_sigmas = [], [], []
        for v in vecs:
            c_lines.append(int(v['line']))
            # Robust text extraction
            pix_txt = v['pixel']['#text'] if isinstance(v['pixel'], dict) else v['pixel']
            sig_txt = v['sigmaNought']['#text'] if isinstance(v['sigmaNought'], dict) else v['sigmaNought']
            
            if not c_pixels: c_pixels = [int(x) for x in pix_txt.split()]
            c_sigmas.append([float(x) for x in sig_txt.split()])
            
        c_sigmas = np.array(c_sigmas)
        cal_interp = RegularGridInterpolator((c_lines, c_pixels), c_sigmas, bounds_error=False, fill_value=None)
    except Exception as e:
        print(f"Error parsing Cal Grid: {e}"); return None

    # --- 2. READ CROPPED DATA ---
    tiffs = glob.glob(os.path.join(measurement_dir, '*.tiff'))
    if not tiffs: tiffs = glob.glob(os.path.join(measurement_dir, '*.tif'))
    
    s1_data = {}
    
    for tiff in tiffs:
        fname = os.path.basename(tiff).lower()
        if '-vv-' in fname: pol = 'vv'
        elif '-vh-' in fname: pol = 'vh'
        else: continue 
            
        with rasterio.open(tiff) as src:
            # A. Calculate Crop Window using GCPs
            window = get_crop_window(src, target_roi)
            
            if window.width == 0 or window.height == 0:
                print(f"  Skipping {pol}: ROI not in this granule.")
                continue

            print(f"  Reading {pol.upper()} Window: {window}")
            
            # B. Read Only the Window
            dn = src.read(1, window=window).astype(np.float32)
            height, width = dn.shape
            
            # C. Create Local Coordinate Grid for Physics Interpolation
            # We add window.row_off to get the "Global" Y coordinate of the "Local" pixels
            row_offset = window.row_off
            col_offset = window.col_off
            
            y = np.arange(row_offset, row_offset + height)
            x = np.arange(col_offset, col_offset + width)
            Y, X = np.meshgrid(y, x, indexing='ij')

            # D. Interpolate Physics
            if 'incidence' not in s1_data:
                s1_data['incidence'] = angle_interp((Y, X)).astype(np.float32)

            cal_vector_map = cal_interp((Y, X)).astype(np.float32)
            cal_vector_map[cal_vector_map == 0] = 1.0 
            
            sigma0 = (dn ** 2) / (cal_vector_map ** 2)
            
            s1_data[f'sigma0_{pol}'] = sigma0
            
            # Save transform for later geocoding if needed
            s1_data['transform'] = src.window_transform(window)
            # Note: CRS is technically None for S1, but we save what we have
            s1_data['crs'] = "EPSG:4326" # Approximate since we used GCPs

    return s1_data if s1_data else None

def process_sentinel2(safe_folder):
    if safe_folder is None or not os.path.exists(safe_folder): return None
    print(f"Processing Sentinel-2: {os.path.basename(safe_folder)}")
    
    granule_glob = glob.glob(os.path.join(safe_folder, '**', 'GRANULE', '*'), recursive=True)
    if not granule_glob: return None
    img_dir = os.path.join(granule_glob[0], 'IMG_DATA')
    
    s2_data = {'10m': [], '20m': []}
    
    r10_path = os.path.join(img_dir, 'R10m')
    path_10m = r10_path if os.path.exists(r10_path) else img_dir
    r20_path = os.path.join(img_dir, 'R20m')
    path_20m = r20_path if os.path.exists(r20_path) else img_dir

    # Load 10m
    bands_10m = ['B02', 'B03', 'B04', 'B08']
    for b in bands_10m:
        p = glob.glob(os.path.join(path_10m, f"**/*_{b}_*.jp2"), recursive=True)
        if p:
            with rasterio.open(p[0]) as src:
                win = get_crop_window(src, target_roi)
                if win.width > 0:
                    s2_data['10m'].append(src.read(1, window=win).astype(np.float32) / 10000.0)
                    if 'transform' not in s2_data:
                        s2_data['transform'] = src.window_transform(win)
                        s2_data['crs'] = src.crs

    # Load 20m
    bands_20m = ['B05', 'B06', 'B07', 'B8A', 'B11', 'B12']
    for b in bands_20m:
        p = glob.glob(os.path.join(path_20m, f"**/*_{b}_*.jp2"), recursive=True)
        if p:
            with rasterio.open(p[0]) as src:
                win = get_crop_window(src, target_roi)
                if win.width > 0:
                    s2_data['20m'].append(src.read(1, window=win).astype(np.float32) / 10000.0)

    # Stack
    if s2_data['10m']: s2_data['10m'] = np.stack(s2_data['10m']) 
    if s2_data['20m']: s2_data['20m'] = np.stack(s2_data['20m']) 
    
    return s2_data if len(s2_data['10m']) > 0 else None

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    zips = glob.glob(os.path.join(RAW_DATA_DIR, "*.zip"))
    
    for z in zips:
        try:
            safe_path = find_and_unzip(z, RAW_DATA_DIR)
            if not safe_path: continue
            
            name = os.path.basename(safe_path)
            if 'S1A' in name or 'S1B' in name:
                res = process_sentinel1(safe_path)
                if res:
                    np.savez(os.path.join(PROCESSED_DIR, name + ".npz"), **res)
                    print(f"Saved Cropped S1: {name}")
            elif 'S2A' in name or 'S2B' in name:
                res = process_sentinel2(safe_path)
                if res:
                    np.savez(os.path.join(PROCESSED_DIR, name + ".npz"), **res)
                    print(f"Saved Cropped S2: {name}")
                    
        except Exception as e:
            # print(f"Error: {e}") 
            import traceback
            traceback.print_exc()