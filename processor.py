import os
import zipfile
import glob
import numpy as np
import rasterio
import xmltodict
from scipy.interpolate import RegularGridInterpolator

# --- CONFIGURATION ---
RAW_DATA_DIR = "./raw_satellite_data"
PROCESSED_DIR = "./processed_tensors"
os.makedirs(PROCESSED_DIR, exist_ok=True)

# --- HELPER FUNCTIONS ---

def find_and_unzip(zip_path, extract_to):
    """
    Robust unzip that finds the .SAFE folder anywhere by looking for manifest.safe.
    """
    expected_folder = os.path.basename(zip_path).replace('.zip', '')
    potential_path = os.path.join(extract_to, expected_folder)
    
    # 1. Quick Check: Is it already extracted?
    if os.path.exists(os.path.join(potential_path, 'manifest.safe')):
        print(f"Found existing product: {expected_folder}")
        return potential_path
    
    # 2. Unzip
    print(f"Unzipping: {zip_path}")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
            
        # 3. Search for manifest.safe to find the true root
        # (Handles cases where zip contains a nested folder or double folders)
        manifests = glob.glob(os.path.join(extract_to, '**', 'manifest.safe'), recursive=True)
        if not manifests:
            # Case-insensitive fallback
            for root, dirs, files in os.walk(extract_to):
                for f in files:
                    if f.lower() == 'manifest.safe':
                        manifests.append(os.path.join(root, f))
        
        # Filter for the one related to our zip
        target_manifest = None
        zip_base = os.path.basename(zip_path).split('.')[0]
        
        for m in manifests:
            if zip_base in m:
                target_manifest = m
                break
        
        if not target_manifest and manifests:
            # Fallback: take the most recently created one in the extract folder
            target_manifest = manifests[0]
            
        if target_manifest:
            return os.path.dirname(target_manifest)
        
        return potential_path
            
    except zipfile.BadZipFile:
        print(f"  Error: Corrupt zip file {zip_path}")
        return None

def find_file_recursive(root_dir, search_pattern):
    """Case-insensitive recursive search for a filename pattern."""
    matches = []
    for root, dirs, files in os.walk(root_dir):
        for filename in files:
            # match pattern manually (simple 'in' check or glob logic)
            # We assume search_pattern is like '*.xml' or substring
            if search_pattern.replace('*', '') in filename:
                matches.append(os.path.join(root, filename))
    return matches

# --- SENTINEL-1 PROCESSOR (PHYSICS ENABLED) ---

def process_sentinel1(safe_folder):
    """
    Extracts S1 GRD and applies SNAP-Grade Radiometric Calibration.
    Robust against XML attribute variations.
    """
    if safe_folder is None or not os.path.exists(safe_folder): 
        return None
        
    print(f"Processing Sentinel-1: {os.path.basename(safe_folder)}")
    
    # 1. Define paths
    annotation_dir = os.path.join(safe_folder, 'annotation')
    calibration_dir = os.path.join(safe_folder, 'annotation', 'calibration')
    measurement_dir = os.path.join(safe_folder, 'measurement')
    
    # Robust search for folders
    if not os.path.exists(annotation_dir):
        for root, dirs, files in os.walk(safe_folder):
            if 'annotation' in dirs:
                annotation_dir = os.path.join(root, 'annotation')
                if os.path.exists(os.path.join(annotation_dir, 'calibration')):
                    calibration_dir = os.path.join(annotation_dir, 'calibration')
            if 'measurement' in dirs:
                measurement_dir = os.path.join(root, 'measurement')

    # 2. Find XMLs
    ann_candidates = glob.glob(os.path.join(annotation_dir, '*.xml'))
    cal_candidates = glob.glob(os.path.join(calibration_dir, '*.xml'))
    
    ann_xml = None
    cal_xml = None
    
    for x in ann_candidates:
        fname = os.path.basename(x).lower()
        if 'vv' in fname and 'calibration' not in fname:
            ann_xml = x
            break
            
    for x in cal_candidates:
        fname = os.path.basename(x).lower()
        if 'calibration' in fname and 'vv' in fname:
            cal_xml = x
            break
            
    if not ann_xml or not cal_xml:
        print(f"  WARNING: Missing metadata.")
        return None
        
    print(f"  Geometry: {os.path.basename(ann_xml)}")
    print(f"  Physics:  {os.path.basename(cal_xml)}")

    # 3. Build Angle Interpolator (Annotation XML)
    try:
        with open(ann_xml, 'rb') as f:
            meta_ann = xmltodict.parse(f)
        
        product_root = meta_ann['product']
        
        # Robust Path Logic for Grid
        if 'geolocationGrid' in product_root:
            grid_node = product_root['geolocationGrid']
        elif 'generalAnnotation' in product_root:
            grid_node = product_root['generalAnnotation']['geolocationGrid']
        else:
            raise KeyError("Could not find geolocationGrid")

        if 'geolocationGridPointList' in grid_node:
            point_list_node = grid_node['geolocationGridPointList']
        else:
            point_list_node = grid_node

        grid_points = point_list_node['geolocationGridPoint']
        
        lines = [int(p['line']) for p in grid_points]
        pixels = [int(p['pixel']) for p in grid_points]
        angles = [float(p['incidenceAngle']) for p in grid_points]
        
        u_lines = sorted(list(set(lines)))
        u_pixels = sorted(list(set(pixels)))
        
        angle_grid = np.array(angles).reshape(len(u_lines), len(u_pixels))
        angle_interp = RegularGridInterpolator((u_lines, u_pixels), angle_grid, bounds_error=False, fill_value=None)
        
    except Exception as e:
        print(f"  Error parsing Angle Grid: {e}")
        return None

    # 4. Build Calibration Interpolator (Calibration XML)
    try:
        with open(cal_xml, 'rb') as f:
            meta_cal = xmltodict.parse(f)
            
        # Handle 'List' wrapper or direct access
        cal_root = meta_cal['calibration']
        if 'calibrationVectorList' in cal_root:
            cal_vectors = cal_root['calibrationVectorList']['calibrationVector']
        else:
            cal_vectors = cal_root['calibrationVector']
        
        c_lines = []
        c_pixels = []
        c_sigmas = []
        
        for vec in cal_vectors:
            c_lines.append(int(vec['line']))
            
            # --- FIX: ROBUST STRING EXTRACTION ---
            # If attributes exist (count=".."), value is in ['#text']
            # If no attributes, value is just the string.
            
            # 1. Parse 'pixel'
            pixel_raw = vec['pixel']
            if isinstance(pixel_raw, dict) and '#text' in pixel_raw:
                pixel_str = pixel_raw['#text']
            else:
                pixel_str = pixel_raw
                
            # 2. Parse 'sigmaNought'
            sigma_raw = vec['sigmaNought']
            if isinstance(sigma_raw, dict) and '#text' in sigma_raw:
                sigma_str = sigma_raw['#text']
            else:
                sigma_str = sigma_raw

            # Now safe to split
            if not c_pixels:
                c_pixels = [int(x) for x in pixel_str.split()]
            
            vals = [float(x) for x in sigma_str.split()]
            c_sigmas.append(vals)
            
        c_sigmas = np.array(c_sigmas)
        cal_interp = RegularGridInterpolator((c_lines, c_pixels), c_sigmas, bounds_error=False, fill_value=None)
        
    except Exception as e:
        print(f"  Error parsing Calibration Grid: {e}")
        # import traceback; traceback.print_exc()
        return None

    # 5. Process Measurement TIFFs
    tiffs = glob.glob(os.path.join(measurement_dir, '*.tiff'))
    if not tiffs: tiffs = glob.glob(os.path.join(measurement_dir, '*.tif'))
    
    s1_data = {}
    
    for tiff in tiffs:
        fname = os.path.basename(tiff).lower()
        if '-vv-' in fname: pol = 'vv'
        elif '-vh-' in fname: pol = 'vh'
        else: continue 
            
        with rasterio.open(tiff) as src:
            dn = src.read(1).astype(np.float32)
            height, width = dn.shape
            
            y = np.arange(0, height)
            x = np.arange(0, width)
            # Memory check: Standard S1 is fine, huge mosaics might need block processing
            Y, X = np.meshgrid(y, x, indexing='ij')

            # Interpolate Angle Map
            if 'incidence' not in s1_data:
                print("  Interpolating Incidence Angles...")
                s1_data['incidence'] = angle_interp((Y, X)).astype(np.float32)

            # Interpolate Calibration Vector
            print(f"  Calibrating {pol.upper()} band...")
            cal_vector_map = cal_interp((Y, X)).astype(np.float32)
            
            cal_vector_map[cal_vector_map == 0] = 1.0 
            sigma0 = (dn ** 2) / (cal_vector_map ** 2)
            
            s1_data[f'sigma0_{pol}'] = sigma0
            s1_data['transform'] = src.transform
            s1_data['crs'] = src.crs

    return s1_data

# --- SENTINEL-2 PROCESSOR ---

def process_sentinel2(safe_folder):
    """
    Extracts 10m and 20m bands separately.
    """
    if safe_folder is None or not os.path.exists(safe_folder): 
        return None
        
    print(f"Processing Sentinel-2: {os.path.basename(safe_folder)}")
    
    # Robust search for GRANULE folder
    granule_glob = glob.glob(os.path.join(safe_folder, 'GRANULE', '*'))
    if not granule_glob:
        # Recursive fallback
        granule_glob = glob.glob(os.path.join(safe_folder, '**', 'GRANULE', '*'), recursive=True)
        
    if not granule_glob:
        print(f"  WARNING: No GRANULE folder found.")
        return None
        
    granule_dir = granule_glob[0]
    img_dir = os.path.join(granule_dir, 'IMG_DATA')
    
    s2_data = {'10m': [], '20m': []}
    
    # Determine structure (Nested R10m vs Flat)
    r10_path = os.path.join(img_dir, 'R10m')
    search_path_10m = r10_path if os.path.exists(r10_path) else img_dir

    # 1. Load 10m Bands (B2, B3, B4, B8)
    bands_10m = ['B02', 'B03', 'B04', 'B08']
    for b in bands_10m:
        # Search recursively in the image folder for the band
        paths = glob.glob(os.path.join(search_path_10m, f"*_{b}_*.jp2"))
        if not paths: paths = glob.glob(os.path.join(search_path_10m, f"**/*_{b}_*.jp2"), recursive=True)
            
        if paths:
            with rasterio.open(paths[0]) as src:
                # Normalize to 0-1 Reflectance
                s2_data['10m'].append(src.read(1).astype(np.float32) / 10000.0)
                if 'transform' not in s2_data:
                    s2_data['transform'] = src.transform
                    s2_data['crs'] = src.crs

    # 2. Load 20m Bands (B5, B6, B7, B8A, B11, B12)
    r20_path = os.path.join(img_dir, 'R20m')
    search_path_20m = r20_path if os.path.exists(r20_path) else img_dir
    
    bands_20m = ['B05', 'B06', 'B07', 'B8A', 'B11', 'B12']
    for b in bands_20m:
        paths = glob.glob(os.path.join(search_path_20m, f"*_{b}_*.jp2"))
        if not paths: paths = glob.glob(os.path.join(search_path_20m, f"**/*_{b}_*.jp2"), recursive=True)

        if paths:
            with rasterio.open(paths[0]) as src:
                s2_data['20m'].append(src.read(1).astype(np.float32) / 10000.0)

    # Stack
    if s2_data['10m']: s2_data['10m'] = np.stack(s2_data['10m']) 
    if s2_data['20m']: s2_data['20m'] = np.stack(s2_data['20m']) 
    
    if len(s2_data['10m']) == 0:
        print("  WARNING: No 10m bands found.")
        return None

    return s2_data

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    zips = glob.glob(os.path.join(RAW_DATA_DIR, "*.zip"))
    print(f"Found {len(zips)} zip files.")
    
    for z in zips:
        try:
            # 1. Unzip / Locate
            safe_path = find_and_unzip(z, RAW_DATA_DIR)
            
            if safe_path is None:
                continue
            
            name_check = os.path.basename(safe_path)
            
            # 2. Process based on Sensor
            if 'S1A' in name_check or 'S1B' in name_check:
                s1_tensor = process_sentinel1(safe_path)
                if s1_tensor:
                    out_name = os.path.join(PROCESSED_DIR, os.path.basename(safe_path) + ".npz")
                    np.savez(out_name, **s1_tensor)
                    print(f"Saved S1 Tensor -> {out_name}")
                
            elif 'S2A' in name_check or 'S2B' in name_check:
                s2_tensor = process_sentinel2(safe_path)
                if s2_tensor:
                    out_name = os.path.join(PROCESSED_DIR, os.path.basename(safe_path) + ".npz")
                    np.savez(out_name, **s2_tensor)
                    print(f"Saved S2 Tensor -> {out_name}")
                    
        except Exception as e:
            print(f"Global Error processing {z}: {e}")
            # print(traceback.format_exc()) # Uncomment for deep debugging