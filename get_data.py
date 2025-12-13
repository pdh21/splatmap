
import requests
import json
import os
import urllib.parse
from shapely.geometry import box

# --- 1. CONFIGURATION ---
USERNAME = 'petedonhurley@gmail.com'
PASSWORD = 'M9$==LXeh=eJE=r'

# Same ROI and Dates
ROI_BBOX = [0.10322993470157649,50.75644860773861,0.21181556110448174,50.82204416145316]  # (min_lon, min_lat, max_lon, max_lat)
DATE_START = "2024-06-01T00:00:00.000Z"
DATE_END = "2024-07-01T00:00:00.000Z"
DOWNLOAD_FOLDER = "./raw_satellite_data"

# --- 2. AUTHENTICATION HELPER ---
def get_access_token(username, password):
    """
    CDSE uses OpenID Connect. We need to trade username/pass for a Token.
    """
    token_url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    data = {
        "client_id": "cdse-public",
        "username": username,
        "password": password,
        "grant_type": "password",
    }
    response = requests.post(token_url, data=data)
    response.raise_for_status()
    return response.json()["access_token"]

# --- 3. ODATA SEARCH HELPER ---
def search_catalogue(token, collection, roi_bbox, date_start, date_end, extra_filters=""):
    """
    Searches the OData API.
    collection: 'SENTINEL-1' or 'SENTINEL-2'
    """
    catalogue_url = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
    
    # Create the WKT Polygon from BBox
    roi_geom = box(*roi_bbox)
    wkt = roi_geom.wkt
    
    # Build the OData $filter string
    # Syntax: ContentDate/Start gt ... and OData.CSC.Intersects(...)
    filter_str = (
        f"Collection/Name eq '{collection}' and "
        f"ContentDate/Start ge {date_start} and "
        f"ContentDate/Start le {date_end} and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;{wkt}')"
    )
    
    if extra_filters:
        filter_str += f" and {extra_filters}"
        
    # Full URL with encoded parameters
    query_params = {
        "$filter": filter_str,
        "$top": 3,  # Limit results to 3 for testing
        "$orderby": "ContentDate/Start asc"
    }
    
    headers = {"Authorization": f"Bearer {token}"}
    
    print(f"Searching {collection}...")
    response = requests.get(catalogue_url, params=query_params, headers=headers)
    
    if response.status_code != 200:
        print(f"Error: {response.text}")
        return []
        
    return response.json().get('value', [])

# --- 4. DOWNLOAD HELPER ---
def download_product(token, product_id, product_name):
    """
    Downloads the product as a ZIP file.
    """
    download_url = f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({product_id})/$value"
    filepath = os.path.join(DOWNLOAD_FOLDER, f"{product_name}.zip")
    
    if os.path.exists(filepath):
        print(f"Skipping {product_name}, already exists.")
        return

    print(f"Downloading {product_name}...")
    headers = {"Authorization": f"Bearer {token}"}
    
    # Stream download to avoid memory explosion
    with requests.get(download_url, headers=headers, stream=True) as r:
        r.raise_for_status()
        with open(filepath, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    print(f"Finished {product_name}")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    if not os.path.exists(DOWNLOAD_FOLDER):
        os.makedirs(DOWNLOAD_FOLDER)

    print("--- 1. Authenticating ---")
    try:
        access_token = get_access_token(USERNAME, PASSWORD)
        print("Authentication Successful.")
    except Exception as e:
        print(f"Auth Failed: {e}")
        exit()

    print("\n--- 2. Searching Sentinel-1 (GRD) ---")
    # Attributes: productType=GRD, sensorOperationalMode=IW, polarisationChannels=VV&VH
    # Note: OData attributes filter relies on parsing attributes. 
    # For simplicity, we search generic S1 and filter manually or add detailed filters.
    # CDSE Specific Filter for S1 Attributes:
    s1_filter = "Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and att/Value eq 'GRD')"
    
    s1_products = search_catalogue(access_token, "SENTINEL-1", ROI_BBOX, DATE_START, DATE_END, s1_filter)
    print(f"Found {len(s1_products)} S1 Products.")

    print("\n--- 3. Searching Sentinel-2 (L2A) ---")
    # Filter for L2A products and cloud cover < 30%
    # Note: Cloud cover is stored in Attributes
    s2_filter = (
        "Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and att/Value eq 'S2MSI2A') and "
        "Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover' and att/Value lt 30.0)"
    )
    
    s2_products = search_catalogue(access_token, "SENTINEL-2", ROI_BBOX, DATE_START, DATE_END, s2_filter)
    print(f"Found {len(s2_products)} S2 Products.")

    print("\n--- 4. Downloading Data ---")
    # Download S1
    for p in s1_products:
        download_product(access_token, p['Id'], p['Name'])
        
    # Download S2
    for p in s2_products:
        download_product(access_token, p['Id'], p['Name'])
        
    print("\n--- Done ---")