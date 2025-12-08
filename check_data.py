import numpy as np
import matplotlib.pyplot as plt
import glob
import os

PROCESSED_DIR = "./processed_tensors"

def visualize_s1(npz_path):
    print(f"Visualizing {os.path.basename(npz_path)}...")
    data = np.load(npz_path)
    
    # Check keys
    print(f"  Keys found: {list(data.keys())}")
    
    if 'sigma0_vv' not in data:
        print("  Not a Sentinel-1 file or missing VV band.")
        return

    # Load Data
    vv = data['sigma0_vv']
    vh = data['sigma0_vh'] if 'sigma0_vh' in data else None
    inc = data['incidence']
    
    # Convert Linear to dB for visualization: 10 * log10(x)
    # We add a tiny epsilon (1e-6) to avoid log(0)
    vv_db = 10 * np.log10(vv + 1e-6)
    if vh is not None:
        vh_db = 10 * np.log10(vh + 1e-6)
        
    # --- PLOTTING ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 1. VV Band (Structure + Moisture)
    im1 = axes[0].imshow(vv_db, cmap='gray', vmin=-25, vmax=0)
    axes[0].set_title("Calibrated VV Backscatter (dB)")
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    
    # 2. VH Band (Volume/Biomass)
    if vh is not None:
        im2 = axes[1].imshow(vh_db, cmap='gray', vmin=-30, vmax=-5)
        axes[1].set_title("Calibrated VH Backscatter (dB)")
        plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
        
    # 3. Incidence Angle (The Physics Layer)
    # This should look like a smooth gradient from left to right (or right to left)
    im3 = axes[2].imshow(inc, cmap='viridis')
    axes[2].set_title("Incidence Angle Map (Deg)")
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.show() # Or plt.savefig(f"{npz_path}.png")

if __name__ == "__main__":
    files = glob.glob(os.path.join(PROCESSED_DIR, "*.npz"))
    
    # Find the first S1 file
    s1_files = [f for f in files if 'S1' in f]
    
    if s1_files:
        visualize_s1(s1_files[0])
    else:
        print("No S1 npz files found. Did you run prepare_tensors.py?")