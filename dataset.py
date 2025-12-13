import torch
import numpy as np
import glob
import os
from scipy.spatial.transform import Rotation

class HydroSplatDataset:
    def __init__(self, processed_dir, device='cuda'):
        self.device = device
        self.processed_dir = processed_dir
        
        # 1. Load Tensors
        self.s1_data = self._load_s1()
        self.s2_data = self._load_s2()
        
        # 2. Check Alignment
        # If S1 is Descending (East is West), we flip it to match S2 (North Up)
        if self._check_if_flipped(self.s1_data):
            print("  Aligning Sentinel-1 (Flipping East/West)...")
            self.s1_data = self._flip_s1(self.s1_data)
            
        # 3. Define World Center (Center of S2 Image)
        h, w = self.s2_data['rgb'].shape[1:]
        self.H, self.W = h, w
        self.world_center_latlon = self._get_center_latlon(self.s2_data['transform'], h, w)
        print(f"  World Center: {self.world_center_latlon}")
        
        # 4. Create Virtual Cameras
        self.cameras = self._create_cameras()

    def _load_s1(self):
        # Find first S1 file
        f = glob.glob(os.path.join(self.processed_dir, "*S1*.npz"))[0]
        data = np.load(f)
        
        # Convert to Torch
        return {
            'vv': torch.from_numpy(data['sigma0_vv']).to(self.device),
            'vh': torch.from_numpy(data['sigma0_vh']).to(self.device) if 'sigma0_vh' in data else None,
            'incidence': torch.from_numpy(data['incidence']).to(self.device),
            'transform': data['transform']
        }

    def _load_s2(self):
        f = glob.glob(os.path.join(self.processed_dir, "*S2*.npz"))[0]
        data = np.load(f)
        
        # Grab 10m bands (B2, B3, B4) -> RGB
        # Shape in npz is (4, H, W) -> B, G, R, NIR
        # We want RGB for rendering -> Indices 2, 1, 0
        bands = torch.from_numpy(data['10m']).to(self.device)
        rgb = bands[[2, 1, 0], :, :] # R, G, B
        
        # Grab NIR for physics
        nir = bands[3, :, :]
        
        return {
            'rgb': rgb,
            'nir': nir,
            'transform': data['transform']
        }

    def _check_if_flipped(self, s1_data):
        # Heuristic: Check the affine transform.
        # If pixel width (transform[0]) is negative, or if visual inspection showed it.
        # For Sentinel-1 GRD Descending, the raw pixels often read East-to-West.
        # We'll assume YES based on your observation, or you can check transform[0] < 0.
        return True # Forcing true based on your "East is West" observation

    def _flip_s1(self, data):
        # We must flip ALL spatial tensors
        data['vv'] = torch.flip(data['vv'], dims=[-1]) # Flip Width
        if data['vh'] is not None:
            data['vh'] = torch.flip(data['vh'], dims=[-1])
        data['incidence'] = torch.flip(data['incidence'], dims=[-1])
        return data

    def _get_center_latlon(self, transform, h, w):
        # Affine: x = a*col + b*row + c
        # Center pixel
        c_col, c_row = w / 2, h / 2
        # Note: transform is usually a tuple of 6 or 9 in rasterio
        # We assume standard GDAL [c, a, b, f, d, e] 
        # But npz stores it as matrix sometimes. Let's assume standard affine.
        # Simplification: Just return (0,0) for local coordinates
        return (0.0, 0.0)

    def _create_cameras(self):
        """
        Creates gsplat-compatible camera dictionaries.
        We place a camera directly overhead (Bird's Eye View).
        """
        cameras = []
        
        # 1. Intrinsics (Orthographic-like)
        # We simulate a camera far away with narrow FOV to approximate Orthographic
        focal_length = 5000.0 
        fov_x = 2 * np.arctan(self.W / (2 * focal_length))
        fov_y = 2 * np.arctan(self.H / (2 * focal_length))
        
        # 2. Extrinsics (Look Down)
        # Position: Center of Image, High Up
        cam_center = torch.tensor([self.W/2, self.H/2, -5000.0], device=self.device)
        
        # Rotation: Identity (looking down +Z or -Z depending on coord system)
        # gsplat expects World-to-Camera (viewmtx)
        # Let's assume standard Identity for overhead
        viewmtx = torch.eye(4, device=self.device)
        viewmtx[:3, 3] = -cam_center[:3] # Translation
        
        # Projection Matrix (Perspective)
        projmtx = self._get_projection_matrix(self.W, self.H, fov_x, fov_y).to(self.device)
        
        # S2 Camera
        cameras.append({
            'type': 's2',
            'viewmtx': viewmtx,
            'projmtx': projmtx,
            'height': self.H,
            'width': self.W,
            'image': self.s2_data['rgb'], # Ground Truth
            'fov_x': fov_x,
            'fov_y': fov_y
        })
        
        # S1 Camera (Same View, Different Truth)
        cameras.append({
            'type': 's1',
            'viewmtx': viewmtx,
            'projmtx': projmtx,
            'height': self.H,
            'width': self.W,
            'image': self.s1_data['vv'], # Ground Truth
            'incidence': self.s1_data['incidence'], # PHYSICS INPUT
            'fov_x': fov_x,
            'fov_y': fov_y
        })
        
        return cameras

    def _get_projection_matrix(self, W, H, fov_x, fov_y, znear=0.01, zfar=10000.0):
        # Standard OpenGL Projection Matrix construction
        tan_half_fov_x = np.tan(fov_x / 2)
        tan_half_fov_y = np.tan(fov_y / 2)
        
        top = tan_half_fov_y * znear
        bottom = -top
        right = tan_half_fov_x * znear
        left = -right
        
        P = torch.zeros(4, 4)
        P[0, 0] = 2.0 * znear / (right - left)
        P[1, 1] = 2.0 * znear / (top - bottom)
        P[0, 2] = (right + left) / (right - left)
        P[1, 2] = (top + bottom) / (top - bottom)
        P[3, 2] = -1.0
        P[2, 2] = -(zfar + znear) / (zfar - znear)
        P[2, 3] = -(2.0 * zfar * znear) / (zfar - znear)
        return P