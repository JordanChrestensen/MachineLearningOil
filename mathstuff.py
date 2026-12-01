"""
State 3 Simulator: SegFormer Oil Spill Detection & DJI XMP Pixel-to-GPS Projection.

This desktop application loads aerial drone imagery, runs semantic segmentation
using a fine-tuned SegFormer model to detect oil spills, extracts DJI XMP/EXIF
telemetry, and projects target pixels (or full spill contours) onto real-world
GPS coordinates and an interactive Folium satellite map.
"""

import math
import os
import re
import tempfile
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import ExifTags, Image, ImageTk
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

# Folium is optional; the app still runs without it, but satellite map export will be disabled.
try:
    import folium
except ImportError:
    folium = None

# =============================================================================
# GLOBAL CONSTANTS & CONFIGURATION
# =============================================================================

# WGS84 equatorial Earth radius in meters (used for flat-earth local GPS offsets)
EARTH_RADIUS_M = 6378137.0

# Default local directory containing the saved Hugging Face SegFormer model weights
DEFAULT_MODEL_DIR = "./segformer-oil-spill-final"

# 5x5 elliptical kernel used for morphological opening to remove small noise specks in masks
MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# Camera sensor presets: (Horizontal FOV deg, Vertical FOV deg, Base 35mm-equivalent focal length)
CAMERA_PRESETS = {
    "Phantom 4 Pro V2 (3:2 Photo)": (73.74, 53.13, 24.0),
    "Phantom 4 Pro V2 (16:9 Video)": (73.74, 45.75, 24.0),
}

# Fallback telemetry used if an uploaded image does not contain embedded DJI XMP metadata
DEFAULT_XMP = {
    "lat": 47.1223543,
    "lon": -88.5828331,
    "rel_alt": 67.10,       # Altitude relative to takeoff point (meters)
    "gimbal_pitch": -18.70, # -90 deg = straight down (nadir), 0 deg = horizon
    "gimbal_yaw": -97.40,   # Heading in degrees (-180 to 180; 0 = North, 90 = East)
}

# Regex patterns for extracting numeric telemetry values from raw DJI XMP XML blocks
XMP_TAGS = {
    "lat": r'drone-dji:GpsLatitude="([^"]+)"',
    "lon": r'drone-dji:GpsLongitude="([^"]+)"',
    "rel_alt": r'drone-dji:RelativeAltitude="([^"]+)"',
    "gimbal_pitch": r'drone-dji:GimbalPitchDegree="([^"]+)"',
    "gimbal_yaw": r'drone-dji:GimbalYawDegree="([^"]+)"',
}


# =============================================================================
# METADATA PARSING & IMAGE GEOMETRY UTILITIES
# =============================================================================

def parse_dji_xmp(filepath):
    """
    Scan a binary image file for an embedded DJI XMP metadata block and extract
    GPS coordinates, relative altitude, and gimbal orientation.

    Returns:
        dict or None: Dictionary of parsed float values, or None if no XMP block exists.
    """
    with open(filepath, "rb") as f:
        data = f.read()

    # Locate the raw XML packet boundaries inside the binary file
    start = data.find(b"<x:xmpmeta")
    end = data.find(b"</x:xmpmeta>")
    if start == -1 or end == -1:
        return None

    # Decode the XML slice (12 == len(b"</x:xmpmeta>"))
    xmp_str = data[start : end + 12].decode("utf-8", errors="ignore")
    parsed = {}
    for key, pattern in XMP_TAGS.items():
        m = re.search(pattern, xmp_str)
        if m:
            parsed[key] = float(m.group(1))
    return parsed or None


def get_zoom_factor(filepath, base_35mm_focal=24.0):
    """
    Estimate the effective camera zoom factor from standard EXIF metadata.
    Checks DigitalZoomRatio first, then falls back to comparing the 35mm-equivalent
    focal length against the camera's base wide-angle focal length.

    Returns:
        float: Zoom multiplier (defaults to 1.0 if unavailable or unreadable).
    """
    try:
        with Image.open(filepath) as img:
            exif = img.getexif()
            if not exif:
                return 1.0

            # Map numeric EXIF tag IDs to human-readable names
            tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}

            dz = tags.get("DigitalZoomRatio")
            if dz is not None and float(dz) > 0:
                return float(dz)

            fl_35 = tags.get("FocalLengthIn35mmFilm")
            if fl_35 is not None and float(fl_35) > 0:
                return float(fl_35) / base_35mm_focal
    except Exception:
        pass
    return 1.0


def find_spill_center(mask):
    """
    Find the largest detected oil spill contour and compute its 'thickest' interior
    point using the Euclidean Distance Transform (pole of inaccessibility).

    This is preferred over a simple centroid because concave or C-shaped spills
    can have a centroid that falls outside the actual oil.

    Returns:
        tuple: (largest_contour, (center_x, center_y), max_radius_px)
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, 0.0

    # Isolate only the largest contiguous spill region
    largest = max(contours, key=cv2.contourArea)
    clean_mask = np.zeros_like(mask)
    cv2.drawContours(clean_mask, [largest], -1, 255, cv2.FILLED)

    # Distance transform assigns each foreground pixel its distance to the nearest zero pixel.
    # The global maximum is the center of the largest inscribed circle inside the spill.
    dist = cv2.distanceTransform(clean_mask, cv2.DIST_L2, 5)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)
    return largest, max_loc, max_val


def pixel_to_gps(u, v, img_w, img_h, lat, lon, alt_m, pitch_deg, yaw_deg, hfov_deg, vfov_deg, zoom=1.0):
    """
    Project a 2D image pixel (u, v) onto a flat ground plane to compute its
    real-world GPS coordinates using a pinhole camera model.

    Assumes:
        - Flat terrain at the drone's takeoff elevation (relative altitude = alt_m).
        - Zero camera roll (gimbal-stabilized horizon).
        - Pitch = -90 deg is straight down; 0 deg is level with the horizon.
        - Yaw = 0 deg is True North; +90 deg is East.

    Returns:
        dict or None: Offsets (pixels, camera-frame meters, N/E meters), ground distance,
                      and target (lat, lon). Returns None if the ray points at/above the horizon.
    """
    # Convert pixel coordinates to centered image-plane offsets (right = +dx, up = +dy)
    dx = float(u) - img_w / 2.0
    dy = img_h / 2.0 - float(v)

    # Compute pinhole focal lengths in pixels, scaled by the zoom factor
    zoom = max(float(zoom), 0.1)
    fx = (img_w / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))) * zoom
    fy = (img_h / (2.0 * math.tan(math.radians(vfov_deg) / 2.0))) * zoom

    # Construct the 3D camera ray in a Forward-Right-Up (FRU) frame,
    # rotated downward by gimbal pitch angle alpha = -pitch_deg
    alpha = math.radians(-pitch_deg)
    sin_a, cos_a = math.sin(alpha), math.cos(alpha)
    f_ray = cos_a + (dy / fy) * sin_a   # Forward component
    r_ray = dx / fx                     # Right component
    u_ray = -sin_a + (dy / fy) * cos_a  # Up component

    # If the Up component is >= 0, the ray points at or above the horizon and never hits the ground
    if u_ray >= -1e-6:
        return None

    # Intersect the ray with the ground plane at z = -alt_m
    t = -alt_m / u_ray
    forward_m = t * f_ray
    right_m = t * r_ray

    # Rotate horizontal camera-frame offsets (Forward, Right) by gimbal yaw into (North, East)
    psi = math.radians(yaw_deg)
    sin_p, cos_p = math.sin(psi), math.cos(psi)
    north_m = forward_m * cos_p - right_m * sin_p
    east_m = forward_m * sin_p + right_m * cos_p

    # Convert local meter offsets into latitude/longitude deltas using spherical approximation
    d_lat = math.degrees(north_m / EARTH_RADIUS_M)
    d_lon = math.degrees(east_m / (EARTH_RADIUS_M * math.cos(math.radians(lat))))

    return {
        "dx": dx,
        "dy": dy,
        "forward_m": forward_m,
        "right_m": right_m,
        "north_m": north_m,
        "east_m": east_m,
        "dist_m": math.hypot(north_m, east_m),
        "target_lat": lat + d_lat,
        "target_lon": lon + d_lon,
    }


def warp_image_to_map(
    image_bgr, lat, lon, alt_m, pitch_deg, yaw_deg, hfov_deg, vfov_deg,
    zoom=1.0, min_down_ray=-0.12, max_dim=1024
):
    """
    Georeference and perspective-warp an oblique drone photo into a top-down,
    north-up transparent PNG suitable for Folium's ImageOverlay.

    Args:
        min_down_ray (float): Minimum downward ray component allowed at the top of the crop.
                              Cuts off sky and shallow-angle horizon pixels that would stretch
                              to infinity during perspective warping.
        max_dim (int): Maximum width or height (in pixels) of the warped output PNG.

    Returns:
        tuple: (path_to_temp_png, [[min_lat, min_lon], [max_lat, max_lon]]) or (None, None).
    """
    h, w = image_bgr.shape[:2]
    zoom = max(float(zoom), 0.1)
    fy = (h / (2.0 * math.tan(math.radians(vfov_deg) / 2.0))) * zoom
    alpha = math.radians(-pitch_deg)

    # Calculate the highest image row (v_top) whose ray still points steeply enough downward
    if abs(math.cos(alpha)) < 1e-6:
        # Camera is pointing straight down (pitch == -90 deg), so the entire frame is valid
        v_top = 0.0
    else:
        v_top = max(0.0, h / 2.0 - fy * (math.sin(alpha) + min_down_ray) / math.cos(alpha))

    # Abort if almost the entire image is above the cutoff
    if v_top >= h - 2:
        return None, None

    # Define the 4 corners of the valid ground-facing trapezoid in source image coordinates
    src_pts = np.array([
        [0.0, v_top],          # Top-left
        [w - 1.0, v_top],      # Top-right
        [w - 1.0, h - 1.0],    # Bottom-right
        [0.0, h - 1.0],        # Bottom-left
    ], dtype=np.float32)

    # Project each of the 4 image corners to real-world GPS coordinates
    gps_corners = []
    for u, v in src_pts:
        res = pixel_to_gps(u, v, w, h, lat, lon, alt_m, pitch_deg, yaw_deg, hfov_deg, vfov_deg, zoom=zoom)
        if res is None:
            return None, None
        gps_corners.append((res["target_lat"], res["target_lon"]))

    # Compute the geographic bounding box enclosing the projected footprint
    lats, lons = zip(*gps_corners)
    min_lat, max_lat = min(lats), max(lats)
    min_lon, max_lon = min(lons), max(lons)

    lat_span = max_lat - min_lat
    lon_span = max_lon - min_lon
    if lat_span <= 1e-9 or lon_span <= 1e-9:
        return None, None

    # Size the output PNG so its pixel aspect ratio matches true ground distances (cos(lat) correction)
    aspect = (lon_span * math.cos(math.radians(lat))) / lat_span
    if aspect >= 1.0:
        out_w, out_h = max_dim, max(64, int(max_dim / aspect))
    else:
        out_w, out_h = max(64, int(max_dim * aspect)), max_dim

    # Map the 4 GPS corners into normalized pixel coordinates inside the output bounding box
    dst_pts = np.array([
        [(p_lon - min_lon) / lon_span * (out_w - 1), (max_lat - p_lat) / lat_span * (out_h - 1)]
        for p_lat, p_lon in gps_corners
    ], dtype=np.float32)

    # Convert to BGRA so pixels above v_top and outside the warped footprint are transparent
    bgra = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2BGRA)
    if int(v_top) > 0:
        bgra[: int(v_top), :, 3] = 0

    # Compute the 3x3 homography matrix and warp the image onto the north-up canvas
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(
        bgra, M, (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    # Save to the OS temp directory for Folium to reference
    tmp_png = os.path.join(tempfile.gettempdir(), "drone_overlay_warped.png")
    cv2.imwrite(tmp_png, warped)
    return tmp_png, [[min_lat, min_lon], [max_lat, max_lon]]


# =============================================================================
# MAIN TKINTER APPLICATION
# =============================================================================

class SpillSimApp:
    """Interactive desktop GUI for oil spill segmentation and pixel-to-GPS simulation."""

    def __init__(self, root):
        self.root = root
        self.root.title("State 3 Simulator - SegFormer + DJI XMP Pixel-to-GPS")
        self.root.geometry("1280x760")
        self.root.configure(bg="#1e1e1e")

        # Use GPU (CUDA) if available, otherwise fall back to CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None

        # Runtime state for the currently loaded image and segmentation results
        self.image_bgr = None       # Original loaded image in OpenCV BGR format
        self.prob_map = None        # Float32 array [H, W] of oil spill class probabilities (0..1)
        self.mask = None            # Binary uint8 mask (0 or 255) after thresholding & cleanup
        self.base_vis = None        # Cached image with mask overlay + crosshair for fast redraws
        self.auto_pt = None         # (x, y) target pixel from DistanceTransform
        self.auto_radius = 0.0      # Inscribed circle radius (px) at auto_pt
        self.coverage = 0.0         # Percentage of image pixels classified as oil
        self.manual_pt = None       # (x, y) user-clicked target pixel in manual mode
        self.display_scale = 1.0    # Scale factor mapping original image pixels to canvas pixels
        self.last_gps = ""          # Formatted "lat, lon" string for clipboard copy
        self.last_target_res = None # Full dictionary returned by pixel_to_gps()

        self._build_ui()

        # Automatically load the default model folder on startup if it exists
        if os.path.isdir(DEFAULT_MODEL_DIR):
            self.load_model(DEFAULT_MODEL_DIR)

    def _build_ui(self):
        """Construct the dark-mode two-column Tkinter layout (canvas on left, controls on right)."""
        # Left pane: resizable image display canvas
        left = tk.Frame(self.root, bg="#1e1e1e")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.canvas = tk.Canvas(left, bg="#111111", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        # Right pane: fixed-width control sidebar
        right = tk.Frame(self.root, bg="#252526", width=360)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 10), pady=10)
        right.pack_propagate(False)

        def add_label(text):
            tk.Label(
                right, text=text, bg="#252526", fg="#d4d4d4",
                anchor="w", font=("Segoe UI", 9, "bold")
            ).pack(fill=tk.X, padx=12, pady=(8, 2))

        # Top action buttons: model folder and image loader
        btn_row = tk.Frame(right, bg="#252526")
        btn_row.pack(fill=tk.X, padx=12, pady=(10, 4))
        tk.Button(
            btn_row, text="Load Model Folder", command=self.pick_model_dir,
            bg="#3c3c3c", fg="white", relief="flat"
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        tk.Button(
            btn_row, text="Load Drone Image", command=self.load_image,
            bg="#0e639c", fg="white", relief="flat"
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        # Model and XMP metadata status readouts
        self.status_lbl = tk.Label(
            right, text=f"Model: Not loaded ({self.device.type.upper()})",
            bg="#252526", fg="#ce9178", anchor="w", font=("Segoe UI", 8)
        )
        self.status_lbl.pack(fill=tk.X, padx=12, pady=(0, 2))

        self.xmp_lbl = tk.Label(
            right, text="XMP: Using pasted DJI defaults",
            bg="#252526", fg="#9cdcfe", anchor="w", font=("Segoe UI", 8)
        )
        self.xmp_lbl.pack(fill=tk.X, padx=12, pady=(0, 4))

        # Target selection mode toggle: automatic thickest-point vs manual canvas click
        self.mode_var = tk.StringVar(value="auto")
        mode_row = tk.Frame(right, bg="#252526")
        mode_row.pack(fill=tk.X, padx=12, pady=2)
        tk.Radiobutton(
            mode_row, text="Auto (DistanceTransform)", variable=self.mode_var, value="auto",
            command=self.update_sim, bg="#252526", fg="white", selectcolor="#1e1e1e"
        ).pack(side=tk.LEFT)
        tk.Radiobutton(
            mode_row, text="Manual Click", variable=self.mode_var, value="manual",
            command=self.update_sim, bg="#252526", fg="white", selectcolor="#1e1e1e"
        ).pack(side=tk.LEFT, padx=8)

        # Segmentation probability threshold slider
        self.conf_var = tk.DoubleVar(value=0.50)
        self._add_slider(right, "Oil Confidence Threshold", self.conf_var, 0.05, 0.95, 0.05, cmd=self.apply_threshold)

        # Camera FOV preset dropdown and manual HFOV/VFOV entry fields
        add_label("Camera Preset")
        self.preset_var = tk.StringVar(value="Phantom 4 Pro V2 (3:2 Photo)")
        preset_cb = ttk.Combobox(right, textvariable=self.preset_var, values=list(CAMERA_PRESETS.keys()), state="readonly")
        preset_cb.pack(fill=tk.X, padx=12)
        preset_cb.bind("<<ComboboxSelected>>", self.on_preset_change)

        fov_row = tk.Frame(right, bg="#252526")
        fov_row.pack(fill=tk.X, padx=12, pady=4)
        self.hfov_var = tk.StringVar(value="73.74")
        self.vfov_var = tk.StringVar(value="53.13")
        tk.Label(fov_row, text="HFOV:", bg="#252526", fg="#ccc").pack(side=tk.LEFT)
        tk.Entry(fov_row, textvariable=self.hfov_var, width=7, bg="#3c3c3c", fg="white", insertbackground="white").pack(side=tk.LEFT, padx=4)
        tk.Label(fov_row, text="VFOV:", bg="#252526", fg="#ccc").pack(side=tk.LEFT, padx=(8, 0))
        tk.Entry(fov_row, textvariable=self.vfov_var, width=7, bg="#3c3c3c", fg="white", insertbackground="white").pack(side=tk.LEFT, padx=4)

        # Drone GPS coordinate inputs and optional lock checkbox
        add_label("Drone Position (Lat, Lon)")
        coord_row = tk.Frame(right, bg="#252526")
        coord_row.pack(fill=tk.X, padx=12)
        self.lat_var = tk.StringVar(value=str(DEFAULT_XMP["lat"]))
        self.lon_var = tk.StringVar(value=str(DEFAULT_XMP["lon"]))
        tk.Entry(coord_row, textvariable=self.lat_var, width=14, bg="#3c3c3c", fg="white", insertbackground="white").pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        tk.Entry(coord_row, textvariable=self.lon_var, width=14, bg="#3c3c3c", fg="white", insertbackground="white").pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        self.lock_gps_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            right, text="Lock custom Lat/Lon (ignore image XMP GPS)", variable=self.lock_gps_var,
            bg="#252526", fg="#cccccc", selectcolor="#1e1e1e", anchor="w"
        ).pack(fill=tk.X, padx=12, pady=(4, 0))

        tk.Button(
            right, text="Apply Coords / FOV", command=self.update_sim,
            bg="#3c3c3c", fg="white", relief="flat"
        ).pack(fill=tk.X, padx=12, pady=6)

        # Telemetry simulation sliders (auto-populated from XMP when an image is loaded)
        self.alt_var = tk.DoubleVar(value=DEFAULT_XMP["rel_alt"])
        self.pitch_var = tk.DoubleVar(value=DEFAULT_XMP["gimbal_pitch"])
        self.yaw_var = tk.DoubleVar(value=DEFAULT_XMP["gimbal_yaw"])
        self.zoom_var = tk.DoubleVar(value=1.0)

        self._add_slider(right, "Relative Altitude (m)", self.alt_var, 1.0, 200.0, 0.1)
        self._add_slider(right, "Gimbal Pitch (deg, -90=Down, 0=Horizon)", self.pitch_var, -90.0, 0.0, 0.1)
        self._add_slider(right, "Gimbal Yaw (deg, 0=N, 90=E, -90=W)", self.yaw_var, -180.0, 180.0, 0.1)
        self._add_slider(right, "Zoom Factor (x)", self.zoom_var, 1.0, 10.0, 0.1)

        # Bottom controls: packed with side=BOTTOM before the expanding text box so they stay visible
        action_row = tk.Frame(right, bg="#252526")
        action_row.pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=(4, 10))
        tk.Button(
            action_row, text="Copy Target GPS", command=self.copy_gps,
            bg="#2e7d32", fg="white", relief="flat"
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        tk.Button(
            action_row, text="Open Satellite Map", command=self.open_satellite_map,
            bg="#1565c0", fg="white", relief="flat"
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        self.overlay_photo_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            right, text="Include warped photo on map", variable=self.overlay_photo_var,
            bg="#252526", fg="#cccccc", selectcolor="#1e1e1e", anchor="w"
        ).pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=(2, 0))

        # Monospace telemetry & projection output box
        add_label("Telemetry & Target Output")
        self.out_text = tk.Text(
            right, height=6, bg="#1e1e1e", fg="#9cdcfe",
            font=("Consolas", 9), relief="flat", padx=8, pady=6
        )
        self.out_text.pack(fill=tk.BOTH, expand=True, padx=12, pady=(2, 4))

    def _add_slider(self, parent, title, var, low, high, res, cmd=None):
        """Helper to create a labeled horizontal Tkinter slider bound to a DoubleVar."""
        tk.Label(
            parent, text=title, bg="#252526", fg="#d4d4d4",
            anchor="w", font=("Segoe UI", 9, "bold")
        ).pack(fill=tk.X, padx=12, pady=(5, 0))
        callback = cmd or (lambda _: self.update_sim())
        tk.Scale(
            parent, variable=var, from_=low, to=high, resolution=res, orient=tk.HORIZONTAL,
            bg="#252526", fg="white", troughcolor="#3c3c3c", highlightthickness=0, command=callback
        ).pack(fill=tk.X, padx=12)

    # -------------------------------------------------------------------------
    # MODEL & IMAGE LOADING
    # -------------------------------------------------------------------------

    def pick_model_dir(self):
        """Open a folder picker dialog to select a local SegFormer model directory."""
        folder = filedialog.askdirectory(title="Select SegFormer Model Folder (segformer-oil-spill-final)")
        if folder:
            self.load_model(folder)

    def load_model(self, model_dir):
        """Load the SegFormer image processor and weights onto the active PyTorch device."""
        self.status_lbl.config(text="Loading model...", fg="#dcdcaa")
        self.root.update()  # Force UI refresh before blocking on model load

        self.processor = SegformerImageProcessor.from_pretrained(model_dir)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_dir).to(self.device).eval()
        self.status_lbl.config(text=f"Model: {os.path.basename(model_dir)} ({self.device.type.upper()})", fg="#4ec9b0")

        # If an image is already loaded, immediately run segmentation with the new model
        if self.image_bgr is not None:
            self.run_inference()

    def load_image(self):
        """Prompt the user for a drone image, parse its EXIF/XMP metadata, and run inference."""
        if self.model is None:
            messagebox.showwarning("No Model", "Load your SegFormer model folder first.")
            return

        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif")])
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            return

        # Extract zoom factor from EXIF using the selected camera's base focal length
        _, _, base_focal = CAMERA_PRESETS[self.preset_var.get()]
        zoom = get_zoom_factor(path, base_35mm_focal=base_focal)
        self.zoom_var.set(round(zoom, 2))

        # Parse embedded DJI XMP telemetry if present
        xmp = parse_dji_xmp(path)
        if xmp:
            # Respect the "Lock custom Lat/Lon" checkbox before overwriting GPS fields
            if not self.lock_gps_var.get():
                if "lat" in xmp:
                    self.lat_var.set(f"{xmp['lat']:.7f}")
                if "lon" in xmp:
                    self.lon_var.set(f"{xmp['lon']:.7f}")
            for key, var in (("rel_alt", self.alt_var), ("gimbal_pitch", self.pitch_var), ("gimbal_yaw", self.yaw_var)):
                if key in xmp:
                    var.set(xmp[key])
            self.xmp_lbl.config(text=f"XMP: Loaded from image (Zoom: {zoom:.2f}x)", fg="#4ec9b0")
        else:
            self.xmp_lbl.config(text=f"XMP: None in file (Zoom: {zoom:.2f}x)", fg="#ce9178")

        self.image_bgr = img
        self.manual_pt = None  # Clear any previous manual click
        self.run_inference()

    # -------------------------------------------------------------------------
    # SEGMENTATION & MASK POST-PROCESSING
    # -------------------------------------------------------------------------

    def run_inference(self):
        """Run SegFormer forward pass and upsample oil-class probabilities to full image resolution."""
        h, w = self.image_bgr.shape[:2]
        rgb = cv2.cvtColor(self.image_bgr, cv2.COLOR_BGR2RGB)

        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
            # SegFormer outputs logits at 1/4 resolution; bilinearly upsample to match input (h, w)
            logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
            # Softmax over class dimension; index 1 corresponds to the "oil spill" class
            self.prob_map = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()

        self.apply_threshold()

    def apply_threshold(self, _=None):
        """
        Binarize the probability map using the confidence slider, clean up noise,
        find the thickest spill point, and cache the base visualization image.
        """
        if self.prob_map is None:
            return

        # Threshold probability map and apply morphological opening (erosion -> dilation)
        # to eliminate isolated false-positive specks
        raw_mask = (self.prob_map >= self.conf_var.get()).astype(np.uint8) * 255
        self.mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, MORPH_KERNEL)

        # Build and cache the base overlay (orange tint on oil + green largest contour + center crosshair)
        # so dragging telemetry sliders doesn't require re-blending the whole image every frame
        h, w = self.image_bgr.shape[:2]
        vis = self.image_bgr.copy()
        vis[self.mask > 0] = (vis[self.mask > 0] * 0.65 + np.array([0, 140, 255]) * 0.35).astype(np.uint8)

        largest, self.auto_pt, self.auto_radius = find_spill_center(self.mask)
        if largest is not None:
            cv2.drawContours(vis, [largest], -1, (0, 255, 0), 2)

        # Draw white optical-center crosshair
        cx, cy = w // 2, h // 2
        cv2.line(vis, (cx - 18, cy), (cx + 18, cy), (255, 255, 255), 2)
        cv2.line(vis, (cx, cy - 18), (cx, cy + 18), (255, 255, 255), 2)

        self.base_vis = vis
        self.coverage = (np.count_nonzero(self.mask) / (w * h)) * 100.0
        self.update_sim()

    # -------------------------------------------------------------------------
    # UI EVENT HANDLERS
    # -------------------------------------------------------------------------

    def on_preset_change(self, _):
        """Update HFOV and VFOV fields when a new camera preset is selected."""
        hfov, vfov, _ = CAMERA_PRESETS[self.preset_var.get()]
        self.hfov_var.set(str(hfov))
        self.vfov_var.set(str(vfov))
        self.update_sim()

    def on_canvas_click(self, event):
        """Convert a canvas click into original image coordinates when in Manual Click mode."""
        if self.mode_var.get() != "manual" or self.image_bgr is None:
            return
        u = int(event.x / self.display_scale)
        v = int(event.y / self.display_scale)
        h, w = self.image_bgr.shape[:2]
        if 0 <= u < w and 0 <= v < h:
            self.manual_pt = (u, v)
            self.update_sim()

    def copy_gps(self):
        """Copy the most recently calculated target GPS coordinates to the system clipboard."""
        if self.last_gps:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.last_gps)

    # -------------------------------------------------------------------------
    # SATELLITE MAP EXPORT (FOLIUM)
    # -------------------------------------------------------------------------

    def open_satellite_map(self):
        """
        Generate an interactive HTML satellite map showing:
          1. Optional perspective-warped drone photo overlay
          2. Projected GPS polygons for all detected oil spill contours
          3. Drone position marker, target marker, and dashed line-of-sight vector
        """
        if folium is None:
            messagebox.showerror("Missing Dependency", "Install folium first:\n\npip install folium")
            return
        if self.image_bgr is None or self.mask is None:
            messagebox.showwarning("No Image", "Load a drone image first.")
            return

        h, w = self.image_bgr.shape[:2]
        lat, lon = float(self.lat_var.get()), float(self.lon_var.get())
        alt_m, pitch, yaw = self.alt_var.get(), self.pitch_var.get(), self.yaw_var.get()
        hfov, vfov, zoom = float(self.hfov_var.get()), float(self.vfov_var.get()), self.zoom_var.get()

        # Center map on the spill target if valid, otherwise center on the drone
        center = (
            [self.last_target_res["target_lat"], self.last_target_res["target_lon"]]
            if self.last_target_res
            else [lat, lon]
        )

        # Initialize map with selectable Google and Esri satellite basemaps
        m = folium.Map(location=center, zoom_start=18, tiles=None)
        folium.TileLayer(
            tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
            attr="Google Satellite", name="Google Satellite", max_zoom=21,
        ).add_to(m)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery", name="Esri Satellite", max_zoom=20,
        ).add_to(m)

        # Optionally warp and drape the drone photo onto the satellite basemap
        if self.overlay_photo_var.get():
            png_path, bounds = warp_image_to_map(
                self.image_bgr, lat, lon, alt_m, pitch, yaw, hfov, vfov, zoom=zoom
            )
            if png_path and bounds:
                folium.raster_layers.ImageOverlay(
                    image=png_path, bounds=bounds, opacity=0.65, name="Drone Photo Overlay",
                ).add_to(m)

        # Project each detected oil spill contour to GPS polygons, filtering out tiny blobs (<50 px^2)
        # and extreme near-horizon projections (>2000 m away)
        spill_layer = folium.FeatureGroup(name="Oil Spill Contours")
        contours, _ = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < 50:
                continue
            poly_coords = []
            for pt in cnt:
                res = pixel_to_gps(pt[0][0], pt[0][1], w, h, lat, lon, alt_m, pitch, yaw, hfov, vfov, zoom=zoom)
                if res and res["dist_m"] < 2000:
                    poly_coords.append([res["target_lat"], res["target_lon"]])
            if len(poly_coords) >= 3:
                folium.Polygon(
                    locations=poly_coords, color="#ff8c00", weight=2,
                    fill=True, fill_color="#ff8c00", fill_opacity=0.45, tooltip="Detected Oil Spill",
                ).add_to(spill_layer)
        spill_layer.add_to(m)

        # Add drone camera position marker
        folium.Marker(
            location=[lat, lon],
            popup=f"Drone<br>Alt: {alt_m:.1f} m<br>Pitch: {pitch:.1f}°<br>Yaw: {yaw:.1f}°",
            tooltip="Drone Position",
            icon=folium.Icon(color="blue", icon="camera", prefix="fa"),
        ).add_to(m)

        # Add target marker and ground-distance line if a valid target was computed
        if self.last_target_res:
            t_lat = self.last_target_res["target_lat"]
            t_lon = self.last_target_res["target_lon"]
            dist = self.last_target_res["dist_m"]
            folium.Marker(
                location=[t_lat, t_lon],
                popup=f"Target<br>{t_lat:.7f}, {t_lon:.7f}<br>Dist: {dist:.1f} m",
                tooltip="Spill Target",
                icon=folium.Icon(color="red", icon="crosshairs", prefix="fa"),
            ).add_to(m)
            folium.PolyLine(
                locations=[[lat, lon], [t_lat, t_lon]],
                color="#00e5ff", weight=2, dash_array="6, 6", tooltip=f"Ground Distance: {dist:.1f} m",
            ).add_to(m)

        # Add layer toggle control, save HTML to temp directory, and open in default browser
        folium.LayerControl().add_to(m)
        html_path = os.path.join(tempfile.gettempdir(), "spill_satellite_map.html")
        m.save(html_path)
        webbrowser.open(Path(html_path).as_uri())

    # -------------------------------------------------------------------------
    # SIMULATION UPDATE & CANVAS RENDERING
    # -------------------------------------------------------------------------

    def update_sim(self):
        """
        Recompute target GPS coordinates from current slider/input values, draw dynamic
        HUD elements (compass, target circle, vector line), update the telemetry readout,
        and render the scaled image onto the Tkinter canvas.
        """
        if self.base_vis is None:
            return

        h, w = self.base_vis.shape[:2]
        vis = self.base_vis.copy()
        cx, cy = w // 2, h // 2

        # Select active target pixel based on mode
        target_pt = self.manual_pt if (self.mode_var.get() == "manual" and self.manual_pt) else self.auto_pt

        # Draw a miniature heading compass in the top-left corner
        yaw = self.yaw_var.get()
        zoom = self.zoom_var.get()
        compass_deg = yaw % 360.0
        c_pos = (55, 55)
        cv2.circle(vis, c_pos, 32, (200, 200, 200), 2)
        ang = math.radians(compass_deg - 90)  # Subtract 90 deg so 0 deg points straight up (North)
        tip = (int(c_pos[0] + 26 * math.cos(ang)), int(c_pos[1] + 26 * math.sin(ang)))
        cv2.arrowedLine(vis, c_pos, tip, (0, 200, 255), 2, tipLength=0.35)
        cv2.putText(vis, "N", (c_pos[0] - 5, c_pos[1] - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

        out_lines = []
        self.last_target_res = None

        if target_pt is not None:
            tx, ty = target_pt
            # In auto mode, draw the largest inscribed circle found by DistanceTransform
            if self.mode_var.get() == "auto" and self.auto_radius > 0:
                cv2.circle(vis, (tx, ty), int(self.auto_radius), (0, 255, 255), 2)
            # Draw red target dot and line from image optical center to target
            cv2.circle(vis, (tx, ty), 7, (0, 0, 255), -1)
            cv2.line(vis, (cx, cy), (tx, ty), (255, 180, 0), 2)

            # Project target pixel to GPS
            res = pixel_to_gps(
                tx, ty, w, h,
                float(self.lat_var.get()),
                float(self.lon_var.get()),
                self.alt_var.get(),
                self.pitch_var.get(),
                yaw,
                float(self.hfov_var.get()),
                float(self.vfov_var.get()),
                zoom=zoom,
            )

            if res is None:
                out_lines.append("Ray points above horizon!")
                self.last_gps = ""
            else:
                self.last_target_res = res
                self.last_gps = f"{res['target_lat']:.7f}, {res['target_lon']:.7f}"
                out_lines = [
                    f"Oil Coverage : {self.coverage:.2f}%",
                    f"Zoom Factor  : {zoom:.2f}x",
                    f"Heading      : {compass_deg:.1f} deg (Yaw {yaw:+.1f})",
                    f"Target Pixel : ({tx}, {ty})",
                    f"Offset (px)  : dx={res['dx']:+.1f}, dy={res['dy']:+.1f}",
                    "---------------------------",
                    f"Forward / R  : {res['forward_m']:+.2f} m, {res['right_m']:+.2f} m",
                    f"North / East : {res['north_m']:+.2f} m, {res['east_m']:+.2f} m",
                    f"Ground Dist  : {res['dist_m']:.2f} m",
                    "---------------------------",
                    f"Target Lat   : {res['target_lat']:.7f}",
                    f"Target Lon   : {res['target_lon']:.7f}",
                ]
        else:
            out_lines = [f"Oil Coverage: {self.coverage:.2f}%", "No spill contour found."]
            self.last_gps = ""

        # Refresh the telemetry readout text widget
        self.out_text.delete("1.0", tk.END)
        self.out_text.insert(tk.END, "\n".join(out_lines))

        # Scale the annotated image to fit the current canvas dimensions while preserving aspect ratio
        cw = max(self.canvas.winfo_width(), 600)
        ch = max(self.canvas.winfo_height(), 400)
        self.display_scale = min(cw / w, ch / h)
        disp = cv2.resize(vis, (int(w * self.display_scale), int(h * self.display_scale)))

        # Keep a reference to self.photo so Tkinter's garbage collector doesn't clear the canvas image
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)


if __name__ == "__main__":
    root = tk.Tk()
    app = SpillSimApp(root)
    root.mainloop()