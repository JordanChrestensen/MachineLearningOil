import math
import os
import re
import subprocess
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

try:
    import folium
except ImportError:
    folium = None

EARTH_RADIUS_M = 6378137.0
DEFAULT_MODEL_DIR = "./segformer-oil-spill-final"

CAMERA_PRESETS = {
    "Phantom 4 Pro V2 (3:2 Photo)": (73.74, 53.13, 24.0),
    "Phantom 4 Pro V2 (16:9 Video)": (73.74, 45.75, 24.0),
}

DEFAULT_XMP = {
    "lat": 47.1223543,
    "lon": -88.5828331,
    "rel_alt": 67.10,
    "gimbal_pitch": -18.70,
    "gimbal_yaw": -97.40,
}


def parse_dji_xmp(filepath):
    with open(filepath, "rb") as f:
        data = f.read()

    start = data.find(b"<x:xmpmeta")
    end = data.find(b"</x:xmpmeta>")
    if start == -1 or end == -1:
        return None

    xmp_str = data[start : end + len(b"</x:xmpmeta>")].decode("utf-8", errors="ignore")
    tags = {
        "lat": r'drone-dji:GpsLatitude="([^"]+)"',
        "lon": r'drone-dji:GpsLongitude="([^"]+)"',
        "rel_alt": r'drone-dji:RelativeAltitude="([^"]+)"',
        "gimbal_pitch": r'drone-dji:GimbalPitchDegree="([^"]+)"',
        "gimbal_yaw": r'drone-dji:GimbalYawDegree="([^"]+)"',
    }

    parsed = {}
    for key, pattern in tags.items():
        m = re.search(pattern, xmp_str)
        if m:
            parsed[key] = float(m.group(1))
    return parsed if parsed else None


def get_zoom_factor(filepath, base_35mm_focal=24.0):
    try:
        with Image.open(filepath) as img:
            exif = img.getexif()
            if not exif:
                return 1.0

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
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, 0.0

    largest = max(contours, key=cv2.contourArea)
    clean_mask = np.zeros_like(mask)
    cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)

    dist = cv2.distanceTransform(clean_mask, cv2.DIST_L2, 5)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)
    return largest, max_loc, max_val


def pixel_to_gps(u, v, img_w, img_h, lat, lon, alt_m, pitch_deg, yaw_deg, hfov_deg, vfov_deg, zoom=1.0):
    u, v = float(u), float(v)
    cx, cy = img_w / 2.0, img_h / 2.0
    dx = u - cx
    dy = cy - v

    zoom = max(float(zoom), 0.1)
    fx = (img_w / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))) * zoom
    fy = (img_h / (2.0 * math.tan(math.radians(vfov_deg) / 2.0))) * zoom

    alpha = math.radians(-pitch_deg)
    f_ray = math.cos(alpha) + (dy / fy) * math.sin(alpha)
    r_ray = dx / fx
    u_ray = -math.sin(alpha) + (dy / fy) * math.cos(alpha)

    if u_ray >= -1e-6:
        return None

    t = -alt_m / u_ray
    forward_m = t * f_ray
    right_m = t * r_ray

    psi = math.radians(yaw_deg)
    north_m = forward_m * math.cos(psi) - right_m * math.sin(psi)
    east_m = forward_m * math.sin(psi) + right_m * math.cos(psi)

    d_lat = (north_m / EARTH_RADIUS_M) * (180.0 / math.pi)
    d_lon = (east_m / (EARTH_RADIUS_M * math.cos(math.radians(lat)))) * (180.0 / math.pi)

    return {
        "dx": float(dx),
        "dy": float(dy),
        "forward_m": float(forward_m),
        "right_m": float(right_m),
        "north_m": float(north_m),
        "east_m": float(east_m),
        "dist_m": float(math.hypot(north_m, east_m)),
        "target_lat": float(lat + d_lat),
        "target_lon": float(lon + d_lon),
    }


def warp_image_to_map(image_bgr, lat, lon, alt_m, pitch_deg, yaw_deg, hfov_deg, vfov_deg, zoom=1.0, min_down_ray=-0.12, max_dim=1024):
    """
    Projects the ground-intersecting portion of the drone photo onto a north-up
    transparent PNG and returns (png_path, [[min_lat, min_lon], [max_lat, max_lon]]).
    """
    h, w = image_bgr.shape[:2]
    cy = h / 2.0
    zoom = max(float(zoom), 0.1)
    fy = (h / (2.0 * math.tan(math.radians(vfov_deg) / 2.0))) * zoom
    alpha = math.radians(-pitch_deg)

    if abs(math.cos(alpha)) < 1e-6:
        v_top = 0.0
    else:
        v_top = cy - fy * (math.sin(alpha) + min_down_ray) / math.cos(alpha)
        v_top = max(0.0, v_top)

    if v_top >= h - 2:
        return None, None

    src_pts = np.array([
        [0.0, v_top],
        [w - 1.0, v_top],
        [w - 1.0, h - 1.0],
        [0.0, h - 1.0],
    ], dtype=np.float32)

    gps_corners = []
    for u, v in src_pts:
        res = pixel_to_gps(u, v, w, h, lat, lon, alt_m, pitch_deg, yaw_deg, hfov_deg, vfov_deg, zoom=zoom)
        if res is None:
            return None, None
        gps_corners.append((res["target_lat"], res["target_lon"]))

    lats = [p[0] for p in gps_corners]
    lons = [p[1] for p in gps_corners]
    min_lat, max_lat = min(lats), max(lats)
    min_lon, max_lon = min(lons), max(lons)

    lat_span = max_lat - min_lat
    lon_span = max_lon - min_lon
    if lat_span <= 1e-9 or lon_span <= 1e-9:
        return None, None

    aspect = (lon_span * math.cos(math.radians(lat))) / lat_span
    if aspect >= 1.0:
        out_w = max_dim
        out_h = max(64, int(max_dim / aspect))
    else:
        out_h = max_dim
        out_w = max(64, int(max_dim * aspect))

    dst_pts = np.array([
        [(p_lon - min_lon) / lon_span * (out_w - 1), (max_lat - p_lat) / lat_span * (out_h - 1)]
        for p_lat, p_lon in gps_corners
    ], dtype=np.float32)

    bgra = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = 255
    if int(v_top) > 0:
        bgra[: int(v_top), :, 3] = 0

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(
        bgra, M, (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    tmp_png = os.path.join(tempfile.gettempdir(), "drone_overlay_warped.png")
    cv2.imwrite(tmp_png, warped)
    return tmp_png, [[float(min_lat), float(min_lon)], [float(max_lat), float(max_lon)]]


class SpillSimApp:
    def __init__(self, root):
        self.root = root
        self.root.title("State 3 Simulator - SegFormer + DJI XMP Pixel-to-GPS")
        self.root.geometry("1280x760")
        self.root.configure(bg="#1e1e1e")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None

        self.image_bgr = None
        self.prob_map = None
        self.mask = None
        self.manual_pt = None
        self.display_scale = 1.0
        self.last_gps = ""
        self.last_target_res = None

        self._build_ui()

        if os.path.isdir(DEFAULT_MODEL_DIR):
            self.load_model(DEFAULT_MODEL_DIR)

    def _build_ui(self):
        left = tk.Frame(self.root, bg="#1e1e1e")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.canvas = tk.Canvas(left, bg="#111111", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        right = tk.Frame(self.root, bg="#252526", width=360)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 10), pady=10)
        right.pack_propagate(False)

        def add_label(text):
            lbl = tk.Label(right, text=text, bg="#252526", fg="#d4d4d4", anchor="w", font=("Segoe UI", 9, "bold"))
            lbl.pack(fill=tk.X, padx=12, pady=(8, 2))
            return lbl

        btn_row = tk.Frame(right, bg="#252526")
        btn_row.pack(fill=tk.X, padx=12, pady=(10, 4))
        tk.Button(btn_row, text="Load Model Folder", command=self.pick_model_dir, bg="#3c3c3c", fg="white", relief="flat").pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        tk.Button(btn_row, text="Load Drone Image", command=self.load_image, bg="#0e639c", fg="white", relief="flat").pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        self.status_lbl = tk.Label(right, text=f"Model: Not loaded ({self.device.type.upper()})", bg="#252526", fg="#ce9178", anchor="w", font=("Segoe UI", 8))
        self.status_lbl.pack(fill=tk.X, padx=12, pady=(0, 2))

        self.xmp_lbl = tk.Label(right, text="XMP: Using pasted DJI defaults", bg="#252526", fg="#9cdcfe", anchor="w", font=("Segoe UI", 8))
        self.xmp_lbl.pack(fill=tk.X, padx=12, pady=(0, 4))

        self.mode_var = tk.StringVar(value="auto")
        mode_row = tk.Frame(right, bg="#252526")
        mode_row.pack(fill=tk.X, padx=12, pady=2)
        tk.Radiobutton(mode_row, text="Auto (DistanceTransform)", variable=self.mode_var, value="auto", command=self.update_sim, bg="#252526", fg="white", selectcolor="#1e1e1e").pack(side=tk.LEFT)
        tk.Radiobutton(mode_row, text="Manual Click", variable=self.mode_var, value="manual", command=self.update_sim, bg="#252526", fg="white", selectcolor="#1e1e1e").pack(side=tk.LEFT, padx=8)

        self.conf_var = tk.DoubleVar(value=0.50)
        self._add_slider(right, "Oil Confidence Threshold", self.conf_var, 0.05, 0.95, 0.05, cmd=self.apply_threshold)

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

        add_label("Drone Position (Lat, Lon)")
        coord_row = tk.Frame(right, bg="#252526")
        coord_row.pack(fill=tk.X, padx=12)
        self.lat_var = tk.StringVar(value=str(DEFAULT_XMP["lat"]))
        self.lon_var = tk.StringVar(value=str(DEFAULT_XMP["lon"]))
        tk.Entry(coord_row, textvariable=self.lat_var, width=14, bg="#3c3c3c", fg="white", insertbackground="white").pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        tk.Entry(coord_row, textvariable=self.lon_var, width=14, bg="#3c3c3c", fg="white", insertbackground="white").pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        self.lock_gps_var = tk.BooleanVar(value=False)
        tk.Checkbutton(right, text="Lock custom Lat/Lon (ignore image XMP GPS)", variable=self.lock_gps_var, bg="#252526", fg="#cccccc", selectcolor="#1e1e1e", anchor="w").pack(fill=tk.X, padx=12, pady=(4, 0))

        tk.Button(right, text="Apply Coords / FOV", command=self.update_sim, bg="#3c3c3c", fg="white", relief="flat").pack(fill=tk.X, padx=12, pady=6)

        self.alt_var = tk.DoubleVar(value=DEFAULT_XMP["rel_alt"])
        self.pitch_var = tk.DoubleVar(value=DEFAULT_XMP["gimbal_pitch"])
        self.yaw_var = tk.DoubleVar(value=DEFAULT_XMP["gimbal_yaw"])
        self.zoom_var = tk.DoubleVar(value=1.0)

        self._add_slider(right, "Relative Altitude (m)", self.alt_var, 1.0, 200.0, 0.1)
        self._add_slider(right, "Gimbal Pitch (deg, -90=Down, 0=Horizon)", self.pitch_var, -90.0, 0.0, 0.1)
        self._add_slider(right, "Gimbal Yaw (deg, 0=N, 90=E, -90=W)", self.yaw_var, -180.0, 180.0, 0.1)
        self._add_slider(right, "Zoom Factor (x)", self.zoom_var, 1.0, 10.0, 0.1)

        # Pin action buttons to the bottom FIRST so they never get clipped
        action_row = tk.Frame(right, bg="#252526")
        action_row.pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=(4, 10))
        tk.Button(action_row, text="Copy Target GPS", command=self.copy_gps, bg="#2e7d32", fg="white", relief="flat").pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        tk.Button(action_row, text="Open Satellite Map", command=self.open_satellite_map, bg="#1565c0", fg="white", relief="flat").pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        self.overlay_photo_var = tk.BooleanVar(value=True)
        tk.Checkbutton(right, text="Include warped photo on map", variable=self.overlay_photo_var, bg="#252526", fg="#cccccc", selectcolor="#1e1e1e", anchor="w").pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=(2, 0))

        # Output box fills whatever space remains in the middle
        add_label("Telemetry & Target Output")
        self.out_text = tk.Text(right, height=6, bg="#1e1e1e", fg="#9cdcfe", font=("Consolas", 9), relief="flat", padx=8, pady=6)
        self.out_text.pack(fill=tk.BOTH, expand=True, padx=12, pady=(2, 4))

    def _add_slider(self, parent, title, var, low, high, res, cmd=None):
        tk.Label(parent, text=title, bg="#252526", fg="#d4d4d4", anchor="w", font=("Segoe UI", 9, "bold")).pack(fill=tk.X, padx=12, pady=(5, 0))
        callback = cmd if cmd else (lambda _: self.update_sim())
        s = tk.Scale(parent, variable=var, from_=low, to=high, resolution=res, orient=tk.HORIZONTAL,
                     bg="#252526", fg="white", troughcolor="#3c3c3c", highlightthickness=0, command=callback)
        s.pack(fill=tk.X, padx=12)

    def pick_model_dir(self):
        folder = filedialog.askdirectory(title="Select SegFormer Model Folder (segformer-oil-spill-final)")
        if folder:
            self.load_model(folder)

    def load_model(self, model_dir):
        self.status_lbl.config(text="Loading model...", fg="#dcdcaa")
        self.root.update()
        self.processor = SegformerImageProcessor.from_pretrained(model_dir)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        self.status_lbl.config(text=f"Model: {os.path.basename(model_dir)} ({self.device.type.upper()})", fg="#4ec9b0")

        if self.image_bgr is not None:
            self.run_inference()

    def load_image(self):
        if self.model is None:
            messagebox.showwarning("No Model", "Load your SegFormer model folder first.")
            return

        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif")])
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            return

        _, _, base_focal = CAMERA_PRESETS[self.preset_var.get()]
        zoom = get_zoom_factor(path, base_35mm_focal=base_focal)
        self.zoom_var.set(round(zoom, 2))

        xmp = parse_dji_xmp(path)
        if xmp:
            if not self.lock_gps_var.get():
                if "lat" in xmp:
                    self.lat_var.set(f"{xmp['lat']:.7f}")
                if "lon" in xmp:
                    self.lon_var.set(f"{xmp['lon']:.7f}")
            if "rel_alt" in xmp:
                self.alt_var.set(xmp["rel_alt"])
            if "gimbal_pitch" in xmp:
                self.pitch_var.set(xmp["gimbal_pitch"])
            if "gimbal_yaw" in xmp:
                self.yaw_var.set(xmp["gimbal_yaw"])
            self.xmp_lbl.config(text=f"XMP: Loaded from image (Zoom: {zoom:.2f}x)", fg="#4ec9b0")
        else:
            self.xmp_lbl.config(text=f"XMP: None in file (Zoom: {zoom:.2f}x)", fg="#ce9178")

        self.image_bgr = img
        self.manual_pt = None
        self.run_inference()

    def run_inference(self):
        h, w = self.image_bgr.shape[:2]
        rgb = cv2.cvtColor(self.image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = F.interpolate(outputs.logits, size=(h, w), mode="bilinear", align_corners=False)
            probs = torch.softmax(logits, dim=1)
            self.prob_map = probs[0, 1].cpu().numpy()

        self.apply_threshold()

    def apply_threshold(self, _=None):
        if self.prob_map is None:
            return
        thresh = self.conf_var.get()
        raw_mask = (self.prob_map >= thresh).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
        self.update_sim()

    def on_preset_change(self, _):
        hfov, vfov, _ = CAMERA_PRESETS[self.preset_var.get()]
        self.hfov_var.set(str(hfov))
        self.vfov_var.set(str(vfov))
        self.update_sim()

    def on_canvas_click(self, event):
        if self.mode_var.get() != "manual" or self.image_bgr is None:
            return
        u = int(event.x / self.display_scale)
        v = int(event.y / self.display_scale)
        h, w = self.image_bgr.shape[:2]
        if 0 <= u < w and 0 <= v < h:
            self.manual_pt = (u, v)
            self.update_sim()

    def copy_gps(self):
        if self.last_gps:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.last_gps)

    def open_satellite_map(self):
        if folium is None:
            messagebox.showerror("Missing Dependency", "Install folium first:\n\npip install folium")
            return
        if self.image_bgr is None or self.mask is None:
            messagebox.showwarning("No Image", "Load a drone image first.")
            return

        h, w = self.image_bgr.shape[:2]
        lat = float(self.lat_var.get())
        lon = float(self.lon_var.get())
        alt_m = self.alt_var.get()
        pitch = self.pitch_var.get()
        yaw = self.yaw_var.get()
        hfov = float(self.hfov_var.get())
        vfov = float(self.vfov_var.get())
        zoom = self.zoom_var.get()

        center = (
            [self.last_target_res["target_lat"], self.last_target_res["target_lon"]]
            if self.last_target_res
            else [lat, lon]
        )

        m = folium.Map(location=center, zoom_start=18, tiles=None)

        # Google Satellite & Esri World Imagery base layers
        folium.TileLayer(
            tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
            attr="Google Satellite",
            name="Google Satellite",
            max_zoom=21,
        ).add_to(m)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery",
            name="Esri Satellite",
            max_zoom=20,
        ).add_to(m)

        # Optional: Warped drone photo overlay
        if self.overlay_photo_var.get():
            png_path, bounds = warp_image_to_map(
                self.image_bgr, lat, lon, alt_m, pitch, yaw, hfov, vfov, zoom=zoom
            )
            if png_path and bounds:
                folium.raster_layers.ImageOverlay(
                    image=png_path,
                    bounds=bounds,
                    opacity=0.65,
                    name="Drone Photo Overlay",
                ).add_to(m)

        # Full-detail georeferenced spill contours (every vertex, no approxPolyDP)
        spill_layer = folium.FeatureGroup(name="Oil Spill Contours")
        contours, _ = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < 50:
                continue
            poly_coords = []
            for pt in cnt:
                u, v = float(pt[0][0]), float(pt[0][1])
                res = pixel_to_gps(u, v, w, h, lat, lon, alt_m, pitch, yaw, hfov, vfov, zoom=zoom)
                if res and res["dist_m"] < 2000:
                    poly_coords.append([res["target_lat"], res["target_lon"]])
            if len(poly_coords) >= 3:
                folium.Polygon(
                    locations=poly_coords,
                    color="#ff8c00",
                    weight=2,
                    fill=True,
                    fill_color="#ff8c00",
                    fill_opacity=0.45,
                    tooltip="Detected Oil Spill",
                ).add_to(spill_layer)
        spill_layer.add_to(m)

        # Drone position marker
        folium.Marker(
            location=[lat, lon],
            popup=f"Drone<br>Alt: {alt_m:.1f} m<br>Pitch: {pitch:.1f}°<br>Yaw: {yaw:.1f}°",
            tooltip="Drone Position",
            icon=folium.Icon(color="blue", icon="camera", prefix="fa"),
        ).add_to(m)

        # Target marker & sightline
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
                color="#00e5ff",
                weight=2,
                dash_array="6, 6",
                tooltip=f"Ground Distance: {dist:.1f} m",
            ).add_to(m)

        folium.LayerControl().add_to(m)

        html_path = os.path.join(tempfile.gettempdir(), "spill_satellite_map.html")
        m.save(html_path)
        url = Path(html_path).as_uri()

        browser_paths = [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        ]
        for bp in browser_paths:
            if os.path.exists(bp):
                subprocess.Popen([bp, url])
                return

        webbrowser.open(url)

    def update_sim(self):
        if self.image_bgr is None or self.mask is None:
            return

        h, w = self.image_bgr.shape[:2]
        vis = self.image_bgr.copy()

        overlay = vis.copy()
        overlay[self.mask > 0] = (0, 140, 255)
        vis = cv2.addWeighted(vis, 0.65, overlay, 0.35, 0)

        largest, auto_pt, radius = find_spill_center(self.mask)
        if largest is not None:
            cv2.drawContours(vis, [largest], -1, (0, 255, 0), 2)

        target_pt = self.manual_pt if (self.mode_var.get() == "manual" and self.manual_pt) else auto_pt

        cx, cy = w // 2, h // 2
        cv2.line(vis, (cx - 18, cy), (cx + 18, cy), (255, 255, 255), 2)
        cv2.line(vis, (cx, cy - 18), (cx, cy + 18), (255, 255, 255), 2)

        yaw = self.yaw_var.get()
        zoom = self.zoom_var.get()
        compass_deg = yaw % 360.0
        c_pos = (55, 55)
        cv2.circle(vis, c_pos, 32, (200, 200, 200), 2)
        ang = math.radians(compass_deg - 90)
        tip = (int(c_pos[0] + 26 * math.cos(ang)), int(c_pos[1] + 26 * math.sin(ang)))
        cv2.arrowedLine(vis, c_pos, tip, (0, 200, 255), 2, tipLength=0.35)
        cv2.putText(vis, "N", (c_pos[0] - 5, c_pos[1] - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

        coverage = (np.count_nonzero(self.mask) / (w * h)) * 100.0
        out_lines = []
        self.last_target_res = None

        if target_pt is not None:
            tx, ty = target_pt
            if self.mode_var.get() == "auto" and radius > 0:
                cv2.circle(vis, (tx, ty), int(radius), (0, 255, 255), 2)
            cv2.circle(vis, (tx, ty), 7, (0, 0, 255), -1)
            cv2.line(vis, (cx, cy), (tx, ty), (255, 180, 0), 2)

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
                    f"Oil Coverage : {coverage:.2f}%",
                    f"Zoom Factor  : {zoom:.2f}x",
                    f"Heading      : {compass_deg:.1f} deg (Yaw {yaw:+.1f})",
                    f"Target Pixel : ({tx}, {ty})",
                    f"Offset (px)  : dx={res['dx']:+.1f}, dy={res['dy']:+.1f}",
                    f"---------------------------",
                    f"Forward / R  : {res['forward_m']:+.2f} m, {res['right_m']:+.2f} m",
                    f"North / East : {res['north_m']:+.2f} m, {res['east_m']:+.2f} m",
                    f"Ground Dist  : {res['dist_m']:.2f} m",
                    f"---------------------------",
                    f"Target Lat   : {res['target_lat']:.7f}",
                    f"Target Lon   : {res['target_lon']:.7f}",
                ]
        else:
            out_lines.append(f"Oil Coverage: {coverage:.2f}%")
            out_lines.append("No spill contour found.")
            self.last_gps = ""

        self.out_text.delete("1.0", tk.END)
        self.out_text.insert(tk.END, "\n".join(out_lines))

        self.root.update_idletasks()
        cw = max(self.canvas.winfo_width(), 600)
        ch = max(self.canvas.winfo_height(), 400)
        self.display_scale = min(cw / w, ch / h)
        disp = cv2.resize(vis, (int(w * self.display_scale), int(h * self.display_scale)))
        disp_rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(disp_rgb))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)


if __name__ == "__main__":
    root = tk.Tk()
    app = SpillSimApp(root)
    root.mainloop()