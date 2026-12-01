# Oil Spill Detection Machine Learning Pipeline

This repository contains the current end to end machine learning, geospatial projection, and edge deployment pipeline for autonomous aerial oil spill detection and water-sampling.

The pipeline uses a custom fine-tuned [**SegFormer-B2**](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512) (`nvidia/mit-b2`) semantic segmentation model trained on aerial oil spill imagery, paired with a pixel-to-GPS projection simulator, Folium GIS mapping, and TensorRT acceleration on an NVIDIA Jetson Orin Nano.

---

## Hardware & Avionics

- **Training Workstation**: NVIDIA GeForce RTX 5080, 64 GB RAM
- **Edge Compute**: NVIDIA Jetson Orin Nano (TensorRT FP16/ONNX deployment)
- **Flight Controller**: Pixhawk 6X running ArduCopter v4.7.2 (MAVLink over serial/UDP & Ethernet)

---

## Project Progress & Roadmap

### Completed
- **Custom Model Training & Evaluation**: Fine-tuned SegFormer-B2 (`segformer-oil-spill-final`) for binary oil spill semantic segmentation with full metric evaluation (accuracy, precision, recall, mIoU) and Gradio testing dashboard.
- **Edge Optimization (ONNX & TensorRT)**: Exported the trained model to ONNX (`segformer_oil.onnx`) and compiled it to a TensorRT engine (`segformer_oil.engine`) on the Jetson Orin Nano, achieving **82.30 ms inference latency (~12.2 FPS)** on aerial test imagery.
- **Geometric Targeting & Pixel-to-GPS Projection**: Built a desktop simulator (`mathstuff.py`) that extracts DJI XMP/EXIF telemetry (using DJI because I have telemetry data from an actual oil spill) (GPS, relative altitude, gimbal pitch/yaw, zoom), isolates the largest spill contour, finds the thickest interior sampling point via Euclidean Distance Transform, and projects pixel coordinates onto a flat ground plane to compute WGS84 target coordinates.
- **Geospatial Mapping (GIS)**: Integrated interactive Folium satellite map generation (Google Satellite & Esri World Imagery) that renders projected oil spill GPS polygons, drone/target markers, ground-distance vectors, and optional perspective-warped drone photo overlays.
- **MAVLink Telemetry Link**: Configured (not published) MAVProxy and verified live MAVLink communication between the Jetson Orin Nano, ArduCopter (Pixhawk 6X), and Mission Planner.

### In Progress / Planned
- **Live Edge Capture Loop**: Automated intermittent frame capture (e.g., 1 frame every 3 seconds) on the Jetson Orin Nano during survey sweeps.
- **Autonomous Flight Control**: Translating calculated spill center GPS coordinates into live MAVLink guided-mode waypoints to autonomously route the UAV for physical water sampling.

---

## Repository Structure

- **`formatdata.py`**: Parses YOLO-format `.txt` polygon annotations and converts them into binary `.png` segmentation masks required for SegFormer training.
- **`trainmodel.py`**: Fine-tunes the `nvidia/mit-b2` base model on the formatted dataset for 50 epochs (learning rate `6e-5`) and saves the resulting weights and image processor configuration.
- **`viewmodeldata.py`**: Evaluates the trained model across the full dataset, computes accuracy, precision, recall, and mIoU, generates performance plots, and exports metrics to an Excel report.
- **`testmodel.py`**: Launches a local Gradio web UI (`0.0.0.0:7860`) for visual testing, displaying confidence scores, segmented boundaries, side-by-side comparisons, and image exports.
- **`export_onnx.py`**: Exports the trained PyTorch SegFormer model to an Open Neural Network Exchange (`.onnx`) graph for TensorRT compilation on the Jetson Orin Nano.
- **`mathstuff.py`**: Interactive Tkinter/OpenCV desktop simulator combining SegFormer inference, DJI XMP/EXIF telemetry parsing, Distance Transform target selection (plus manual click mode), live telemetry sliders, pinhole pixel-to-GPS math, and Folium satellite map export.

---

## Setup and Installation

### 1. Clone the repository
```bash
git clone [https://github.com/JordanChrestensen/MachineLearningOil.git](https://github.com/JordanChrestensen/MachineLearningOil.git)
cd MachineLearningOil
```

### 2. Install required dependencies
```bash
pip install torch torchvision transformers opencv-python gradio pandas evaluate numpy matplotlib openpyxl Pillow tqdm folium onnx
```

*(Note: `tkinter` is included with standard Python installations on Windows/macOS. On Linux, install it via `sudo apt install python3-tk` if needed.)*

---

## Usage Guide

**Important:** Before running the training or evaluation scripts, update the local directory variables (e.g., `base_dir`, `img_dir`, `model_dir`) to match your file paths.

### 1. Format the Dataset
Place your dataset images into an `images` folder and your YOLO `.txt` labels into a `labels` folder inside your base directory, then generate the binary masks:
```bash
python formatdata.py
```

### 2. Train the Model
Start fine-tuning SegFormer-B2 (`nvidia/mit-b2`) for 50 epochs:
```bash
python trainmodel.py
```

### 3. Evaluate Model Performance
Run dataset-wide inference to generate `.png` metric plots and an Excel summary report:
```bash
python viewmodeldata.py
```

### 4. Test the Model (Gradio Web UI)
Launch the local web dashboard (accessible across your local network at `http://<host-ip>:7860`):
```bash
python testmodel.py
```

### 5. Run the Pixel-to-GPS & GIS Simulator
Launch the desktop simulator to test SegFormer masks, DJI XMP telemetry parsing, Distance Transform targeting, and Folium satellite overlays:
```bash
python mathstuff.py
```
- Loads `./segformer-oil-spill-final` automatically if present (or select any model folder via the UI).
- Supports automatic thickest-point targeting (`DistanceTransform`) or **Manual Click** targeting on the image canvas.
- Includes a **Lock custom Lat/Lon** option to override embedded image GPS coordinates while testing altitude, gimbal pitch, yaw, and zoom sliders.
- Click **Open Satellite Map** to render projected spill polygons and an optional perspective-warped drone photo overlay in your browser.

### 6. Export to ONNX & Compile for Jetson Orin Nano
Export the trained PyTorch model to ONNX format:
```bash
python export_onnx.py
```
Transfer the resulting `segformer_oil.onnx` file to the Jetson Orin Nano and compile it into a TensorRT engine using `trtexec` for low-latency onboard inference (~82.3 ms / 12.2 FPS).