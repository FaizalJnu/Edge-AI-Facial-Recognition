# 🎯 Facial Detection App

A real-time facial detection and recognition pipeline built on NVIDIA Jetson using DeepStream, YOLOv8, and ArcFace.

---

## Requirements

### Hardware
- NVIDIA Jetson device
- Arducam with IMX477 sensor (1080p)

### Software & Frameworks
- DeepStream 7.1
- OpenCV 4

### Model Files
- YOLOv8n model (`.pt` format) — used as the primary detector (PGIE)
- ArcFace model (`.pt` format) — used for face recognition (SGIE)

---

## Setup & Usage

Follow these steps in order:

### 1. Export Models to ONNX

Run the export script to convert your `.pt` model files to `.onnx` format:

```bash
python3 export.py
```

### 2. Generate TensorRT Engine Files

On your Jetson device, convert the `.onnx` files to `.engine` format using the `trtexec` command:

```bash
trtexec --onnx=<your_model>.onnx --saveEngine=<your_model>.engine
```

Repeat for both the PGIE (YOLOv8n) and SGIE (ArcFace) models.

### 3. Configure Model Paths

Update `config.txt` with the correct model file names and paths as specified in the PGIE and SGIE config files:

```
# Example entries in config.txt
pgie_model_file = /path/to/yolov8n.engine
sgie_model_file = /path/to/arcface.engine
```

### 4. Build the Custom Parser

Navigate to the custom inference library folder and compile the parser:

```bash
cd nvdsinfer_custom_impl/
make
```

### 5. Build the Facial Registration Module

Move to the facial registration folder and compile:

```bash
cd ../facial_registration/
make
```

### 6. Build and Run the Application

Return to the project root, navigate to the `bin` folder, build, and launch:

```bash
cd ../bin/
make
./face-detection-app
```

---

## Project Structure

```
.
├── bin/                        # Main application entry point
├── config.txt                  # Global configuration (model paths, etc.)
├── export.py                   # Script to export .pt models to .onnx
├── facial_registration/        # Face registration module
├── nvdsinfer_custom_impl/      # Custom TensorRT parser for DeepStream
└── README.md
```

---

## Notes

- Engine files (`.engine`) are device-specific. Regenerate them if you change Jetson hardware or TensorRT version.
- Ensure the PGIE and SGIE config files reference the correct `.engine` paths before running the app.
- The Arducam IMX477 should be connected and accessible before launching the application.