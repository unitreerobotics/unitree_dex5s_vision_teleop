<div align="center">
  <h1 align="center">Unitree Dex5-S Vision Teleoperation</h1>
  <a href="https://www.unitree.com/" target="_blank">
    <img src="https://www.unitree.com/images/0079f8938336436e955ea3a98c4e1e59.svg" alt="Unitree LOGO" width="15%">
  </a>
  <p align="center"><b>Monocular vision-based teleoperation for the Unitree Dex5-S dexterous hand</b></p>
  <p align="center">
    <b>English</b> | <a href="README_zh.md">简体中文</a>
  </p>
  <p align="center">
    <a href="#highlights">Highlights</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#running-the-demo">Running the Demo</a> ·
    <a href="#hand-calibration-new-camera-or-operator">Calibration</a> ·
    <a href="#physical-hardware-setup-dex5-s-dds-bridge">Hardware</a> ·
    <a href="#configuration">Configuration</a>
  </p>
  <p align="center">
    <a href="#highlights"><img src="https://img.shields.io/badge/Hand-Unitree%20Dex5--S%20(22--DoF)-black" alt="Unitree Dex5-S"></a>
    <a href="docs/web_ui_guide.md"><img src="https://img.shields.io/badge/UI-Live%20Web%20Console-2E8B57" alt="Live Web Console"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD--3--Clause-blue" alt="BSD-3-Clause"></a>
  </p>
</div>

<p align="center">
  <img src="docs/demo_ui.webp" alt="Unitree Dex5-S Vision Teleoperation Demo" width="720" />
</p>

## Highlights

- **Multiple Modes**:
  - `live`: Real-time USB camera hand tracking + 3D simulation, with optional physical Dex5-S hardware control.
  - `video`: Offline video inference and simulation playback.
- **Single-Camera Tracking**: Track a bare hand with a standard USB camera, without a depth camera or data gloves.
- **Adaptive Fingertip Retargeting**: Optimized for Dex5-S, the retargeting engine smoothly reproduces hand opening and fist closure while accurately capturing fine pinching motions.
- **Guided Interactive Calibration**: When switching operators or camera models, follow the on-screen prompts through five simple gestures to recalibrate.
- **Real-Time Web Console**: View the 3D human hand skeleton and the real-time Dex5-S simulation side by side. Drag to rotate and scroll to zoom in either view (see the [Web Console Guide](docs/web_ui_guide.md)).
- **Safety Protections**: Physical control requires explicit **Connect → Start** confirmation; supports startup ramp smoothing, pose holding on tracking loss, and automatic stop after timeout.

## Directory Structure

```text
config/                  # Launcher config (exhibition.json) & retargeting parameters (retarget.yaml)
vision/                  # Vision inference wrappers, camera hot-switching, EMA smoothing & Web streaming
scripts/                 # Process supervisor & preflight check scripts (demo.py)
tests/                   # Unit tests
retarget/                # Kinematic retargeting from vision keypoints to robot joint angles
showcase/                # Web showcase server, interactive calibration, renderers & static assets
hardware/                # Unitree DDS driver for vision teleoperation
assets/robots/unitree_dex5s/ # Robot URDF/MuJoCo models and meshes
third_party/             # Git submodules
models/                  # Local model weights
videos/                  # Sample videos and recording script (record_video.sh)
```

## System Requirements

- **OS**: Linux x86_64
- **Python**: 3.10
- **GPU**: NVIDIA discrete GPU with CUDA is recommended for HaMeR. MediaPipe runs on CPU.
- **Camera (`live` mode)**: Standard USB camera (720p+ at 30 Hz+ recommended).
- **System Packages**:

```bash
sudo apt update
sudo apt install -y git python3.10 python3.10-venv python3.10-dev build-essential \
    libusb-1.0-0 libgl1 libegl1 libglu1-mesa libosmesa6 libx11-6 libxrandr2 \
    libxinerama1 libxcursor1 libxi6 v4l-utils ffmpeg
```

## Quick Start

### 1. Clone the Repository and Initialize Submodules

`assets/robots/unitree_dex5s/` includes both left and right hand models along with `meshes/`. Retargeting and the default 3D viewer use the URDF models.

Hardware control uses the [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) submodule. The launch scripts automatically add it to `PYTHONPATH`.

```bash
git clone <YOUR_REPO_URL> unitree_dex5s_vision_teleop
cd unitree_dex5s_vision_teleop

git submodule update --init third_party/unitree_sdk2_python
```

### 2. Create a Python Virtual Environment and Install Dependencies

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel

pip install -r requirements.txt
pip install --no-build-isolation -r requirements-chumpy.txt
```

> By default, `retarget_python` and `vision_python` in `config/exhibition.json` are set to `"auto"`, which prefers `envs/runtime/bin/python` if present and executable, or falls back to the active Python interpreter.

### 3. Choose and Prepare a Vision Backend (Required for `video` / `live` Modes)

Launching, preflight checks, and calibration default to `--backend hamer`. If PyTorch cannot use CUDA in the vision environment, the launcher automatically falls back to MediaPipe without requiring HaMeR weights. Pass `--backend mediapipe` to run directly on CPU.

| Recommended Hardware | Backend | Hand Detection & Reconstruction |
|---|---|---|
| NVIDIA GPU | `hamer` | Built-in MediaPipe detects 2D hand boxes & handedness; HaMeR reconstructs 3D keypoints |
| CPU | `mediapipe` (auto-fallback) | MediaPipe Hands directly outputs hand keypoints; no extra weights needed |

#### MediaPipe (CPU)

All dependencies are included in `requirements.txt`. Start directly with `--backend mediapipe`:

```bash
./check.sh --mode live --no-hardware --backend mediapipe
./start.sh --mode live --no-hardware --backend mediapipe
```

#### HaMeR (NVIDIA GPU)

The HaMeR backend requires preparing the upstream HaMeR source code, checkpoint, and MANO model separately, while 2D hand bounding boxes and handedness are provided by the built-in MediaPipe detector. See the [HaMeR Setup Guide](docs/hamer_setup.md) for step-by-step instructions. Once ready, run:

```bash
./check.sh --mode live --no-hardware --backend hamer
./start.sh --mode live --no-hardware --backend hamer
```

## Running the Demo

With your Python environment activated:

```bash
# 0. Optional: record a sample video (for video mode; uses camera & resolution from config/exhibition.json)
./videos/record_video.sh -t 15 -o videos/demo_hand.mp4

# 1. Offline video mode (input.video defaults to videos/demo_hand.mp4)
./check.sh --mode video
./start.sh --mode video

# 2. Live camera + simulation only
./check.sh --mode live --no-hardware
./start.sh --mode live --no-hardware

# 3. Live camera + physical hardware control (start the external Dex5-S DDS bridge first)
./check.sh --mode live
./start.sh --mode live
```

Open **http://127.0.0.1:8090** in your browser (see the [Web Console Guide](docs/web_ui_guide.md) for layout and controls). Stop the service with `Ctrl+C` or `./stop.sh`, and check status with `./status.sh`.

## Hand Calibration (New Camera or Operator)

When changing cameras, switching vision backends (`hamer` / `mediapipe`), or changing operators, click **Calibrate hand** in the top-right bar of the Web console:

1. Click **Start calibration** and follow the 5-step prompts to capture **1. Open hand** and **2–5. Thumb-to-index/middle/ring/pinky pinches** (about 30 seconds total).
2. Click **Apply & save** to automatically calibrate finger proportions and pinch thresholds (`segment_scaling`, `pinch_scaling`, `pinch_thresholds`). **Changes take effect immediately without restarting.**

> For CLI-based calibration or saving to a custom config file, run `./calibrate.sh` (supports `--backend`, `--hand`, `--camera`, and `--output`).

## Physical Hardware Setup (Dex5-S DDS Bridge)

This open-source repository **does not include** Unitree's closed-source hardware bridge (`dex5_lonicera`) or per-unit calibration files. To control a physical Dex5-S hand:

1. Visit the official Unitree [Dex5-S SDK Development Guide](https://support.unitree.com/home/zh/Dex5-S_Development_Guide/Dex5-S%20SDK) to download the hardware SDK and complete hardware setup.
2. Start the bridge in a separate terminal, or point `DEX5_BRIDGE_DIR` to the bridge package and use the wrapper script:

   ```bash
   export DEX5_BRIDGE_DIR=/path/to/dex5_lonicera_package
   ./bridge.sh <bridge_arguments>
   ```

3. Set `hardware.dds_interface` (network interface name) and `hardware.dds_domain` in `config/exhibition.json` to match your bridge configuration.
4. Run `./start.sh --mode live`, then click **Connect → Start** in the Web console.

## Configuration

Edit `config/exhibition.json`:

| Field | Description |
|---|---|
| `retarget_python` / `vision_python` | Python interpreters for retargeting and vision inference (default: `"auto"`) |
| `server.host` / `server.port` | Web server bind host and port (default: `127.0.0.1:8090`) |
| `input.backend` | `"hamer"` (default, GPU) or `"mediapipe"` (CPU) |
| `input.camera` | Camera index (e.g. `"0"`) or device path (e.g. `"/dev/video0"`) |
| `input.video` | Video file path for `video` mode (can be recorded with `./videos/record_video.sh`) |
| `input.hamer_dir` / `hamer_trt` | HaMeR repository path (overridable via `HAMER_DIR`) and optional TensorRT FP16 engine path |
| `input.ema_alpha` / `input.confidence` | Temporal EMA smoothing factor and hand detection confidence threshold |
| `retarget.hand` | Target hand side: `"right"` or `"left"` |
| `retarget.config` | Retargeting parameter file (default: `"config/retarget.yaml"`) |
| `hardware.dds_interface` / `dds_domain` | DDS network interface and domain ID for physical hardware |
| `hardware.large_motor_kp` / `kd`, etc. | PD gain parameters for large and small motors |

## Running Tests

```bash
python -m pytest tests vision/tests -q
```

## License

- This project is licensed under the [BSD 3-Clause License](LICENSE).
- Third-party components and external dependency notices are listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
