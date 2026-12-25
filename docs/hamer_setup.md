# HaMeR Vision Backend Setup Guide

English | [简体中文](hamer_setup_zh.md)

`--backend hamer` (the default mode on NVIDIA GPUs) combines **built-in MediaPipe 2D hand detection** with **HaMeR 3D hand reconstruction**.

All Python dependencies required for HaMeR inference are already included in [requirements.txt](../requirements.txt) and [requirements-chumpy.txt](../requirements-chumpy.txt). You do not need to create a separate environment for upstream HaMeR; the launch scripts automatically add the HaMeR directory to `PYTHONPATH`.

## 1. Prepare HaMeR Source, Checkpoint, and MANO Model

### 1.1 Clone HaMeR and Download Checkpoints

Run from the repository root:

```bash
git clone https://github.com/geopavlakos/hamer.git third_party/hamer
cd third_party/hamer
bash fetch_demo_data.sh
cd -
```

After downloading, you should have `third_party/hamer/_DATA/hamer_ckpts/checkpoints/hamer.ckpt`.

### 1.2 Download and Place the MANO Model

Register on the [MANO website](https://mano.is.tue.mpg.de/), download `MANO_RIGHT.pkl`, and place (or symlink) it at:

```text
third_party/hamer/_DATA/data/mano/MANO_RIGHT.pkl
```

> **Note**: The MANO model must be obtained directly by the user and is not redistributed with this repository. Please review and comply with the MANO license terms.

### 1.3 Custom Path (Optional)

If your HaMeR clone is not located at `third_party/hamer`, specify it in either of the following ways:

- Set `input.hamer_dir` in `config/exhibition.json`; or
- Export the environment variable `export HAMER_DIR=/path/to/hamer` (takes precedence over the config file).

## 2. Verify Directory Layout

2D bounding boxes and handedness classification are handled by the built-in MediaPipe detector (Apache 2.0), so no extra detector weights are needed. After completing step 1, verify these files exist:

```text
third_party/hamer/
└── _DATA/
    ├── data/mano/MANO_RIGHT.pkl
    └── hamer_ckpts/checkpoints/hamer.ckpt
```

## 3. Optional: Using a TensorRT FP16 Engine

If you have exported the HaMeR backbone to a TensorRT FP16 engine, set `input.hamer_trt` in `config/exhibition.json` to the engine file path:

- Input tensor: `img`, shape `(B, 3, 256, 256)`
- Output tensors: `pred_keypoints_3d`, shape `(B, 21, 3)`; `pred_cam`, shape `(B, 3)`

When `input.hamer_trt` is configured, cloning `third_party/hamer` is not required.

## 4. Preflight Check and Launch

```bash
./check.sh --mode live --no-hardware --backend hamer
./start.sh --mode live --no-hardware --backend hamer
```

If `./check.sh` reports a missing `third_party/hamer`, double-check sections 1–2. If no CUDA-capable GPU is detected, the launcher automatically falls back to MediaPipe (CPU) mode.
