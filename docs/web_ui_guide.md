# Web Console Guide

English | [简体中文](web_ui_guide_zh.md)

After running `./start.sh`, open **http://127.0.0.1:8090** in your browser (host and port can be configured in [config/exhibition.json](../config/exhibition.json)).

---

## 1. Layout Overview

On first visit, the UI defaults to Chinese and dark mode. The **English / 中文** and **Light / Dark** buttons in the top bar toggle language and theme independently without reloading the page or interrupting hardware control. When browser local storage is enabled, preferences are remembered on subsequent visits.

<p align="center">
  <img src="web_ui_layout.png" alt="Dex5-S Web Console Layout" width="720" />
</p>

---

## 2. Features and Controls

### 2.1 Header Bar

- **Status Badge**: Displays `Waiting for input`, `Live`, `Selected hand missing`, `Input interrupted`, `Processing error`, or `Server offline`.
- **Calibrate hand**: Opens or closes the interactive hand calibration drawer in the bottom-right corner.
- **Pause view / Resume view**: Freezes the webpage display for inspection (**does not** stop active physical hardware control).
- **Fullscreen**: Toggles fullscreen mode (press `F11` if blocked by the browser).

#### Screen Recording

1. Open the console in Chrome or Edge via `127.0.0.1`, `localhost`, or HTTPS. Click **Record** in the header, choose the current console tab in the browser prompt, and click Share.
2. The red button displays the elapsed recording time. It captures visible content of the selected tab (camera, 3D simulation, panels, and notices) without audio and without uploading anything to a server.
3. Click **Stop recording** or use the browser's Stop sharing button. The video downloads automatically as MP4 or WebM depending on browser support. If the download does not start automatically, click **Download video** in the notice bar.

Recording works independently of Pause view and hardware control. Video data is buffered in browser memory, so split long demos into shorter clips and stop/download before refreshing or closing the page.

### 2.2 Hardware Control (Left Panel)

Available in `live` mode when hardware is enabled (shown as **Unavailable** in `video` mode or with `--no-hardware`).

- **Workflow**: **Connect** → **Start** → **Stop** → **Disconnect**.
- **Safety Protections**:
  - Smooth ramp-in when starting control;
  - Holds the current pose when hand tracking is lost, and **automatically stops after 30 seconds of continuous loss**;
  - Stopping releases the motors;
  - Switching cameras, starting calibration, or closing the tab automatically stops control; click **Start** manually to resume.

### 2.3 Camera & Image Settings (Right Panel, `live` Mode Only)

- **Camera**: Select a color camera from the dropdown; supports **Refresh** and **Switch camera / Reopen** (hot-switching without restarting the service).
- **Brightness**: Drag the slider and release to apply; supports **Reset**.
- **Exposure**: **Auto exposure** is enabled by default. Uncheck it to adjust exposure manually via the slider or numeric input (`ms`); supports **Reset exposure**. Lowering exposure time in well-lit environments helps reduce motion blur.

### 2.4 Main Viewports

**Resizing Viewports**: On desktop screens, drag the splitter bars between viewports—vertical bars adjust column width, and the horizontal bar adjusts the height of stacked viewports. The camera feed preserves its aspect ratio with letterboxing as needed. Double-click any splitter to reset the current layout to its default proportions. You can also focus a splitter with `Tab`, nudge it with arrow keys, and press `Home` to reset.

The browser remembers proportions separately for the two-view and three-view layouts. Narrow single-column layouts reflow automatically without splitters.

- **01 · CAMERA**: Live camera feed overlaid with 2D hand landmarks; shows resolution in the bottom-right corner.
- **02 · HUMAN HAND** (hidden by default): Check **3D skeleton** in the bottom toolbar to show. Supports **drag to rotate, scroll to zoom, and double-click to reset**.
- **03 · ROBOT HAND**: Real-time Dex5-S retargeting simulation. Supports **drag to rotate, scroll to zoom, and double-click to reset**. **Lock wrist orientation** in the top-right corner is checked by default; uncheck it to let the robot hand rotate with your palm.

### 2.5 Tuning & View Toggles (Bottom Toolbar)

- **Hand EMA smoothing** (`0`–`99`, default `50`): Higher values give smoother motion with slightly higher latency; `0` disables smoothing. Applied on slider release.
- **Hand detection confidence** (`0.01`–`1.00`, default `0.30`): Higher values filter more strictly; lower values may increase false positives.
- **View Options**:
  - `3D skeleton` / `Metrics`: Toggle visibility of the 3D hand skeleton card and performance metrics bar.
  - `Lock skeleton wrist` / `Joint IDs` / **Reset 3D view**: Control the 3D hand skeleton display and camera angle.
  - Finger color legend on the right: Thumb, Index, Middle, Ring, Pinky.

### 2.6 Interactive Hand Calibration

When changing cameras, switching vision backends, or changing operators, click **Calibrate hand** in the header for a 5-step calibration (~30 seconds):

1. Click **Start calibration**, place your target hand in view, and confirm the panel shows the detected hand side.
2. Complete the 5 steps (hold each pose and click **Capture**):
   - `1/5 Open hand` (30 frames): Fingers naturally extended and facing the camera;
   - `2/5`–`5/5` (25 frames each): Pinch thumb to index, middle, ring, and pinky fingertips in turn (use **Skip step** if needed).
3. Click **Apply & save**: Automatically backs up `config/retarget.yaml`, writes the calibrated parameters, and applies them live without restarting.

---

## 3. Typical Workflows

- **Simulation / Video Mode**: Run `./start.sh --mode video` (or `./start.sh --mode live --no-hardware`) → open the Web console and confirm `Live` status → tune EMA and confidence as needed.
- **Physical Hardware Mode**: Start the external Dex5-S DDS bridge → run `./start.sh --mode live` → select your camera (run hand calibration on first use) → click **Connect → Start**; when finished, click **Stop → Disconnect**.

---

## 4. Troubleshooting

| Symptom | Resolution |
|---|---|
| Status shows `Server offline` | Verify `./start.sh` is running via `./status.sh` or inspect `runtime/showcase.log`. |
| Camera list is empty or cannot switch | Available only in `live` mode; ensure the camera is not in use by another app and click **Refresh**. |
| Brightness / Exposure cannot be adjusted | Some cameras do not support these V4L2 controls; manual exposure requires unchecking **Auto exposure** first. |
| Cannot click **Start** | Ensure you have clicked **Connect**, the camera is ready, and the demo was not launched with `--no-hardware` or `--mode video`. |
| Hand is visible but status says `Selected hand missing` | Check that `retarget.hand` (`left` / `right`) in `config/exhibition.json` matches your hand, or lower **Hand detection confidence**. |
