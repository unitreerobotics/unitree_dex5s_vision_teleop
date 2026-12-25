<div align="center">
  <h1 align="center">Unitree Dex5-S Vision Teleoperation</h1>
  <a href="https://www.unitree.com/" target="_blank">
    <img src="https://www.unitree.com/images/0079f8938336436e955ea3a98c4e1e59.svg" alt="Unitree LOGO" width="15%">
  </a>
  <p align="center"><b> Unitree Dex5-S 灵巧手单目视觉遥操作系统</b></p>
  <p align="center">
    <a href="README.md">English</a> | <b>简体中文</b>
  </p>
  <p align="center">
    <a href="#项目亮点">项目亮点</a> ·
    <a href="#快速安装">快速安装</a> ·
    <a href="#运行演示">运行演示</a> ·
    <a href="#换相机--换使用者手部标定">手部标定</a> ·
    <a href="#实物硬件接入dex5-s-dds-bridge">实物接入</a> ·
    <a href="#配置说明">配置说明</a>
  </p>
  <p align="center">
    <a href="#项目亮点"><img src="https://img.shields.io/badge/Hand-Unitree%20Dex5--S%20(22--DoF)-black" alt="Unitree Dex5-S"></a>
    <a href="docs/web_ui_guide_zh.md"><img src="https://img.shields.io/badge/UI-Live%20Web%20Console-2E8B57" alt="Live Web Console"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD--3--Clause-blue" alt="BSD-3-Clause"></a>
  </p>
</div>

<p align="center">
  <img src="docs/demo_ui.webp" alt="Unitree Dex5-S 视觉遥操作演示" width="720" />
</p>

## 亮点

- **多模式运行**：
  - `live`：USB 相机实时手部追踪 + 仿真可视化，可选接入 Dex5-S 实物控制。
  - `video`：离线视频推理与仿真回放。
- **单目视觉追踪**：仅需一台普通 USB 相机即可追踪裸手动作，无需深度相机或数据手套。
- **自适应对指重定向**：针对 Dex5-S 优化，既能流畅完成张手、握拳等动作，也能精准还原细微的捏合动作。
- **引导式交互标定**：更换操作者或相机型号后，按屏幕提示完成 5 个简单动作即可快速校准。
- **Web 实时控制台**：同屏展示 3D 人手骨架和灵巧手实时仿真，两个视图均支持拖动旋转和滚轮缩放（详见 [Web 控制台使用指南](docs/web_ui_guide_zh.md)）。
- **安全保护**：实物模式需手动点击 **连接实物 → 开始控制**；支持启动斜坡平滑、丢手保持与超时自动停控。

## 目录结构

```text
config/                  # 启动配置 (exhibition.json) 与重定向参数 (retarget.yaml)
vision/                  # 视觉推理封装、相机热切换、EMA 平滑与 Web 流推送
scripts/                 # 进程监管与自检脚本 (demo.py)
tests/                   # 单元测试
retarget/                # 视觉关键点到关节角的运动学重定向
showcase/                # Web 展示服务、在线标定、渲染器和静态资源
hardware/                # 视觉遥操作的 DDS 驱动
assets/robots/unitree_dex5s/ # 模型与网格
third_party/             # 子模块
models/                  # 本地模型权重
videos/                  # 示例视频与录制脚本 (record_video.sh)
```

## 环境要求

- **操作系统**：Linux x86_64
- **Python**：3.10
- **GPU**：推荐使用 NVIDIA 独显和 CUDA 运行 HaMeR。MediaPipe 可在 CPU 上运行。
- **相机设备**（`live` 模式）：支持标准 USB 相机，推荐分辨率不低于 720p、帧率不低于 30Hz。
- **系统依赖**：

```bash
sudo apt update
sudo apt install -y git python3.10 python3.10-venv python3.10-dev build-essential \
    libusb-1.0-0 libgl1 libegl1 libglu1-mesa libosmesa6 libx11-6 libxrandr2 \
    libxinerama1 libxcursor1 libxi6 v4l-utils ffmpeg
```

## 快速安装

### 1. 克隆仓库并初始化子模块

仓库内的 `assets/robots/unitree_dex5s/` 包含左右手模型和 `meshes/` 网格。重定向与默认三维画面使用 URDF 模型。

实物控制使用 [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) 子模块。启动脚本会自动将 SDK 加入 Python 搜索路径。

```bash
git clone <YOUR_REPO_URL> unitree_dex5s_vision_teleop
cd unitree_dex5s_vision_teleop

git submodule update --init third_party/unitree_sdk2_python
```

### 2. 创建 Python 虚拟环境并安装依赖

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel

pip install -r requirements.txt
pip install --no-build-isolation -r requirements-chumpy.txt
```

> 默认 `config/exhibition.json` 中 `retarget_python` / `vision_python` 为 `"auto"`，会优先使用 `envs/runtime/bin/python`（如存在且可执行），否则使用启动脚本当前的 Python 解释器。

### 3. 选择并准备视觉后端（仅 `video` / `live` 模式需要）

启动、自检和标定默认使用 `--backend hamer`。如果视觉环境中的 PyTorch 无法使用 CUDA，程序会自动切换到 MediaPipe，无需准备 HaMeR 权重。指定 `--backend mediapipe` 可直接使用 CPU。

| 推荐硬件 | 后端 | 手部检测与重建 |
|---|---|---|
| NVIDIA 独显 | `hamer` | 内置 MediaPipe 检测手框和左右手，HaMeR 重建 3D 关键点 |
| CPU | `mediapipe`（自动回退） | MediaPipe Hands 直接输出手部关键点，无需额外下载权重 |

#### MediaPipe（CPU）

依赖已包含在 `requirements.txt` 中，直接指定 `--backend mediapipe` 即可启动：

```bash
./check.sh --mode live --no-hardware --backend mediapipe
./start.sh --mode live --no-hardware --backend mediapipe
```

#### HaMeR（NVIDIA 独显）

HaMeR 后端需要单独准备模型源码与权重，2D 手框与左右手分类由内置 MediaPipe 提供。完整配置步骤请参考 [HaMeR 配置指南](docs/hamer_setup_zh.md)。准备完成后执行：

```bash
./check.sh --mode live --no-hardware --backend hamer
./start.sh --mode live --no-hardware --backend hamer
```

## 运行演示

在激活 Python 环境后执行：

```bash
# 0. 可选：录制一段示例视频（用于 video 模式，默认读取 config/exhibition.json 的相机与分辨率）
./videos/record_video.sh -t 15 -o videos/demo_hand.mp4

# 1. 离线视频模式（当前默认已配置 input.video 为 videos/demo_hand.mp4）
./check.sh --mode video
./start.sh --mode video

# 2. 实时相机 + 纯仿真模式
./check.sh --mode live --no-hardware
./start.sh --mode live --no-hardware

# 3. 实时相机 + 实物控制模式（需先启动外部 Dex5-S DDS 桥接程序）
./check.sh --mode live
./start.sh --mode live
```

启动后在浏览器访问 **http://127.0.0.1:8090**（各区域界面说明与操作方法详见 [Web 控制台使用指南](docs/web_ui_guide_zh.md)）。使用 `Ctrl+C` 或 `./stop.sh` 停止服务，`./status.sh` 查看运行状态。

## 换相机 / 换使用者手部标定

更换摄像头、切换视觉后端（`hamer` / `mediapipe`）或更换不同手型的操作者时，可直接在 Web 界面右上角点击 **手部标定**：

1. 点击 **开始标定**，按页面提示依次采集 **1. 五指自然张开** 与 **2~5. 拇指分别对食指/中指/无名指/小指捏合**（共 5 步，约 30 秒）；
2. 完成后点击 **应用并保存**，自动校准手指比例与对指阈值（`segment_scaling`、`pinch_scaling`、`pinch_thresholds`），**无需重启服务即可实时生效**。

> 如需在命令行单独标定或输出到指定配置文件，也可运行 `./calibrate.sh`（支持 `--backend` / `--hand` / `--camera` / `--output`）。

## 实物硬件接入（Dex5-S DDS Bridge）

本开源仓库**不包含**宇树闭源实物桥接程序（`dex5_lonicera`）及单机标定文件。如需控制实物 Dex5-S 灵巧手：

1. 前往宇树官方 [Dex5-S SDK 开发指南](https://support.unitree.com/home/zh/Dex5-S_Development_Guide/Dex5-S%20SDK)，下载适用于硬件的 SDK，并按照指南了解使用方法和完成硬件配置。
2. 在独立终端中启动桥接程序，或通过环境变量指定桥接目录后使用包装脚本：

   ```bash
   export DEX5_BRIDGE_DIR=/path/to/dex5_lonicera_package
   ./bridge.sh <你的桥接启动参数>
   ```

3. 在 `config/exhibition.json` 中配置正确的 `hardware.dds_interface`（网卡名）和 `hardware.dds_domain`，确保与桥接程序一致。
4. 启动 `./start.sh --mode live`，在网页中点击 **连接实物 → 开始控制**。

## 配置说明

编辑 `config/exhibition.json`：

| 配置项 | 说明 |
|---|---|
| `retarget_python` / `vision_python` | 重定向与视觉推理的 Python 解释器，默认 `"auto"` |
| `server.host` / `server.port` | Web 服务监听地址与端口，默认 `127.0.0.1:8090` |
| `input.backend` | `"hamer"`（默认，独显）或 `"mediapipe"`（CPU） |
| `input.camera` | 相机索引（如 `"0"`）或设备路径（如 `"/dev/video0"`） |
| `input.video` | `video` 模式使用的视频文件路径（可用 `./videos/record_video.sh` 录制） |
| `input.hamer_dir` / `hamer_trt` | HaMeR 仓库路径（可用 `HAMER_DIR` 覆盖）与可选 TensorRT FP16 引擎路径 |
| `input.ema_alpha` / `input.confidence` | 视觉关键点平滑系数与检测置信度阈值 |
| `retarget.hand` | 目标手侧：`"right"` 或 `"left"` |
| `retarget.config` | 重定向参数文件，默认 `"config/retarget.yaml"` |
| `hardware.dds_interface` / `dds_domain` | 实物 DDS 网卡与域 ID |
| `hardware.large_motor_kp` / `kd` 等 | 大小电机 PD 增益参数 |

## 运行测试

```bash
python -m pytest tests vision/tests -q
```

## 开源协议

- 本项目采用 [BSD 3-Clause License](LICENSE)。
- 第三方组件与外部依赖的协议声明详见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
