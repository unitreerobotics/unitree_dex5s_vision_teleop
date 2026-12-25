# HaMeR 视觉后端配置指南

[English](hamer_setup.md) | 简体中文

`--backend hamer`（NVIDIA 独显默认模式）由 **内置 MediaPipe 2D 手部检测 + HaMeR 3D 重建** 组成。

本项目已在 [requirements.txt](../requirements.txt) 与 [requirements-chumpy.txt](../requirements-chumpy.txt) 中包含 HaMeR 推理所需依赖，无需再按上游 HaMeR 仓库重复安装环境；启动脚本会自动将 HaMeR 目录加入 `PYTHONPATH`。

## 1. 准备 HaMeR 源码、重建权重与 MANO 模型

### 1.1 克隆 HaMeR 并下载重建权重

在仓库根目录执行：

```bash
git clone https://github.com/geopavlakos/hamer.git third_party/hamer
cd third_party/hamer
bash fetch_demo_data.sh
cd -
```

下载完成后会生成 `third_party/hamer/_DATA/hamer_ckpts/checkpoints/hamer.ckpt`。

### 1.2 下载并放置 MANO 模型

前往 [MANO 官网](https://mano.is.tue.mpg.de/) 注册并下载 `MANO_RIGHT.pkl`，将其放置（或软链接）到：

```text
third_party/hamer/_DATA/data/mano/MANO_RIGHT.pkl
```

> **注意**：MANO 模型需用户自行注册获取，不随本仓库代码分发，请自行阅读并遵守 MANO 官网的许可条款。

### 1.3 自定义路径（可选）

如果 HaMeR 仓库不在默认的 `third_party/hamer`，可通过以下任一方式指定：

- 在 `config/exhibition.json` 中修改 `input.hamer_dir`；
- 或设置环境变量 `export HAMER_DIR=/path/to/hamer`（优先级高于配置文件）。

## 2. 目录结构核对

2D 手框与左右手分类由内置 MediaPipe（Apache 2.0）完成，无需额外下载检测器权重。完成上述步骤后，关键文件位置如下：

```text
third_party/hamer/
└── _DATA/
    ├── data/mano/MANO_RIGHT.pkl
    └── hamer_ckpts/checkpoints/hamer.ckpt
```

## 3. 可选：使用 TensorRT FP16 引擎

如果已自行将 HaMeR 主干导出为 TensorRT FP16 引擎，可在 `config/exhibition.json` 中配置 `input.hamer_trt` 指向引擎文件路径：

- 引擎输入：`img`，形状 `(B, 3, 256, 256)`
- 引擎输出：`pred_keypoints_3d`，形状 `(B, 21, 3)`；`pred_cam`，形状 `(B, 3)`

启用 `input.hamer_trt` 后无需克隆 `third_party/hamer` 源码。

## 4. 自检并启动

```bash
./check.sh --mode live --no-hardware --backend hamer
./start.sh --mode live --no-hardware --backend hamer
```

若 `./check.sh` 提示缺少 `third_party/hamer`，请按第 1～2 节核对路径；若未检测到可用 CUDA，启动脚本会自动回退到 MediaPipe（CPU）模式。
