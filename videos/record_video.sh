#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
CONFIG_PATH="$PROJECT_ROOT/config/exhibition.json"

DEVICE=""
OUTPUT="$SCRIPT_DIR/sample.mp4"
SIZE=""
FPS=30
DURATION=""
INPUT_FORMAT="mjpeg"

usage() {
    cat <<'EOF'
用法: ./videos/record_video.sh [选项]

录制 USB 摄像头视频（H.264 MP4），用作 --mode video 的示例视频。
默认读取 config/exhibition.json 中的 camera / width / height。

选项:
  -d, --device <dev>      摄像头设备或索引，如 /dev/video0 或 0
  -o, --output <path>     输出视频路径（默认: videos/sample.mp4）
  -s, --size <WxH>        分辨率，如 640x480 或 1280x720
  -r, --fps <fps>         帧率（默认: 30）
  -t, --duration <sec>    可选，录制时长（秒）；不指定则按 q 或 Ctrl+C 停止
  -f, --format <fmt>      v4l2 输入格式（默认: mjpeg；部分设备可试 yuyv422）
  -h, --help              显示此帮助信息

示例:
  ./videos/record_video.sh
  ./videos/record_video.sh -t 15 -o videos/demo_hand.mp4
  ./videos/record_video.sh -d /dev/video0 -s 1280x720 -r 60
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -d|--device)
            [[ $# -ge 2 ]] || { echo "错误: $1 需要参数" >&2; exit 2; }
            DEVICE="$2"; shift 2 ;;
        -o|--output)
            [[ $# -ge 2 ]] || { echo "错误: $1 需要参数" >&2; exit 2; }
            OUTPUT="$2"; shift 2 ;;
        -s|--size)
            [[ $# -ge 2 ]] || { echo "错误: $1 需要参数" >&2; exit 2; }
            SIZE="$2"; shift 2 ;;
        -r|--fps)
            [[ $# -ge 2 ]] || { echo "错误: $1 需要参数" >&2; exit 2; }
            FPS="$2"; shift 2 ;;
        -t|--duration)
            [[ $# -ge 2 ]] || { echo "错误: $1 需要参数" >&2; exit 2; }
            DURATION="$2"; shift 2 ;;
        -f|--format)
            [[ $# -ge 2 ]] || { echo "错误: $1 需要参数" >&2; exit 2; }
            INPUT_FORMAT="$2"; shift 2 ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "错误: 未知参数 '$1'" >&2
            usage >&2
            exit 2 ;;
    esac
done

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "错误: 未找到 ffmpeg，请先安装: sudo apt install -y ffmpeg" >&2
    exit 1
fi

# 从 config/exhibition.json 读取默认相机和分辨率（仅在未通过参数指定时）
if [[ -f "$CONFIG_PATH" ]] && command -v python3 >/dev/null 2>&1; then
    if [[ -z "$DEVICE" ]]; then
        DEVICE="$(python3 -c '
import json, sys
try:
    cam = str(json.load(open(sys.argv[1])).get("input", {}).get("camera", "")).strip()
    if cam.isdigit():
        print(f"/dev/video{cam}")
    elif cam:
        print(cam)
except Exception:
    pass
' "$CONFIG_PATH")"
    fi
    if [[ -z "$SIZE" ]]; then
        SIZE="$(python3 -c '
import json, sys
try:
    inp = json.load(open(sys.argv[1])).get("input", {})
    w, h = inp.get("width"), inp.get("height")
    if w and h:
        print(f"{int(w)}x{int(h)}")
except Exception:
    pass
' "$CONFIG_PATH")"
    fi
fi

DEVICE="${DEVICE:-/dev/video0}"
SIZE="${SIZE:-640x480}"

if [[ "$DEVICE" =~ ^[0-9]+$ ]]; then
    DEVICE="/dev/video$DEVICE"
fi

if [[ ! -e "$DEVICE" ]]; then
    echo "错误: 找不到摄像头设备 '$DEVICE'" >&2
    echo "可用设备:" >&2
    ls -1 /dev/video* 2>/dev/null || echo "  (未检测到 /dev/video*)" >&2
    exit 1
fi

mkdir -p "$(dirname -- "$OUTPUT")"

echo "开始录制:"
echo "  设备:   $DEVICE ($INPUT_FORMAT)"
echo "  分辨率: $SIZE @ ${FPS}fps"
echo "  输出:   $OUTPUT"
if [[ -n "$DURATION" ]]; then
    echo "  时长:   ${DURATION}s"
else
    echo "  提示:   按 q 或 Ctrl+C 停止录制"
fi
echo

cmd=(
    ffmpeg -y -hide_banner -loglevel warning -stats
    -f v4l2
    -input_format "$INPUT_FORMAT"
    -framerate "$FPS"
    -video_size "$SIZE"
    -i "$DEVICE"
)
if [[ -n "$DURATION" ]]; then
    cmd+=(-t "$DURATION")
fi
cmd+=(
    -an
    -c:v libx264
    -preset veryfast
    -crf 23
    -pix_fmt yuv420p
    -movflags +faststart
    "$OUTPUT"
)

set +e
"${cmd[@]}"
status=$?
set -e

if [[ -s "$OUTPUT" ]]; then
    rel_path="$(python3 -c '
import os, sys
root, out = os.path.realpath(sys.argv[1]), os.path.realpath(sys.argv[2])
try:
    rel = os.path.relpath(out, root)
    print(out if rel.startswith("..") else rel)
except ValueError:
    print(out)
' "$PROJECT_ROOT" "$OUTPUT")"
    size_human="$(du -h "$OUTPUT" | cut -f1)"
    echo
    echo "录制完成: $OUTPUT ($size_human)"
    echo
    echo "在 config/exhibition.json 中设置:"
    echo "  \"input\": { ..., \"video\": \"$rel_path\" }"
    echo "然后运行:"
    echo "  ./check.sh --mode video"
    echo "  ./start.sh --mode video"
    exit 0
fi

echo "录制失败 (exit=$status)" >&2
exit "${status:-1}"
