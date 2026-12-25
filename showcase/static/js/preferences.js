// Keep the original Chinese copy as the key, including messages from the local API.
const english = {
  '宇树 Unitree': 'Unitree',
  '等待视觉输入': 'Waiting for input',
  '手部标定': 'Calibrate hand',
  '暂停画面': 'Pause view',
  '继续画面': 'Resume view',
  '全屏展示': 'Fullscreen',
  '录屏': 'Record', '停止录屏': 'Stop recording',
  '选择当前标签页录制，不含声音': 'Select this tab to record without audio',
  '选择画面…': 'Select source…',
  '下载视频': 'Download video', '关闭录屏提示': 'Dismiss recording notice',
  '录屏已结束，若未自动下载，请点击下载视频。': 'Recording finished. If the download didn’t start, click Download video.',
  '录屏中断，已保留可用片段。': 'Recording interrupted. A partial clip is available.',
  '未能录制视频，请重试。': 'Could not record video. Please try again.',
  '已取消录屏或未授予共享权限。': 'Recording canceled or screen sharing denied.',
  '当前环境不支持录屏，请使用新版 Chrome 或 Edge 通过 localhost、127.0.0.1 或 HTTPS 访问。': 'Recording unavailable. Use a recent Chrome or Edge on localhost, 127.0.0.1 or HTTPS.',
  '实物控制 ·': 'Hardware ·',
  '未连接': 'Disconnected',
  '连接后点击开始控制；无手时保持当前实测姿态': 'Connect, then click Start. Without a hand, the robot holds its measured pose.',
  '无手保持姿态；丢手30秒后停控。停止会释放电机；暂停画面仍继续控制。': 'The robot holds its pose for 30 s after losing tracking, then stops. Stopping releases the motors. Pausing the view keeps control active.',
  '连接实物': 'Connect',
  '开始控制': 'Start',
  '停止控制': 'Stop',
  '断开连接': 'Disconnect',
  '相机设备选择': 'Camera selection',
  '相机设备': 'Camera',
  '正在读取设备列表…': 'Loading cameras…',
  '刷新设备': 'Refresh',
  '切换相机': 'Switch camera',
  '请选择彩色相机。切换时会停止实物控制，画面恢复后需手动重新开始。': 'Select a color camera. Switching stops hardware control. Restart it manually when video resumes.',
  '亮度': 'Brightness',
  '恢复默认': 'Reset',
  '相机连接后可调节亮度。': 'Connect a camera to adjust brightness.',
  '自动曝光': 'Auto exposure',
  '曝光时间': 'Exposure',
  '曝光时间（毫秒）': 'Exposure time (ms)',
  '恢复曝光默认': 'Reset exposure',
  '关闭自动曝光后可手动调节曝光时间。': 'Turn off auto exposure to set exposure manually.',
  '相机与 2D 手部骨骼': 'Camera & 2D landmarks',
  '实时相机及 2D 手部骨骼': 'Live camera with 2D hand landmarks',
  '等待相机实时图像': 'Waiting for camera feed',
  '启动视觉输入后自动连接': 'Connects automatically when vision starts',
  '同帧图像 / 关键点叠加': 'Synchronized landmark overlay',
  '3D 手部骨架': '3D hand skeleton',
  '可拖动旋转和滚轮缩放的 3D 手部骨架': '3D hand skeleton. Drag to rotate and scroll to zoom.',
  '等待手部关键点': 'Waiting for hand landmarks',
  '拖动旋转 · 滚轮缩放 · 双击复位': 'Drag to rotate · Scroll to zoom · Double-click to reset',
  '手腕位置固定 · 米制原始骨架': 'Fixed wrist · Raw skeleton in meters',
  'Retarget 仿真结果': 'Retargeting simulation',
  '锁定手腕朝向': 'Lock wrist orientation',
  'Viser 3D 机械手仿真': 'Viser 3D robot hand simulation',
  '机器人手重定向仿真': 'Robot hand retargeting simulation',
  '等待重定向结果': 'Waiting for retargeting',
  '机器人关节输出': 'Robot joint output',
  '展示帧率': 'Display rate',
  '重定向与仿真渲染': 'Retargeting & rendering',
  '最新帧到达距今': 'Frame age',
  '同步帧编号': 'Frame ID',
  '人手检测 EMA 平滑强度': 'Hand EMA smoothing',
  '等待推理连接': 'Waiting for inference',
  '人手检测置信度阈值': 'Hand detection confidence',
  '调整左侧画面宽度': 'Resize left view',
  '调整右侧画面宽度': 'Resize right view',
  '调整上下画面高度': 'Resize stacked views',
  '左右拖动调整宽度，双击恢复默认': 'Drag horizontally to resize. Double-click to reset.',
  '上下拖动调整高度，双击恢复默认': 'Drag vertically to resize. Double-click to reset.',
  '显示 3D 手部骨架': '3D skeleton',
  '显示性能指标': 'Metrics',
  '3D 骨架锁定手腕': 'Lock skeleton wrist',
  '显示关节编号': 'Joint IDs',
  '复位 3D 视角': 'Reset 3D view',
  '拇指': 'Thumb', '食指': 'Index', '中指': 'Middle', '无名指': 'Ring', '小指': 'Pinky',
  '等待视觉输入连接。未检测到手时，机器人保留最后姿态。': 'Waiting for input. The robot holds its last pose when no hand is detected.',
  '手部交互标定': 'Hand calibration',
  '待开始': 'Idle',
  '关闭标定面板': 'Close calibration',
  '换相机或换使用者时，可按 5 步提示校准手指比例与对指阈值，应用后实时生效并自动保存。': 'After changing cameras or users, follow five steps to calibrate finger proportions and pinch thresholds. Applying saves the settings immediately.',
  '等待手部检测': 'Waiting for a hand',
  '取消': 'Cancel', '跳过此步': 'Skip step', '开始标定': 'Start calibration',
  '采集本步': 'Capture', '应用并保存': 'Apply & save',

  // Live view and tuning
  '实时连接': 'Live', '未检测到所选手': 'Selected hand missing',
  '输入已中断': 'Input interrupted', '处理出错': 'Processing error',
  '处理失败，请检查展示服务终端。': 'Processing failed. Check the showcase server console.',
  '等待视觉输入连接。': 'Waiting for vision input.',
  '输入已中断，当前显示最后一帧。': 'Input interrupted. Showing the last frame.',
  '未检测到所选手，机器人保留最后姿态。': 'Selected hand missing. The robot holds its last pose.',
  '同一帧相机叠加图、3D 关键点与仿真结果同步展示。': 'Camera overlay, 3D landmarks and simulation show the same frame.',
  '左手': 'Left hand', '右手': 'Right hand',
  '展示服务断开': 'Server offline',
  '无法连接本地展示服务：': 'Cannot connect to the local showcase server: ',
  '浏览器未允许全屏，可使用 F11。': 'Fullscreen blocked. Try F11.',
  '实时或视频模式可调节。': 'Available in live or video mode.',
  '正在保存…': 'Saving…',
  '已生效 · 越大越平滑，延迟越高；0 关闭。': 'Active · Higher values increase smoothing and latency. 0 disables smoothing.',
  '已保存，等待推理帧应用 · 越大越平滑，延迟越高；0 关闭。': 'Saved, awaiting inference · Higher values add smoothing and latency. 0 disables smoothing.',
  '已生效 · 越高筛选越严格；过低可能误检。': 'Active · Higher values filter more strictly. Low values can cause false positives.',
  '已保存，等待推理帧应用 · 越高筛选越严格。': 'Saved, awaiting inference · Higher values filter more strictly.',
  '调节 EMA 失败': 'Could not set EMA smoothing.',
  '调节置信度失败': 'Could not set confidence.',
  '请在实时或视频推理模式下调节 EMA': 'Set EMA smoothing in live or video mode.',
  '平滑强度必须是 0～99 的整数': 'Smoothing must be an integer from 0 to 99.',
  '请在实时或视频推理模式下调节置信度阈值': 'Set confidence in live or video mode.',
  '置信度阈值必须在 0.01～1.00 之间': 'Confidence must be between 0.01 and 1.00.',

  // Camera
  '范围 ': 'Range ', '～': '–', ' · 默认 ': ' · Default ',
  '实时相机模式下可调节亮度。': 'Brightness is available in live mode.',
  '正在读取亮度设置…': 'Reading brightness…',
  '该相机不支持亮度调节。': 'Brightness control is unsupported.',
  '当前相机亮度暂不可调整。': 'Brightness is temporarily unavailable.',
  '拖动滑块，松开后立即生效；恢复默认使用当前相机的设备默认值。': 'Release the slider to apply. Reset restores the camera default.',
  '亮度设置暂不可用，请刷新设备后重试。': 'Brightness unavailable. Refresh cameras and retry.',
  '调节亮度失败': 'Could not adjust brightness.',
  '实时相机模式下可调节曝光。': 'Exposure is available in live mode.',
  '相机连接后可调节曝光。': 'Connect a camera to adjust exposure.',
  '正在读取曝光设置…': 'Reading exposure…',
  '该相机不支持曝光控制。': 'Exposure control is unsupported.',
  '自动曝光已开启；关闭后可手动调节。默认曝光时间 ': 'Turn off auto exposure for manual control. Default: ',
  ' ms。': ' ms.', '曝光时间 ': 'Exposure ', ' ms，默认 ': ' ms, default ',
  ' ms。曝光过长可能出现运动模糊。': ' ms. Long exposures can blur motion.',
  '曝光设置暂不可用，请刷新设备后重试。': 'Exposure unavailable. Refresh cameras and retry.',
  '调节曝光失败': 'Could not adjust exposure.',
  '请按设备范围与步长填写曝光时间。': 'Use the camera’s exposure range and step.',
  '重新打开': 'Reopen',
  '当前为演示或视频模式，请启动 live 实时模式后选择相机。': 'Demo or video mode. Start live mode to select a camera.',
  '正在切换相机输入，模型保持加载，请稍候…': 'Switching cameras with the model loaded…',
  '正在打开相机并加载模型，请稍候…': 'Opening camera and loading model…',
  '相机未返回画面，请刷新设备并选择其他彩色相机。': 'No frames received. Refresh and select another color camera.',
  '当前相机：': 'Current camera: ',
  '。切换会停止实物控制，恢复后需手动重新开始。': '. Switching stops hardware control. Restart it manually when video resumes.',
  '未发现可用彩色相机': 'No color camera available',
  '设备列表暂不可用，请点击刷新重试。': 'Camera list unavailable. Click Refresh to retry.',
  '切换失败': 'Camera switch failed.',
  '不可用': 'Unavailable', '辅助数据': 'Metadata', '深度': 'Depth', '红外 / 灰度': 'Infrared / grayscale',
  '彩色': 'Color', '不支持的图像格式': 'Unsupported image format',
  '无访问权限': 'Access denied', '暂不可用': 'Temporarily unavailable',
  '该相机未提供曝光时间控制': 'This camera has no exposure time control.',
  '相机的自动曝光接口不受支持': 'Unsupported auto exposure interface.',
  '该输入不支持设备曝光调节': 'Exposure control unavailable for this input.',
  '曝光时间超出设备范围或不符合步长': 'Exposure is outside the camera range or step.',
  '请先关闭自动曝光，再调节曝光时间': 'Disable auto exposure first.',
  '当前曝光时间暂不可调整': 'Exposure time is temporarily unavailable.',
  '当前相机不支持切换自动曝光': 'This camera cannot switch auto exposure modes.',
  '当前设备无法恢复曝光默认值': 'This camera cannot reset exposure.',
  '曝光时间仍不可写，恢复默认失败': 'Exposure remains read-only. Reset failed.',
  '未知曝光操作': 'Unknown exposure action.',
  '该输入不支持设备亮度调节': 'Brightness control unavailable for this input.',
  '该相机不支持亮度调节': 'Brightness control unsupported.',
  '当前相机亮度暂不可调整': 'Brightness temporarily unavailable.',
  '相机未提供可用的亮度控制': 'No brightness control available.',
  '请在实时模式下等待相机连接后调节亮度': 'Connect a live camera before adjusting brightness.',
  '当前相机已切换或尚未就绪，请等待画面恢复后重试': 'Camera changed or unavailable. Retry when video resumes.',
  '亮度必须为整数': 'Brightness must be an integer.',
  '请等待实时相机连接后调节曝光': 'Connect a live camera before adjusting exposure.',
  '曝光操作或参数无效': 'Invalid exposure action or value.',
  '相机打开失败': 'Could not open camera.',
  '请在实时相机模式下切换设备': 'Switch devices in live mode.',
  '请选择有效的相机编号': 'Select a valid camera ID.',
  '该设备不是可用的彩色相机，请刷新设备列表': 'No color feed available. Refresh cameras.',
  '无法打开所选相机，请检查占用、USB 连接或选择其他设备。': 'Cannot open camera. Check USB and other camera users, or choose another device.',
  '相机未返回画面，可重新打开或选择其他相机。': 'No frames received. Reopen or select another camera.',

  // Hardware
  '连接中': 'Connecting', '已连接': 'Connected', '控制中': 'Controlling', '连接异常': 'Connection fault',
  ' · 丢手剩余 ': ' · Stop in ', ' 秒': ' s', ' · 设备反馈 ': ' · Feedback age ',
  '控制请求失败': 'Control request failed.',
  '请等待相机画面恢复后再开始控制': 'Wait for video to resume before starting control.',
  '本次启动已禁用实物': 'Hardware disabled at startup.',
  '当前机器人不支持此实物接口': 'Hardware interface unsupported by this robot.',
  '实物未连接': 'Hardware disconnected.',
  '实物控制不可用': 'Hardware control unavailable.',
  '正在连接实物并等待状态反馈': 'Connecting and waiting for hardware feedback…',
  '连接失败，请检查设备和展示服务终端': 'Connection failed. Check hardware and server console.',
  '实物已连接，尚未发送动作': 'Connected. No motion commands sent.',
  '视觉输入异常，实物控制已停止': 'Invalid vision input. Control stopped.',
  '无法读取保持位置，实物控制已停止': 'Cannot read hold position. Control stopped.',
  '未检测到手，保持当前姿态；连续丢手30秒后停止': 'No hand detected. Holding pose for up to 30 s.',
  '关节输出异常，实物控制已停止': 'Invalid joint output. Control stopped.',
  '已识别到手，正在跟随控制': 'Following detected hand.',
  '无法读取有效的实测关节位置': 'Cannot read valid joint positions.',
  '缺少控制端标识': 'Missing controller ID.',
  '另一页面正在控制实物': 'Another page controls the hardware.',
  '请先连接实物': 'Connect the hardware first.',
  '请等待有效的实时画面': 'Wait for a valid live frame.',
  '设备状态已中断，请重新连接': 'Hardware feedback lost. Reconnect.',
  '未检测到手，正在保持启动时的实测关节位置': 'No hand detected. Holding initial measured joint positions.',
  '正在控制实物': 'Hardware control active.',
  '停止指令发送失败，请检查设备和展示服务终端': 'Stop command failed. Check hardware and server console.',
  '实物控制已停止，电机已释放': 'Control stopped. Motors released.',
  '实物已断开': 'Hardware disconnected.',
  '断开失败，请检查设备和展示服务终端': 'Disconnect failed. Check hardware and server console.',
  '设备状态已中断，实物连接已关闭': 'Feedback lost. Hardware disconnected.',
  '视觉输入已中断，实物控制已停止': 'Vision input lost. Control stopped.',
  '控制页面已离线，实物控制已停止': 'Controller offline. Control stopped.',
  '实物输出异常，控制已停止，请检查展示服务终端': 'Hardware output error. Control stopped. Check server console.',
  '实物控制异常，请检查展示服务终端': 'Hardware control error. Check server console.',

  // Calibration
  '准备中': 'Preparing', '采集中': 'Capturing', '待应用': 'Review', '已生效': 'Applied',
  '已检测到左手': 'Left hand detected', '已检测到右手': 'Right hand detected',
  '未检测到左手（请将手伸入画面）': 'Move your left hand into view.',
  '未检测到右手（请将手伸入画面）': 'Move your right hand into view.',
  '实时指尖距: ': 'Fingertip gap: ', ' 帧': ' frames', ' 实测=': ' measured=',
  '重新标定': 'Recalibrate', '标定请求失败': 'Calibration request failed.',
  '1/5 五指张开': '1/5 Open hand', '2/5 食指对指': '2/5 Index pinch',
  '3/5 中指对指': '3/5 Middle pinch', '4/5 无名指对指': '4/5 Ring pinch', '5/5 小指对指': '5/5 Pinky pinch',
  '五指自然伸直张开，正对摄像头': 'Face your palm toward the camera and spread your fingers naturally',
  '大拇指与食指指尖自然捏紧': 'Touch your thumb to your index fingertip',
  '大拇指与中指指尖自然捏紧': 'Touch your thumb to your middle fingertip',
  '大拇指与无名指指尖自然捏紧': 'Touch your thumb to your ring fingertip',
  '大拇指与小指指尖自然捏紧': 'Touch your thumb to your pinky fingertip',
  '点击“开始标定”按提示完成 5 步手部校准。': 'Click “Start calibration” and follow the five steps.',
  '未采集到张开手掌样本，标定已取消。': 'No open palm samples. Calibration canceled.',
  '标定计算完成！点击“应用并保存”立即生效（自动备份原配置）。': 'Ready. Click “Apply & save” to apply now and back up the previous settings.',
  '请先停止实物控制后再开始标定': 'Stop hardware control before calibrating.',
  '当前不在待采集状态': 'Capture is currently unavailable.',
  '当前无法跳过': 'Cannot skip now.',
  '第 1 步（五指张开）为必填步骤，不可跳过': 'Step 1 (open hand) is required.',
  '尚无待应用的标定结果': 'No calibration results to apply.',
  '请先停止实物控制后再应用标定': 'Stop hardware control before applying calibration.',
  '标定已取消。': 'Calibration canceled.',
};

const dynamicMessages = [
  [/^请摆好姿势：(.+)，然后点击“采集本步”。$/, (_, pose) => translate(pose) + ', then click “Capture”.'],
  [/^正在采集 (.+)，请保持姿势稳定…$/, (_, step) => 'Capturing ' + translate(step) + '. Hold still…'],
  [/^已写入 (.+) 并实时热更新生效！（备份：(.+)）$/, 'Saved and applied $1 (backup: $2).'],
  [/^连续([\d.]+)秒未检测到所选手，实物控制已停止$/, 'Hand missing for $1 s. Control stopped.'],
  [/^亮度必须为 (.+) 至 (.+) 之间、步长为 (.+) 的整数$/, 'Use an integer from $1 to $2 in steps of $3.'],
  [/^无法调整相机曝光：/, 'Cannot adjust exposure: '],
  [/^无法调整相机亮度：/, 'Cannot adjust brightness: '],
  [/^曝光复位失败，原设置恢复也失败：/, 'Exposure reset and rollback failed: '],
  [/^相机读取失败，请检查设备或重新选择：/, 'Camera read failed. Check or reselect device: '],
];

function readPreference(key, fallback) {
  try { return localStorage.getItem('dex5s.' + key) || fallback; }
  catch { return fallback; }
}
let language = readPreference('language', 'zh-CN') === 'en' ? 'en' : 'zh-CN';
let theme = readPreference('theme', 'dark') === 'light' ? 'light' : 'dark';

function translate(value) {
  if (language !== 'en' || typeof value !== 'string') return value;
  if (Object.hasOwn(english, value)) return english[value];
  for (const [pattern, replacement] of dynamicMessages) {
    if (pattern.test(value)) return value.replace(pattern, replacement);
  }
  return value;
}

// Retain source strings so paused views and errors can change language without polling.
const liveLabels = new Map();
function setLabel(node, ...parts) {
  parts = parts.flat();
  liveLabels.set(node, parts);
  renderLabel(node, parts);
}

function renderLabel(node, parts) {
  const text = parts.map(translate).join('');
  if (node.textContent !== text) node.textContent = text;
}

function initPreferences() {
  const root = document.documentElement;
  const langButton = document.getElementById('language-toggle');
  const themeButton = document.getElementById('theme-toggle');
  const staticLabels = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    const original = node.data;
    const key = original.trim();
    if (Object.hasOwn(english, key)) {
      staticLabels.push(() => { node.data = original.replace(key, translate(key)); });
    }
  }
  for (const attr of ['alt', 'title', 'aria-label']) {
    for (const element of document.querySelectorAll('[' + attr + ']')) {
      const original = element.getAttribute(attr);
      staticLabels.push(() => element.setAttribute(attr, translate(original)));
    }
  }
  function render() {
    root.lang = language;
    root.dataset.theme = theme;
    for (const update of staticLabels) update();
    for (const [node, parts] of liveLabels) renderLabel(node, parts);
    langButton.textContent = language === 'en' ? '中文' : 'English';
    langButton.lang = language === 'en' ? 'zh-CN' : 'en';
    themeButton.textContent = theme === 'dark'
      ? (language === 'en' ? '☀ Light' : '☀ 浅色')
      : (language === 'en' ? '☾ Dark' : '☾ 深色');
  }
  function save(key, value) {
    try { localStorage.setItem('dex5s.' + key, value); } catch { /* Session only */ }
    render();
    if (key === 'theme') window.dispatchEvent(new Event('themechange'));
  }
  langButton.onclick = () => {
    language = language === 'en' ? 'zh-CN' : 'en';
    save('language', language);
  };
  themeButton.onclick = () => {
    theme = theme === 'dark' ? 'light' : 'dark';
    save('theme', theme);
  };
  render();
}
