"""Local Linux camera inventory and persistent camera selection."""
import errno
import fcntl
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import tempfile
import threading
import uuid


def _query_control(descriptor, identity):
    query = bytearray(68)
    struct.pack_into('I', query, 0, identity)
    try:
        fcntl.ioctl(descriptor, 0xc0445624, query, True)
    except OSError as exc:
        if exc.errno in (errno.EINVAL, errno.ENOTTY):
            return None
        raise
    minimum, maximum, step, default, flags = struct.unpack_from('iiiiI', query, 40)
    if flags & 1:
        return None
    current = bytearray(struct.pack('Ii', identity, 0))
    fcntl.ioctl(descriptor, 0xc008561b, current, True)
    return dict(min=minimum, max=maximum, step=max(step,1), default=default,
                flags=flags, type=struct.unpack_from('I', query, 4)[0],
                value=struct.unpack_from('i', current, 4)[0])


def _write_control(descriptor, identity, value):
    control = bytearray(struct.pack('Ii', identity, value))
    fcntl.ioctl(descriptor, 0xc008561c, control, True)


def _exposure_state(descriptor, camera):
    timing = _query_control(descriptor, 0x009a0902)
    if timing is None or timing['type'] != 1:
        raise ValueError('该相机未提供曝光时间控制')
    automatic = _query_control(descriptor, 0x009a0901)
    modes = []
    if automatic is not None and automatic['type'] == 3:
        for value in range(max(0, automatic['min']), min(3, automatic['max'])+1):
            menu = bytearray(44)
            struct.pack_into('II', menu, 0, 0x009a0901, value)
            try:
                fcntl.ioctl(descriptor, 0xc02c5625, menu, True)
                modes.append(value)
            except OSError as exc:
                if exc.errno != errno.EINVAL:
                    raise
    elif automatic is not None:
        raise ValueError('相机的自动曝光接口不受支持')
    auto_candidates = (automatic['default'],automatic['value'],3,0) if automatic else ()
    auto_mode = next((mode for mode in auto_candidates if mode in (0,3) and mode in modes), None)
    manual_mode = next((mode for mode in (1,2) if mode in modes), None)
    auto_writable = automatic is not None and not automatic['flags'] & (2|4|16)
    auto_enabled = automatic is not None and automatic['value'] in (0,3)
    timing_writable = not timing['flags'] & (2|4|16)
    resettable = not timing['flags'] & (2|4) and ((automatic is None and timing_writable) or
        (auto_writable and manual_mode is not None and automatic['default'] in modes))
    result = dict(camera=str(camera), supported=True, min=timing['min'], max=timing['max'],
        step=timing['step'], default=timing['default'], value=timing['value'], unit_ms=.1,
        writable=bool(timing_writable and not auto_enabled), resettable=bool(resettable),
        auto_supported=automatic is not None, auto_enabled=bool(auto_enabled),
        auto_toggle_available=bool(auto_writable and auto_mode is not None and manual_mode is not None),
        auto_value=automatic['value'] if automatic else None,
        auto_default=automatic['default'] if automatic else None)
    return result, automatic, auto_mode, manual_mode


def exposure_control(camera, action=None, value=None, enabled=None):
    """Exposure time in V4L2 units (100 microseconds); reset both exposure controls."""
    match = re.fullmatch(r'(?:/dev/video)?(\d{1,5})', str(camera))
    descriptor = None
    writing = action is not None
    try:
        if match is None:
            raise ValueError('该输入不支持设备曝光调节')
        descriptor = os.open('/dev/video'+match.group(1),
                             (os.O_RDWR if writing else os.O_RDONLY) | os.O_NONBLOCK)
        state, automatic, auto_mode, manual_mode = _exposure_state(descriptor, camera)
        if action == 'set':
            if type(value) is not int or not state['min'] <= value <= state['max'] or (value-state['min']) % state['step']:
                raise ValueError('曝光时间超出设备范围或不符合步长')
            if state['auto_enabled']:
                raise ValueError('请先关闭自动曝光，再调节曝光时间')
            if not state['writable']:
                raise ValueError('当前曝光时间暂不可调整')
            _write_control(descriptor, 0x009a0902, value)
        elif action == 'auto':
            if type(enabled) is not bool or not state['auto_toggle_available']:
                raise ValueError('当前相机不支持切换自动曝光')
            _write_control(descriptor, 0x009a0901, auto_mode if enabled else manual_mode)
        elif action == 'reset':
            if not state['resettable']:
                raise ValueError('当前设备无法恢复曝光默认值')
            previous_time, previous_mode = state['value'], state['auto_value']
            changed = False
            try:
                if automatic is not None:
                    _write_control(descriptor, 0x009a0901, manual_mode)
                    changed = True
                timing = _query_control(descriptor, 0x009a0902)
                if timing is None or timing['flags'] & (2|4|16):
                    raise ValueError('曝光时间仍不可写，恢复默认失败')
                _write_control(descriptor, 0x009a0902, state['default'])
                changed = True
                if automatic is not None:
                    _write_control(descriptor, 0x009a0901, state['auto_default'])
            except (OSError, ValueError) as exc:
                if changed:
                    try:
                        if automatic is not None:
                            _write_control(descriptor, 0x009a0901, manual_mode)
                        _write_control(descriptor, 0x009a0902, previous_time)
                        if automatic is not None:
                            _write_control(descriptor, 0x009a0901, previous_mode)
                    except OSError as restore_error:
                        raise ValueError(f'曝光复位失败，原设置恢复也失败：{restore_error}') from exc
                raise
        elif action is not None:
            raise ValueError('未知曝光操作')
        return _exposure_state(descriptor, camera)[0]
    except (OSError, ValueError) as exc:
        if writing:
            raise ValueError(f'无法调整相机曝光：{exc}') from exc
        return dict(camera=str(camera), supported=False, message=str(exc))
    finally:
        if descriptor is not None:
            os.close(descriptor)


def brightness_control(camera, value=None, reset=False):
    """Query or set the active device's V4L2 brightness, including driver default."""
    match = re.fullmatch(r'(?:/dev/video)?(\d{1,5})', str(camera))
    if match is None:
        return dict(camera=str(camera), supported=False, message='该输入不支持设备亮度调节')
    descriptor = None
    writing = value is not None or reset
    try:
        descriptor = os.open('/dev/video' + match.group(1),
                             (os.O_RDWR if writing else os.O_RDONLY) | os.O_NONBLOCK)
        query = bytearray(68)
        struct.pack_into('I', query, 0, 0x00980900)
        fcntl.ioctl(descriptor, 0xc0445624, query, True)
        minimum, maximum, step, default, flags = struct.unpack_from('iiiiI', query, 40)
        if flags & 1 or struct.unpack_from('I', query, 4)[0] != 1:
            raise ValueError('该相机不支持亮度调节')
        writable = not bool(flags & (2 | 4 | 16))
        if writing:
            if not writable:
                raise ValueError('当前相机亮度暂不可调整')
            target = default if reset else value
            if type(target) is not int or not minimum <= target <= maximum or (target-minimum) % max(step,1):
                raise ValueError(f'亮度必须为 {minimum} 至 {maximum} 之间、步长为 {step} 的整数')
            control = bytearray(struct.pack('Ii', 0x00980900, target))
            fcntl.ioctl(descriptor, 0xc008561c, control, True)
        current = bytearray(struct.pack('Ii', 0x00980900, 0))
        fcntl.ioctl(descriptor, 0xc008561b, current, True)
        return dict(camera=str(camera), supported=True, writable=writable,
                    min=minimum, max=maximum, step=max(step,1), default=default,
                    value=struct.unpack_from('i', current, 4)[0])
    except (OSError, ValueError) as exc:
        if writing:
            raise ValueError(f'无法调整相机亮度：{exc}') from exc
        return dict(camera=str(camera), supported=False, message='相机未提供可用的亮度控制')
    finally:
        if descriptor is not None:
            os.close(descriptor)


def list_cameras(device_root=Path('/dev')):
    result = []
    paths = [p for p in device_root.glob('video*') if re.fullmatch(r'video\d+', p.name)]
    for path in sorted(paths, key=lambda p: int(p.name[5:])):
        item = dict(id=str(int(path.name[5:])), path=str(path), name=path.name,
                    kind='不可用', selectable=False)
        descriptor = None
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            capability = bytearray(104)
            fcntl.ioctl(descriptor, 0x80685600, capability, True)
            item['name'] = bytes(capability[16:48]).split(b'\0')[0].decode(errors='replace')
            capabilities, device_caps = struct.unpack_from('II', capability, 84)
            if capabilities & 0x80000000:
                capabilities = device_caps
            if not capabilities & 1:
                item['kind'] = '辅助数据'
            else:
                formats = []
                for index in range(64):
                    fmt = bytearray(64)
                    struct.pack_into('II', fmt, 0, index, 1)
                    try:
                        fcntl.ioctl(descriptor, 0xc0405602, fmt, True)
                    except OSError as exc:
                        if exc.errno == errno.EINVAL:
                            break
                        raise
                    formats.append(bytes(fmt[44:48]).decode(errors='replace').strip())
                if any(f in {'Z16', 'INZI', 'INVR', 'D16'} for f in formats):
                    item['kind'] = '深度'
                elif any(f in {'GREY', 'Y8I', 'Y12I', 'Y16'} for f in formats):
                    item['kind'] = '红外 / 灰度'
                elif any(f in {'YUYV', 'UYVY', 'MJPG', 'JPEG', 'RGB3', 'BGR3',
                                'NV12', 'NV21', 'YU12', 'YV12', 'H264', 'HEVC'} for f in formats):
                    item.update(kind='彩色', selectable=True)
                else:
                    item['kind'] = '不支持的图像格式'
        except OSError as exc:
            item['kind'] = '无访问权限' if exc.errno in (errno.EACCES, errno.EPERM) else '暂不可用'
        finally:
            if descriptor is not None:
                os.close(descriptor)
        result.append(item)
    return result


class CameraControl:
    def __init__(self, config_path, mode, status_path=None):
        self.config_path = Path(config_path) if config_path else None
        self.status_path = Path(status_path) if status_path else None
        self.mode = mode
        self.lock = threading.RLock()
        self.active = self.selected()
        self.active_revision = self.config()['input'].get('camera_revision') if self.config_path else None

    def config(self):
        return json.loads(self.config_path.read_text())

    def selected(self):
        if self.config_path is None:
            return ''
        return str(self.config()['input']['camera'])

    def ema(self):
        with self.lock:
            alpha = self.config()['input'].get('ema_alpha', .5) if self.config_path else .5
            return dict(enabled=self.config_path is not None and self.mode in ('live', 'video'),
                        alpha=alpha, strength=round((1-alpha)*100), default=50)

    def set_ema(self, strength):
        with self.lock:
            if not self.ema()['enabled']:
                raise ValueError('请在实时或视频推理模式下调节 EMA')
            if type(strength) is not int or not 0 <= strength <= 99:
                raise ValueError('平滑强度必须是 0～99 的整数')
            config = self.config()
            config['input']['ema_alpha'] = round(1-strength/100, 2)
            self.save_config(config)
            return self.ema()

    def confidence(self):
        with self.lock:
            value = self.config()['input'].get('confidence', .3) if self.config_path else .3
            return dict(enabled=self.config_path is not None and self.mode in ('live', 'video'),
                        value=value, default=.3, min=.01, max=1, step=.01)

    def set_confidence(self, value):
        with self.lock:
            if not self.confidence()['enabled']:
                raise ValueError('请在实时或视频推理模式下调节置信度阈值')
            if type(value) not in (int, float) or not math.isfinite(value) or not .01 <= value <= 1:
                raise ValueError('置信度阈值必须在 0.01～1.00 之间')
            config = self.config()
            config['input']['confidence'] = round(value, 2)
            self.save_config(config)
            return self.confidence()

    def save_config(self, config):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                    dir=self.config_path.parent, prefix='.input-', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(config, stream, ensure_ascii=False, indent=2)
                stream.write('\n');stream.flush();os.fsync(stream.fileno())
            os.chmod(temporary, stat.S_IMODE(self.config_path.stat().st_mode))
            os.replace(temporary, self.config_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def switching(self):
        return self.config_path is not None and (self.selected() != self.active or
            self.config()['input'].get('camera_revision') != self.active_revision)

    def is_current_frame(self, frame):
        with self.lock:
            if self.mode != 'live' or self.config_path is None:
                return True
            settings = self.config()['input']
            return (frame.get('input_camera') == str(settings['camera']) and
                    frame.get('input_camera_revision') == settings.get('camera_revision'))

    def accept_frame(self, frame):
        with self.lock:
            if not self.is_current_frame(frame):
                return False
            if self.mode == 'live' and self.config_path is not None:
                self.active = frame['input_camera']
                self.active_revision = frame.get('input_camera_revision')
            return True

    def brightness(self):
        with self.lock:
            if self.mode != 'live' or self.config_path is None or self.switching():
                return dict(camera=self.active, supported=False, message='请在实时模式下等待相机连接后调节亮度')
            return brightness_control(self.active)

    def set_brightness(self, camera, value=None, reset=False):
        with self.lock:
            if self.mode != 'live' or self.read()['status'] != 'ready' or camera != self.active:
                raise ValueError('当前相机已切换或尚未就绪，请等待画面恢复后重试')
            if not reset and type(value) is not int:
                raise ValueError('亮度必须为整数')
            return brightness_control(self.active, value, reset)

    def exposure(self):
        with self.lock:
            if self.mode != 'live' or self.config_path is None or self.switching():
                return dict(camera=self.active, supported=False, message='请等待实时相机连接后调节曝光')
            return exposure_control(self.active)

    def set_exposure(self, camera, action, value=None, enabled=None):
        with self.lock:
            if self.mode != 'live' or self.read()['status'] != 'ready' or camera != self.active:
                raise ValueError('当前相机已切换或尚未就绪，请等待画面恢复后重试')
            if action not in ('set','auto','reset') or (action=='set' and type(value) is not int) or (action=='auto' and type(enabled) is not bool):
                raise ValueError('曝光操作或参数无效')
            return exposure_control(self.active, action, value, enabled)

    def read(self, inventory=False):
        with self.lock:
            result = dict(current=self.selected(), active=self.active,
                          enabled=self.mode == 'live' and self.config_path is not None,
                          mode=self.mode, status='starting')
            if self.status_path and self.status_path.exists():
                try:
                    status = json.loads(self.status_path.read_text())
                    if str(status.get('camera')) == self.active:
                        result.update(status=status['status'], message=status.get('message', ''))
                except (OSError, ValueError, KeyError):
                    pass
            if self.switching():
                result.update(status='switching', message='正在切换相机，画面恢复后请手动开始控制。')
                if self.status_path and self.status_path.exists():
                    try:
                        status = json.loads(self.status_path.read_text())
                        if (str(status.get('camera')) == result['current'] and
                                status.get('camera_revision') == self.config()['input'].get('camera_revision') and
                                status.get('status') == 'failed'):
                            result.update(status='failed', message=status.get('message', '相机打开失败'))
                    except (OSError, ValueError, KeyError):
                        pass
            if inventory:
                result['devices'] = list_cameras()
            return result

    def select(self, camera, hardware=None):
        with self.lock:
            if self.mode != 'live' or self.config_path is None:
                raise ValueError('请在实时相机模式下切换设备')
            if not isinstance(camera, str) or not re.fullmatch(r'\d{1,5}', camera):
                raise ValueError('请选择有效的相机编号')
            device = next((d for d in list_cameras() if d['id'] == camera), None)
            if device is None or not device['selectable']:
                raise ValueError('该设备不是可用的彩色相机，请刷新设备列表')
            # Release control before changing the input; reconnecting remains manual.
            if hardware is not None:
                hardware.stop()
                hardware.disconnect()
            config = json.loads(self.config_path.read_text())
            config['input']['camera'] = camera
            config['input']['camera_revision'] = uuid.uuid4().hex
            self.save_config(config)
            return self.read()
