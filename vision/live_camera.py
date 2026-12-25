"""Switch live USB inputs without unloading the inference models."""
import json
from pathlib import Path
import re
import tempfile
import time

import cv2


class LiveCamera:
    def __init__(self, config, status, camera, width, height, fps):
        self.config = Path(config)
        self.status = Path(status) if status else None
        self.requested = (str(camera), None)
        self.active = None
        self.attempted = None
        self.capture = None
        self.width, self.height, self.fps = width, height, fps
        self.checked_at = float('-inf')
        self.retry_at = 0
        self.generation = 0
        self.last_status = None

    def report(self, status, message):
        key = (self.requested, status, message)
        if not self.status or key == self.last_status:
            return
        temporary = None
        try:
            self.status.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode='w', dir=self.status.parent,
                    prefix='.camera-status-', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(dict(camera=self.requested[0], camera_revision=self.requested[1],
                               status=status, message=message), stream)
            temporary.replace(self.status)
            self.last_status = key
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def release(self):
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self.active = None

    def read(self):
        try:
            return self._read()
        except (cv2.error, OSError, ValueError) as exc:
            self.release()
            self.retry_at = time.monotonic()+.5
            self.report('failed', '相机读取失败，请检查设备或重新选择：'+str(exc)[:160])
            return False, None

    def _read(self):
        now = time.monotonic()
        if now-self.checked_at >= .1:
            self.checked_at = now
            try:
                settings = json.loads(self.config.read_text())['input']
                camera = str(settings['camera'])
                if re.fullmatch(r'(?:/dev/video)?\d{1,5}', camera):
                    self.requested = (camera, settings.get('camera_revision'))
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if self.requested != self.active:
            self.release()
            if self.attempted == self.requested and now < self.retry_at:
                time.sleep(.03)
                return False, None
            self.attempted = self.requested
            self.report('switching', '正在切换相机输入，模型保持加载…')
            source = self.requested[0]
            self.capture = cv2.VideoCapture(int(source) if source.isdecimal() else source)
            if not self.capture.isOpened():
                self.release()
                self.retry_at = now+.5
                self.report('failed', '无法打开所选相机，请检查占用、USB 连接或选择其他设备。')
                return False, None
            for key, value in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')),
                               (cv2.CAP_PROP_FRAME_WIDTH, self.width),
                               (cv2.CAP_PROP_FRAME_HEIGHT, self.height),
                               (cv2.CAP_PROP_FPS, self.fps),
                               (cv2.CAP_PROP_BUFFERSIZE, 1)):
                self.capture.set(key, value)
        ok, frame = self.capture.read()
        if not ok or frame is None:
            # Some USB cameras need several reads to warm up. Keep the same
            # handle briefly before releasing it and allowing another attempt.
            deadline = time.monotonic()+1
            while (not ok or frame is None) and time.monotonic() < deadline:
                time.sleep(.03)
                ok, frame = self.capture.read()
            if not ok or frame is None:
                self.release();self.retry_at = time.monotonic()+.5
                self.report('failed', '相机未返回画面，可重新打开或选择其他相机。')
                return False, None
        if self.active != self.requested:
            self.active = self.requested
            self.generation += 1
        self.report('ready', '相机已连接，模型保持加载；实物控制需手动重新连接。')
        return True, frame

    def metadata(self):
        return dict(input_camera=self.active[0], input_camera_revision=self.active[1])
