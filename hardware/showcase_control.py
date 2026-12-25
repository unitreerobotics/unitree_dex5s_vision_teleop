"""Explicit web control of Dex5S hardware with independent tracking/client watchdogs."""
from __future__ import annotations

import threading
import math
import time

import numpy as np


class ShowcaseHardware:
    def __init__(self, factory, *, enabled=True, disabled_reason='',
                 tracking_timeout=.6, heartbeat_timeout=1.5, command_hz=50, hand_loss_timeout=30.,
                 clock=time.monotonic, start_worker=True):
        self.factory = factory
        self.enabled = enabled
        self.disabled_reason = disabled_reason
        self.tracking_timeout = tracking_timeout
        self.heartbeat_timeout = heartbeat_timeout
        if not math.isfinite(hand_loss_timeout) or hand_loss_timeout <= 0:
            raise ValueError('Hand loss timeout must be positive and finite')
        self.hand_loss_timeout = hand_loss_timeout
        self.hand_missing_since = None
        self.clock = clock
        self.lock = threading.RLock()
        self.driver = None
        self.status = 'disconnected' if enabled else 'disabled'
        self.message = '实物未连接' if enabled else disabled_reason
        self.owner = None
        self.heartbeat_at = 0.
        self.target = None
        self.input_at = None
        self.control_mode = None
        self.hold_target = None
        self.generation = 0
        self.closed = False
        self.stop_event = threading.Event()
        self.thread = None
        self.period = 1 / command_hz
        if start_worker:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def read(self):
        with self.lock:
            age = self.driver.get_state_age() if self.driver else None
            return dict(enabled=self.enabled, status=self.status, message=self.message,
                        state_age_ms=None if age is None or not np.isfinite(age) else round(age * 1000),
                        tracking_ready=self._tracking_ready(), owner=self.owner,
                        control_mode=self.control_mode,
                        hand_missing_seconds=None if self.hand_missing_since is None else round(max(0,self.clock()-self.hand_missing_since),1),
                        hand_loss_remaining_s=None if self.hand_missing_since is None else max(0,math.ceil(self.hand_loss_timeout-(self.clock()-self.hand_missing_since))),
                        start_ready=bool(self.status == 'connected' and self._input_ready() and
                            age is not None and np.isfinite(age) and 0 <= age <= .5))

    def _input_ready(self):
        return self.input_at is not None and 0 <= self.clock()-self.input_at <= self.tracking_timeout

    def _tracking_ready(self):
        return self.target is not None and 0 <= self.clock() - self.target[2] <= self.tracking_timeout

    def connect(self):
        with self.lock:
            if not self.enabled or self.closed:
                raise ValueError(self.disabled_reason or '实物控制不可用')
            if self.status in ('connecting', 'connected', 'controlling'):
                return
            self.generation += 1
            generation = self.generation
            self.status, self.message = 'connecting', '正在连接实物并等待状态反馈'
        threading.Thread(target=self._connect, args=(generation,), daemon=True).start()

    def _connect(self, generation):
        try:
            driver = self.factory()
        except Exception as exc:
            print(f'Hardware connection failed: {exc}', flush=True)
            with self.lock:
                if generation == self.generation and not self.closed:
                    self.status, self.message = 'fault', '连接失败，请检查设备和展示服务终端'
            return
        with self.lock:
            if generation != self.generation or self.closed:
                driver.close()
                return
            self.driver = driver
            self.status, self.message = 'connected', '实物已连接，尚未发送动作'

    def update_target(self, qpos, names, received_at, *, input_valid=True):
        with self.lock:
            self._expire_hand_loss()
            self.input_at = received_at if input_valid else None
            if qpos is None:
                self.target = None
                if self.status == 'controlling':
                    if not input_valid:
                        self._stop('视觉输入异常，实物控制已停止')
                    else:
                        if self.hand_missing_since is None:
                            self.hand_missing_since = self.clock()
                        if self.control_mode != 'hold':
                            try:
                                self.hold_target = self._measured_hold_target()
                            except Exception as exc:
                                self._fault('无法读取保持位置，实物控制已停止', exc)
                                return
                            self.control_mode = 'hold'
                        self.message = '未检测到手，保持当前姿态；连续丢手30秒后停止'
                return
            qpos = np.asarray(qpos, dtype=float)
            if qpos.ndim != 1 or len(qpos) != len(names) or not np.isfinite(qpos).all():
                self.target = None
                self.input_at = None
                if self.status == 'controlling':
                    self._stop('关节输出异常，实物控制已停止')
                raise ValueError('Invalid hardware target')
            self.target = (qpos.copy(), list(names), received_at)
            self.hand_missing_since = None
            if self.status == 'controlling' and self.control_mode == 'hold':
                self.driver.reset_startup_ramp()
                self.hold_target = None
                self.control_mode = 'tracking'
                self.message = '已识别到手，正在跟随控制'

    def _measured_hold_target(self):
        positions, names = self.driver.get_hold_target()
        positions = np.asarray(positions, dtype=float)
        if positions.ndim != 1 or len(positions) != len(names) or not len(names) or not np.isfinite(positions).all():
            raise ValueError('无法读取有效的实测关节位置')
        return positions.copy(), list(names)

    def _expire_hand_loss(self):
        if (self.status == 'controlling' and self.hand_missing_since is not None and
                self.clock()-self.hand_missing_since >= self.hand_loss_timeout):
            self._stop(f'连续{self.hand_loss_timeout:g}秒未检测到所选手，实物控制已停止')
            return True
        return False

    def start(self, client):
        with self.lock:
            if not client:
                raise ValueError('缺少控制端标识')
            if self.status == 'controlling':
                if self.owner != client:
                    raise ValueError('另一页面正在控制实物')
                return
            if self.status != 'connected' or not self.driver:
                raise ValueError('请先连接实物')
            if not self._input_ready():
                raise ValueError('请等待有效的实时画面')
            age = self.driver.get_state_age()
            if not np.isfinite(age) or not 0 <= age <= .5:
                raise ValueError('设备状态已中断，请重新连接')
            holding = not self._tracking_ready()
            hold_target = None
            if holding:
                hold_target = self._measured_hold_target()
            self.driver.reset_startup_ramp()
            self.hold_target = hold_target
            self.control_mode = 'hold' if holding else 'tracking'
            self.hand_missing_since = self.clock() if holding else None
            self.owner = client
            self.heartbeat_at = self.clock()
            self.status, self.message = 'controlling', ('未检测到手，正在保持启动时的实测关节位置' if holding else '正在控制实物')

    def heartbeat(self, client):
        with self.lock:
            if self.status == 'controlling' and self.owner == client:
                self.heartbeat_at = self.clock()

    def _fault(self, message, exc):
        print(f'Hardware control failed: {exc}', flush=True)
        driver, self.driver = self.driver, None
        self.owner = None
        self.control_mode = None
        self.hold_target = None
        self.hand_missing_since = None
        self.status, self.message = 'fault', message
        if driver:
            try:
                driver.close()
            except Exception as close_exc:
                print(f'Hardware cleanup failed: {close_exc}', flush=True)

    def _stop(self, message):
        self.owner = None
        self.control_mode = None
        self.hold_target = None
        self.hand_missing_since = None
        self.status, self.message = 'connected', message
        try:
            self.driver.release()
        except Exception as exc:
            self._fault('停止指令发送失败，请检查设备和展示服务终端', exc)

    def stop(self):
        with self.lock:
            if self.status == 'controlling':
                self._stop('实物控制已停止，电机已释放')

    def disconnect(self):
        with self.lock:
            self.generation += 1
            driver, self.driver = self.driver, None
            self.owner = None
            self.control_mode = None
            self.hold_target = None
            self.hand_missing_since = None
            self.status = 'disconnected' if self.enabled else 'disabled'
            self.message = '实物已断开' if self.enabled else self.disabled_reason
            if driver:
                try:
                    driver.close()
                except Exception as exc:
                    self.status, self.message = 'fault', '断开失败，请检查设备和展示服务终端'
                    print(f'Hardware disconnect failed: {exc}', flush=True)

    def tick(self):
        """Runs independently of camera, rendering and browser requests."""
        with self.lock:
            if self.status not in ('connected', 'controlling') or not self.driver:
                return
            age = self.driver.get_state_age()
            if not np.isfinite(age) or not 0 <= age <= .5:
                self._fault('设备状态已中断，实物连接已关闭', RuntimeError('Stale DDS state'))
                return
            if self.status != 'controlling':
                return
            if not self._input_ready() or (self.control_mode == 'tracking' and not self._tracking_ready()):
                self._stop('视觉输入已中断，实物控制已停止')
                return
            if self.clock() - self.heartbeat_at > self.heartbeat_timeout:
                self._stop('控制页面已离线，实物控制已停止')
                return
            if self._expire_hand_loss():
                return
            try:
                target = self.hold_target if self.control_mode == 'hold' else self.target
                if self.control_mode == 'hold':
                    self.driver.send_hold(target[0], target[1])
                else:
                    self.driver.send(target[0], target[1])
            except Exception as exc:
                self._fault('实物输出异常，控制已停止，请检查展示服务终端', exc)

    def _run(self):
        while not self.stop_event.wait(self.period):
            try:
                self.tick()
            except Exception as exc:
                with self.lock:
                    self._fault('实物控制异常，请检查展示服务终端', exc)

    def close(self):
        with self.lock:
            self.closed = True
        self.stop_event.set()
        self.disconnect()
        if self.thread:
            self.thread.join(timeout=2)
