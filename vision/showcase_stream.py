"""Non-blocking synchronized JPEG + 3D hand keypoint publisher for the showcase server."""
import base64
import json
import logging
import queue
import threading
from urllib.request import Request, urlopen

import cv2
import numpy as np


class ShowcaseStreamer:
    """Keep only the latest pending frame; HTTP/JPEG work stays off inference."""
    def __init__(self, url):
        self.url = url.rstrip('/') + '/api/frame'
        self.pending = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.sent = 0
        self.dropped = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def send_frame(self, image, hands, frame_index, ema_alpha=None, confidence_threshold=None, input_metadata=None):
        selected = {}
        for joints, right, confidence in hands:
            points = np.asarray(joints, dtype=float).copy()
            if points.shape != (21, 3) or not np.isfinite(points).all():
                continue
            side = 'right' if right > .5 else 'left'
            points[:, 0] *= 1 if side == 'right' else -1
            points -= points[0].copy()
            if side not in selected or confidence > selected[side][0]:
                selected[side] = (confidence, {'side': side, 'points': points.tolist()})
        frame = (image.copy(), [hand for _, hand in selected.values()], int(frame_index), ema_alpha, confidence_threshold, input_metadata or {})
        try:
            self.pending.get_nowait()
        except queue.Empty:
            pass
        try:
            self.pending.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def _run(self):
        while not self.stop.is_set():
            try:
                image, hands, index, ema_alpha, confidence_threshold, input_metadata = self.pending.get(timeout=.2)
            except queue.Empty:
                continue
            try:
                ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    raise ValueError('Camera JPEG encoding failed')
                payload = json.dumps({'frame_id': index, 'hands': hands, 'ema_alpha': ema_alpha,
                                      'confidence_threshold': confidence_threshold,
                                      **input_metadata,
                                      'camera': base64.b64encode(jpeg).decode()}, allow_nan=False).encode()
                req = Request(self.url, data=payload, headers={'Content-Type': 'application/json'}, method='POST')
                with urlopen(req, timeout=1) as response:
                    response.read()
                self.sent += 1
            except Exception as exc:
                self.dropped += 1
                if self.dropped == 1 or self.dropped % 100 == 0:
                    logging.warning('Showcase frame dropped (%d): %s', self.dropped, exc)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
