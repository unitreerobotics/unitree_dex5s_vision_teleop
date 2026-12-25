"""Read runtime inference settings atomically between frames."""
import json
import math
from pathlib import Path


class RuntimeTuning:
    def __init__(self, alpha=.5, confidence=.3):
        self.alpha = alpha
        self.confidence = confidence
        self.checked_at = float('-inf')

    def refresh(self, path, timestamp):
        if not path or timestamp-self.checked_at < .1:
            return
        self.checked_at = timestamp
        try:
            settings = json.loads(Path(path).read_text())['input']
            for key, attribute in [('ema_alpha', 'alpha'),
                                          ('confidence', 'confidence')]:
                value = settings.get(key)
                if type(value) in (float, int) and math.isfinite(value) and 0 < value <= 1:
                    setattr(self, attribute, float(value))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
