"""
enhancement.py - low-light enhancement (Stage 4)

Pipeline: optional denoise -> gamma correction -> CLAHE (on the lightness
channel) -> brightness/contrast -> blend with the original by "strength".

Honest limits: this makes existing detail easier to see and easier for YOLO to
use. It cannot create detail the sensor never captured, and in very dark scenes
it also amplifies noise. It is NOT night vision.
"""
import cv2
import numpy as np

DEFAULTS = {
    "gamma": 1.6,         # >1 brightens shadows
    "clahe_clip": 2.5,    # local contrast limit
    "brightness": 10,     # added after contrast (-50..100)
    "contrast": 1.1,      # multiplier (0.5..2.0)
    "denoise": False,     # fastNlMeans: cleaner but costs ~50-150 ms per frame on a CPU
    "strength": 1.0,      # 0 = original picture, 1 = fully enhanced
}


def estimate_brightness(frame):
    """Average grey level of the scene (0 = black, 255 = white), cheap to compute."""
    small = cv2.resize(frame, (64, 48), interpolation=cv2.INTER_AREA)
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())


class LowLightEnhancer:
    """Keep one instance per thread (the cached CLAHE object is not thread-safe)."""

    def __init__(self):
        self._gamma = None
        self._lut = None
        self._clip = None
        self._clahe = None

    def _gamma_lut(self, gamma):
        if gamma != self._gamma:
            inv = 1.0 / gamma
            self._lut = np.array([((i / 255.0) ** inv) * 255 for i in range(256)], dtype=np.uint8)
            self._gamma = gamma
        return self._lut

    def _get_clahe(self, clip):
        if clip != self._clip:
            self._clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8))
            self._clip = clip
        return self._clahe

    def apply(self, frame, gamma=1.6, clahe_clip=2.5, brightness=10, contrast=1.1,
              denoise=False, strength=1.0):
        """Return an enhanced copy of a BGR frame. The input is never modified."""
        strength = max(0.0, min(1.0, float(strength)))
        if strength <= 0.0:
            return frame.copy()

        out = frame
        if denoise:
            out = cv2.fastNlMeansDenoisingColored(out, None, 4, 4, 5, 15)

        out = cv2.LUT(out, self._gamma_lut(max(0.1, float(gamma))))

        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_chan = self._get_clahe(clahe_clip).apply(l_chan)
        out = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

        out = cv2.convertScaleAbs(out, alpha=float(contrast), beta=float(brightness))

        if strength < 1.0:
            out = cv2.addWeighted(frame, 1.0 - strength, out, strength, 0)
        return out
