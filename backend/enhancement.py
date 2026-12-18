"""Optional low-light enhancement using CLAHE and gamma correction."""
import cv2
import numpy as np


def enhance_low_light(frame, clip_limit: float = 2.0, tile_grid=(8, 8), gamma: float = 1.25):
    """Brighten dark frames while preserving colour; returns a new BGR frame."""
    if frame is None:
        raise ValueError("enhance_low_light received an empty frame")
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    lightness = clahe.apply(lightness)
    enhanced = cv2.cvtColor(cv2.merge((lightness, a_channel, b_channel)), cv2.COLOR_LAB2BGR)
    if gamma and gamma != 1.0:
        inv_gamma = 1.0 / max(float(gamma), 0.01)
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
        enhanced = cv2.LUT(enhanced, table)
    return enhanced
