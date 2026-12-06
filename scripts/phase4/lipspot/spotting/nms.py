"""NMS on centres (plan §5.1.6), IoU-free: adjacent stride-4 intervals overlap with IoU
~0.4, so IoU-NMS would suppress nothing. A detection is dropped when its centre lies
within `radius` frames of a higher-scored kept detection of the same (sentence, class)."""
import numpy as np


def nms_centres(centre: np.ndarray, score: np.ndarray, radius: float) -> np.ndarray:
    """Indices kept, for detections of ONE (sentence, class)."""
    order = np.argsort(-score, kind="stable")
    kept = []
    for i in order:
        if all(abs(centre[i] - centre[j]) > radius for j in kept):
            kept.append(i)
    return np.array(sorted(kept), np.int64)
