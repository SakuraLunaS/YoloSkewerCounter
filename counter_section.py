"""方式B：截面计数。距离变换峰值法 / LoG 斑点法。"""

import cv2
import numpy as np
from skimage.feature import blob_log, peak_local_max
from skimage.segmentation import find_boundaries, watershed


def preprocess_gray(bgr, use_clahe, blur_sigma):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if use_clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if blur_sigma > 0:
        gray = cv2.GaussianBlur(gray, (0, 0), float(blur_sigma))
    return gray


def build_binary(gray, params):
    if params["bin_mode"] == "Otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, binary = cv2.threshold(gray, int(params["manual_thresh"]), 255, cv2.THRESH_BINARY)
    if params["polarity"] == "暗端":
        binary = cv2.bitwise_not(binary)
    k = int(params["open_kernel"])
    if k > 1:
        k |= 1
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    return binary


def count_distance(bgr, params, roi):
    gray = preprocess_gray(bgr, params["use_clahe"], params["blur_sigma"])
    binary = build_binary(gray, params)
    if roi is not None:
        x1, y1, x2, y2 = roi
        limited = np.zeros_like(binary)
        limited[y1:y2, x1:x2] = binary[y1:y2, x1:x2]
        binary = limited

    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    coords = peak_local_max(
        dist,
        min_distance=int(params["min_distance"]),
        threshold_abs=float(params["peak_thresh"]),
        exclude_border=False,
    )

    boundary = None
    if len(coords) > 0:
        markers = np.zeros(dist.shape, dtype=np.int32)
        for idx, (y, x) in enumerate(coords, start=1):
            markers[y, x] = idx
        labels = watershed(-dist, markers, mask=binary > 0)
        boundary = find_boundaries(labels, mode="inner")

    radius = max(4, int(params["min_distance"]) // 2)
    peaks = [(int(x), int(y), radius) for y, x in coords]
    return {
        "count": len(peaks),
        "mask": binary,
        "peaks": peaks,
        "boundary": boundary,
    }


def count_log(bgr, params, roi):
    gray = preprocess_gray(bgr, params["use_clahe"], params["blur_sigma"])
    image = gray.astype(np.float32) / 255.0
    if params["polarity"] == "暗端":
        image = 1.0 - image

    blobs = blob_log(
        image,
        min_sigma=float(params["min_sigma"]),
        max_sigma=float(params["max_sigma"]),
        num_sigma=6,
        threshold=float(params["blob_threshold"]),
        overlap=0.5,
    )

    peaks = []
    mask = np.zeros(gray.shape, dtype=np.uint8)
    for y, x, sigma in blobs:
        xi, yi = int(round(x)), int(round(y))
        if roi is not None:
            x1, y1, x2, y2 = roi
            if not (x1 <= xi < x2 and y1 <= yi < y2):
                continue
        radius = max(3, int(round(float(sigma) * 1.414)))
        peaks.append((xi, yi, radius))
        cv2.circle(mask, (xi, yi), radius, 255, -1)

    return {
        "count": len(peaks),
        "mask": mask,
        "peaks": peaks,
        "boundary": None,
    }


def count(bgr, params, roi=None):
    if params["sub_method"] == "距离变换峰值":
        return count_distance(bgr, params, roi)
    return count_log(bgr, params, roi)
