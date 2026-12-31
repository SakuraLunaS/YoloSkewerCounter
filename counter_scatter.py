"""方式A：散落计数。V2：已移除骨架端点法，只保留面积标定法（YOLO 分割由 counter_yolo 负责）。"""

import cv2
import numpy as np


def build_foreground(bgr, params):
    """按参数得到签子前景掩膜（255 为前景）。"""
    if params["seg_mode"] == "HSV":
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lower = np.array([params["h_min"], params["s_min"], params["v_min"]], np.uint8)
        upper = np.array([params["h_max"], params["s_max"], params["v_max"]], np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
    else:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        flag = cv2.THRESH_BINARY if params["gray_bright"] else cv2.THRESH_BINARY_INV
        _, mask = cv2.threshold(gray, int(params["gray_thresh"]), 255, flag)

    kernel_size = int(params["kernel"])
    if kernel_size > 1:
        kernel_size |= 1  # 核大小强制为奇数
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((kernel_size, kernel_size), np.uint8))

    min_area = int(params["min_area"])
    if min_area > 1:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                mask[labels == i] = 0
    return mask


def measure_rod_area(bgr, params, box):
    """在标定框内统计前景像素数，作为单根签子的面积。"""
    mask = build_foreground(bgr, params)
    x1, y1, x2, y2 = box
    area = int(np.count_nonzero(mask[y1:y2, x1:x2]))
    if area <= 0:
        raise ValueError("标定框内没有前景像素，请先调整分割参数，让签子被正确分割")
    return area


def count_area(bgr, params):
    rod_area = float(params["rod_area"])
    if rod_area <= 0:
        raise ValueError("面积标定法需要先点击“标定单根”，在画布上框选一根完整签子")
    mask = build_foreground(bgr, params)
    total_area = int(np.count_nonzero(mask))
    count = int(round(total_area / rod_area))
    return {
        "count": count,
        "mask": mask,
        "total_area": total_area,
        "rod_area": rod_area,
    }


def count(bgr, params):
    return count_area(bgr, params)
