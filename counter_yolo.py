"""阶段二：YOLO 实例分割计数（散落模式）。ultralytics 懒加载，未安装不影响程序启动。"""

import os

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = "models/skewer_seg.pt"
_MODEL_CACHE = {}


def _resolve_model_path(raw_path):
    path = (raw_path or "").strip() or DEFAULT_MODEL
    if "/" not in path and "\\" not in path:
        return path  # 裸文件名交给 ultralytics（官方权重名会自动下载）
    if not os.path.isabs(path):
        path = os.path.join(BASE_DIR, path)
    return os.path.normpath(path)


def _load_model(path):
    if path in _MODEL_CACHE:
        return _MODEL_CACHE[path]
    try:
        from ultralytics import YOLO
    except Exception:
        raise ValueError(
            "未安装 ultralytics，无法使用 YOLO 分割。\n"
            "请先运行 install_yolo.bat 安装 cu128 torch 与 ultralytics（见 README 阶段二）。"
        )
    if ("/" in path or "\\" in path) and not os.path.exists(path):
        raise ValueError(
            f"未找到模型文件：{path}\n"
            "请先用 train_yolo.py 训练模型，或点击“…”选择已有的 .pt 权重。"
        )
    try:
        model = YOLO(path)
    except Exception as exc:
        raise ValueError(f"加载 YOLO 模型失败：{exc}")
    _MODEL_CACHE[path] = model
    return model


def count(bgr, params):
    model_path = _resolve_model_path(params.get("yolo_model"))
    model = _load_model(model_path)
    conf = float(params.get("yolo_conf", 0.25))
    imgsz = int(params.get("yolo_imgsz", 1600))
    min_area_pct = float(params.get("yolo_min_area_pct", 0.0) or 0.0)
    min_aspect = float(params.get("yolo_min_aspect", 0.0) or 0.0)
    try:
        import torch
        device = 0 if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"

    results = model.predict(
        source=bgr, imgsz=imgsz, conf=conf, device=device, retina_masks=True, verbose=False
    )
    result = results[0]
    h, w = bgr.shape[:2]
    frame_area = float(h * w)

    items = []
    filtered = 0
    if result.masks is not None and len(result.masks) > 0:
        masks = result.masks.data.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy() if result.boxes is not None else None
        for i in range(masks.shape[0]):
            mask = masks[i]
            if mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = (mask > 0.5).astype(np.uint8) * 255
            ys, xs = np.nonzero(mask)
            if xs.size == 0:
                continue
            if min_area_pct > 0 and (xs.size / frame_area * 100.0) < min_area_pct:
                filtered += 1
                continue
            if min_aspect > 1.0:
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    short, long_ = cv2.minAreaRect(max(cnts, key=cv2.contourArea))[1]
                    if short > 0 and (long_ / short) < min_aspect:
                        filtered += 1
                        continue
            cx, cy = int(xs.mean()), int(ys.mean())
            score = float(scores[i]) if scores is not None and i < len(scores) else conf
            items.append((cx, cy, score, mask))

    items.sort(key=lambda item: item[0])  # 按质心横坐标排序，编号稳定

    instances = []
    endpoints = []
    confs = []
    union = np.zeros((h, w), np.uint8)
    boundary = np.zeros((h, w), np.uint8)
    erode_kernel = np.ones((3, 3), np.uint8)
    for cx, cy, score, mask in items:
        instances.append(mask)
        endpoints.append((cx, cy))
        confs.append(score)
        union = cv2.bitwise_or(union, mask)
        edge = cv2.subtract(mask, cv2.erode(mask, erode_kernel))
        boundary = cv2.bitwise_or(boundary, edge)

    return {
        "count": len(instances),
        "mask": union,
        "skeleton": boundary,
        "endpoints": endpoints,
        "instances": instances,
        "confs": confs,
        "filtered": filtered,
    }
