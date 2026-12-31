"""V4 计数 HTTP API：把签子计数封装成纯 JSON 接口，不提供任何网页。

与 V3 的 web_server.py 相互独立（V3 保持原样），本服务只做一件事：对外提供计数 API。
接口：
  GET  /api/health   服务状态
  GET  /api/info     单价与推理参数
  POST /api/count    图片 + 圈选坐标（归一化 0–1 或像素）→ 计数、金额、耗时、标注图
推理复用 counter_yolo，与电脑端共用同一模型；GPU 由推理锁串行。本服务不写 sales.csv。
网页前端由 Node.js 程序 web_v4/server.js 单独托管，并反向代理到本 API。

为降低漏记，每次计数做多视角推理再融合（实测 4 张白纸用例：1600 单视角漏 2~3 根，融合后全对）：
  1) 主尺度 1024 = 模型训练分辨率：近景大签子照片用 1600 会把签子放大到训练没见过的比例，置信度骤降；
  2) 补充 1600 视角：密集小签子的大图（如单反远景照）仍需高分辨率才看得清；
  3) 主尺度再做一次水平翻转：浅色细签在原视角置信度可低至 0.05，翻转后升到 0.3~0.5
     （1600 尺度不做翻转：实测翻转会在画面边缘多出误检）；
  4) 各视角结果按掩膜重叠率（交集 / 较小掩膜 ≥ 0.5）聚类合并，同一根签子多视角命中只算一次；
  5) 整图计数时过滤画面边缘伪检：贴图像边框、面积占比 < 1%、置信度 < 0.5 的细条检测判为桌边木纹等
     杂物（回归集实测出画真签子置信度 ≥ 0.67，不受影响）；圈选裁剪模式下不做此过滤（裁剪边会切到真签子）。
"""

import base64
import json
import logging
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

import counter_yolo

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SETTINGS_PATH = os.path.join(BASE_DIR, "settings.json")
DEFAULT_PORT = 8010
MAX_BODY_BYTES = 30 * 1024 * 1024
SERVICE_NAME = "skewer-count-api"
SERVICE_VERSION = "4.1"

# 推理默认参数：多视角融合（见模块说明），沿用 V2 的 conf 0.25 / 面积占比 0.1% / 长宽比关
DEFAULT_PARAMS = {
    "sub_method": "YOLO分割",
    "yolo_model": "models/skewer_seg.pt",
    "yolo_conf": 0.25,
    "yolo_imgsz": 1024,        # 主尺度 = 模型训练分辨率（近景大签子）
    "yolo_imgsz_hi": 1600,     # 补充尺度（密集小签子大图）
    "yolo_flip_tta": True,     # 主尺度加水平翻转视角
    "yolo_min_area_pct": 0.1,  # 掩膜面积占整帧 <0.1% 视为碎屑
    "yolo_min_aspect": 1,      # 1 = 关闭长宽比过滤
}
EDGE_FILTER_AREA_PCT = 1.0     # 整图计数：贴边伪检的面积占比上限（%）
EDGE_FILTER_CONF = 0.5         # 整图计数：贴边伪检的置信度上限
FUSE_OVERLAP = 0.5             # 跨视角判为同一根签子的掩膜重叠率（交集 / 较小掩膜）

_INFER_LOCK = threading.Lock()  # GPU 同一时间只跑一个请求
log = logging.getLogger("apiv4")


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def read_unit_price():
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            return float(json.load(f).get("unit_price", 1.0))
    except Exception:
        return 1.0


def decode_image(text):
    if "," in text[:128]:
        text = text.split(",", 1)[1]
    raw = base64.b64decode(text, validate=False)
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("图片解码失败，请重新拍照或选择图片")
    return img


def _palette_color(index):
    hsv = np.uint8([[[int((index * 47) % 180), 210, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return np.array((int(b), int(g), int(r)), np.float32)


def annotate(out, region, dets):
    x, y, bw, bh = region
    sub = out[y:y + bh, x:x + bw]
    for idx, d in enumerate(dets):
        color = _palette_color(idx)
        x0, y0, m = d["x0"], d["y0"], d["m"]
        patch = sub[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
        patch[m] = (patch[m].astype(np.float32) * 0.55 + color * 0.45).astype(np.uint8)
    for i, d in enumerate(dets):
        cv2.circle(sub, (d["cx"], d["cy"]), 5, (0, 0, 255), -1)
        cv2.putText(sub, str(i + 1), (d["cx"] + 6, d["cy"] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def _views(params):
    lo = int(params.get("yolo_imgsz", 1024))
    hi = int(params.get("yolo_imgsz_hi", 0) or 0)
    views = [(lo, False)]
    if bool(params.get("yolo_flip_tta", True)):
        views.append((lo, True))
    if hi > 0 and hi != lo:
        views.append((hi, False))
    return views


def _view_dets(im, imgsz, flip, params, edge_filter):
    """单视角推理，返回 (dets, filtered)。掩膜只保留外接框内的 bool 裁剪，避免大图占内存。"""
    h, w = im.shape[:2]
    view = np.ascontiguousarray(im[:, ::-1]) if flip else im
    p = dict(params)
    p["yolo_imgsz"] = imgsz
    res = counter_yolo.count(view, p)
    dets, dropped = [], int(res.get("filtered", 0))
    for mask, (cx, cy), sc in zip(res["instances"], res["endpoints"], res["confs"]):
        if flip:
            mask = mask[:, ::-1]
            cx = w - 1 - cx
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            continue
        if edge_filter:
            touch = xs.min() <= 1 or ys.min() <= 1 or xs.max() >= w - 2 or ys.max() >= h - 2
            area_pct = xs.size / float(h * w) * 100.0
            if touch and area_pct < EDGE_FILTER_AREA_PCT and float(sc) < EDGE_FILTER_CONF:
                dropped += 1
                continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        dets.append({"x0": x0, "y0": y0, "m": mask[y0:y1, x0:x1] > 0,
                     "cx": int(cx), "cy": int(cy), "score": float(sc)})
    return dets, dropped


def _mask_overlap(a, b):
    """两个裁剪掩膜的交集 / 较小掩膜面积（0–1）。"""
    ax0, ay0, am = a["x0"], a["y0"], a["m"]
    bx0, by0, bm = b["x0"], b["y0"], b["m"]
    x0, y0 = max(ax0, bx0), max(ay0, by0)
    x1 = min(ax0 + am.shape[1], bx0 + bm.shape[1])
    y1 = min(ay0 + am.shape[0], by0 + bm.shape[0])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = np.logical_and(am[y0 - ay0:y1 - ay0, x0 - ax0:x1 - ax0],
                           bm[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]).sum()
    smaller = min(int(am.sum()), int(bm.sum()))
    return float(inter) / smaller if smaller else 0.0


def _count_multiview(im, params, edge_filter):
    """多视角推理 + 掩膜重叠聚类：同一根签子被多视角命中只保留置信度最高的一份。"""
    dets, filtered = [], 0
    with _INFER_LOCK:
        for imgsz, flip in _views(params):
            d, dropped = _view_dets(im, imgsz, flip, params, edge_filter)
            dets.extend(d)
            filtered += dropped
    dets.sort(key=lambda d: -d["score"])
    clusters = []
    for d in dets:
        for cl in clusters:
            if _mask_overlap(d, cl) >= FUSE_OVERLAP:
                break
        else:
            clusters.append(d)
    return clusters, filtered


def count_with_polygon(img, polygon):
    """polygon 为圈选点列：归一化坐标（0–1）或原图像素坐标（>=3 点）；为空则整图计数。"""
    h, w = img.shape[:2]
    outline = None
    region = None
    if polygon:
        arr = np.array(polygon, np.float32).reshape(-1, 2)
        if float(arr.max()) <= 1.5:  # 归一化坐标，换算回像素
            arr[:, 0] *= w
            arr[:, 1] *= h
        arr[:, 0] = np.clip(arr[:, 0], 0, w - 1)
        arr[:, 1] = np.clip(arr[:, 1], 0, h - 1)
        ipts = np.round(arr).astype(np.int32)
        x, y, bw, bh = cv2.boundingRect(ipts)
        bw, bh = max(bw, 1), max(bh, 1)
        log.info("image=%dx%d poly=%d bbox=(%d,%d,%d,%d)", w, h, len(ipts), x, y, bw, bh)
        if bw >= 32 and bh >= 32:
            region = (x, y, bw, bh)
            outline = ipts
        else:
            log.warning("圈选区域过小（%dx%d），按整图计数", bw, bh)
    if region is not None:
        x, y, bw, bh = region
        crop = img[y:y + bh, x:x + bw]
        local = (outline - np.array([x, y], np.int32)).reshape(-1, 1, 2)
        dets, filtered = _count_multiview(crop, dict(DEFAULT_PARAMS), edge_filter=False)
        kept = [d for d in dets
                if cv2.pointPolygonTest(local, (float(d["cx"]), float(d["cy"])), False) >= 0]
        filtered += len(dets) - len(kept)
    else:
        kept, filtered = _count_multiview(img, dict(DEFAULT_PARAMS), edge_filter=True)
        region = (0, 0, w, h)
    kept.sort(key=lambda d: d["cx"])  # 按质心横坐标排序，编号稳定
    view = annotate(img.copy(), region, kept)
    if outline is not None:
        cv2.polylines(view, [outline], True, (0, 255, 0), 3)
    ok, buf = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise ValueError("结果图编码失败")
    return {
        "count": len(kept),
        "filtered": int(filtered),
        "image": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "SkewerCountAPI/4.1"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        log.info("%s %s", self.address_string(), fmt % args)

    def handle(self):
        # 客户端收到响应后直接断开 keep-alive 连接属正常现象，不打印堆栈
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError, TimeoutError):
            pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send(self, code, body, ctype):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False), "application/json; charset=utf-8")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self._cors()
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            self._send_json(200, {
                "ok": True,
                "service": SERVICE_NAME,
                "version": SERVICE_VERSION,
                "model": DEFAULT_PARAMS["yolo_model"],
            })
        elif path == "/api/info":
            self._send_json(200, {
                "ok": True,
                "unit_price": read_unit_price(),
                "model": DEFAULT_PARAMS["yolo_model"],
                "params": DEFAULT_PARAMS,
            })
        else:
            self._send_json(404, {"ok": False,
                                  "error": "not found：本服务仅提供 JSON API（/api/health、/api/info、/api/count），不提供网页"})

    def do_POST(self):
        # 先完整读取请求体再校验：提前报错时残留字节会污染 keep-alive 连接上的下一次请求
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = 0
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            self._send_json(413, {"ok": False, "error": "请求体过大"})
            return
        body = self.rfile.read(length) if length > 0 else b""
        path = self.path.split("?", 1)[0]
        if path != "/api/count":
            self._send_json(404, {"ok": False, "error": "not found：本服务仅提供 JSON API"})
            return
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype and ctype != "application/json":
            self._send_json(415, {"ok": False, "error": "Content-Type 需为 application/json"})
            return
        if not body:
            self._send_json(413, {"ok": False, "error": "请求体为空"})
            return
        try:
            payload = json.loads(body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("请求体应为 JSON 对象")
            image_text = payload.get("image")
            if not isinstance(image_text, str) or not image_text.strip():
                raise ValueError("缺少 image 字段（base64 或 dataURL）")
            raw_poly = payload.get("polygon") or []
            if not isinstance(raw_poly, list):
                raise ValueError("polygon 应为 [[x, y], ...] 数组")
            polygon = []
            for p in raw_poly:
                if not isinstance(p, (list, tuple)) or len(p) != 2:
                    raise ValueError("polygon 每个点需为 [x, y]")
                polygon.append([float(p[0]), float(p[1])])
            img = decode_image(image_text)
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"请求解析失败：{exc}"})
            return
        t0 = time.perf_counter()
        try:
            out = count_with_polygon(img, polygon)
        except Exception as exc:
            log.exception("计数失败")
            self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            return
        ms = (time.perf_counter() - t0) * 1000.0
        price = read_unit_price()
        log.info("count=%d filtered=%d ms=%.0f poly=%d", out["count"], out["filtered"], ms, len(polygon))
        self._send_json(200, {
            "ok": True,
            "count": out["count"],
            "filtered": out["filtered"],
            "unit_price": price,
            "amount": round(out["count"] * price, 2),
            "ms": round(ms, 1),
            "image": out["image"],
        })


def main():
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s [API] %(levelname)s %(message)s")
    port = DEFAULT_PORT
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            log.error("端口参数无效：%s", sys.argv[1])
            return 2
    try:
        httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    except OSError as exc:
        log.error("端口 %d 启动失败：%s", port, exc)
        return 2
    ip = lan_ip()
    log.info("V4 计数 API 已启动：http://%s:%d（本机 http://127.0.0.1:%d）", ip, port, port)
    log.info("接口：GET /api/health · GET /api/info · POST /api/count（仅 JSON，不含网页）")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        log.info("V4 计数 API 已停止")
    return 0


if __name__ == "__main__":
    sys.exit(main())
