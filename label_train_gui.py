"""基于面积标定法的标注 + 训练一体 GUI（YOLO 分割）。

与主程序「散落计数 → 面积标定」同一套逻辑（复用 counter_scatter）：
调好分割参数 → 框选一根签子标定单根面积 → 按连通域面积自动生成签子实例
→ 人工检查（点选排除 / 手动补画 / 跳过图片）→ 导出 YOLO 分割数据集
（可选按角度旋转增广）→ 一键训练。

训练默认带 ±180° 随机旋转与翻转增广（degrees/fliplr/flipud），修复上一版
模型换摆放角度后识别差的问题。
"""

import copy
import itertools
import json
import math
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageTk
except ImportError as exc:
    raise SystemExit(
        f"缺少依赖 {exc.name}：本程序依赖项目虚拟环境。请双击 label_train.bat 启动，"
        "或在项目目录启用虚拟环境后再运行（命令提示符：.venv\\Scripts\\activate；"
        "PowerShell/直接调用：.venv\\Scripts\\python.exe label_train_gui.py）")

try:
    import counter_scatter
except ImportError as exc:
    raise SystemExit(f"缺少依赖 {exc.name}：请先双击 label_train.bat 安装依赖")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_SCRIPT = os.path.join(BASE_DIR, "train_yolo.py")
SIDECAR_DIR = os.path.join(BASE_DIR, "annotations")
PARAMS_PATH = os.path.join(SIDECAR_DIR, "_params.json")
CALIB_PATH = os.path.join(SIDECAR_DIR, "_calib.json")
DEFAULT_OUT_DIR = os.path.join(BASE_DIR, "dataset_labeled")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
COUNT_RE = re.compile(r"^(\d+)[一二三四五六七八九十百]*$")
PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#008080", "#9a6324", "#800000", "#808000", "#000075",
]
APP_TITLE = "标注与训练（YOLO 分割）"

DEFAULT_SEG = {
    "seg_mode": "HSV",
    "h_min": "8", "h_max": "45",
    "s_min": "30", "s_max": "255",
    "v_min": "80", "v_max": "255",
    "gray_thresh": "120", "gray_bright": True,
    "kernel": "3", "min_area": "150",
    "min_ratio": "0.3", "max_ratio": "1.6",
}


def parse_count(stem):
    """从文件名主干解析签子数量（可选校验项），如 9一 -> 9；无法解析返回 None。"""
    m = COUNT_RE.match(stem.strip())
    if not m:
        return None
    value = int(m.group(1))
    return value if value > 0 else None


def imread_cn(path):
    """支持中文路径的图片读取。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图片：{path}")
    return img


# ---------- 面积标定 / 实例提取（纯函数，可无 GUI 调用） ----------

def scale_rod_area(calib, w, h):
    """把标定得到的单根面积按图像分辨率等比换算。"""
    rod = float(calib.get("rod_area", 0) or 0)
    rw, rh = int(calib.get("ref_w", 0) or 0), int(calib.get("ref_h", 0) or 0)
    if rod <= 0:
        return 0.0
    if rw <= 0 or rh <= 0:
        return rod
    return rod * (float(w) * float(h) / float(rw * rh))


def extract_instances(bgr, params, rod_area, min_ratio, max_ratio):
    """面积标定法提取签子实例：连通域面积在 min~max 倍单根面积之间即为有效实例。

    返回 (instances, foreground_area)。每个实例：poly/area/ratio/source/status/inc。
    """
    mask = counter_scatter.build_foreground(bgr, params)
    fg_area = int(np.count_nonzero(mask))
    num, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        ratio = (area / rod_area) if rod_area > 0 else 0.0
        if ratio < min_ratio:
            status = "small"
        elif ratio > max_ratio:
            status = "large"
        else:
            status = "ok"
        comp = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, max(1.0, peri * 0.002), True)
        poly = [[int(p[0][0]), int(p[0][1])] for p in approx]
        if len(poly) < 3:
            continue
        out.append({
            "poly": poly,
            "area": area,
            "ratio": round(ratio, 3),
            "source": "auto",
            "status": status,
            "inc": status == "ok",
            "cx": float(cents[i][0]),
        })
    out.sort(key=lambda it: (it["cx"], it["poly"][0][1]))  # 按质心横坐标编号，稳定
    for it in out:
        it.pop("cx", None)
    return out, fg_area


# ---------- 角度增广（导出用） ----------

def _rotate_image_and_polys(bgr, polys, angle):
    """绕中心旋转 angle 度并扩展画布，返回 (新图, 新多边形)。"""
    h, w = bgr.shape[:2]
    rad = math.radians(angle)
    cos, sin = abs(math.cos(rad)), abs(math.sin(rad))
    nw = int(math.ceil(h * sin + w * cos))
    nh = int(math.ceil(h * cos + w * sin))
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    m[0, 2] += nw / 2.0 - w / 2.0
    m[1, 2] += nh / 2.0 - h / 2.0
    img = cv2.warpAffine(bgr, m, (nw, nh), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    out = []
    for poly in polys:
        pts = np.array(poly, np.float32).reshape(-1, 2)
        pts = pts @ m[:, :2].T + m[:, 2]
        pts[:, 0] = np.clip(pts[:, 0], 0, nw - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, nh - 1)
        out.append(pts.round().astype(np.int32).tolist())
    return img, out


def apply_variant(bgr, polys, angle, flip_h, flip_v):
    """按 (翻转, 旋转) 生成一个增强样本。"""
    img, ps = bgr, [poly[:] for poly in polys]
    if flip_h:
        w = img.shape[1]
        img = img[:, ::-1].copy()
        ps = [[[w - 1 - x, y] for x, y in poly] for poly in ps]
    if flip_v:
        h = img.shape[0]
        img = img[::-1, :].copy()
        ps = [[[x, h - 1 - y] for x, y in poly] for poly in ps]
    if angle % 360:
        img, ps = _rotate_image_and_polys(img, ps, angle % 360)
    return img, ps


def _variant_list(opt):
    n = max(1, int(opt.get("angle_count", 1)))
    angles = [i * 360 // n for i in range(n)]
    fh = [False, True] if opt.get("flip_h") else [False]
    fv = [False, True] if opt.get("flip_v") else [False]
    return [(a, x, y) for (x, y) in itertools.product(fh, fv) for a in angles]


def _write_image_file(path, img):
    ext = os.path.splitext(path)[1].lower() or ".png"
    params = []
    if ext in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    elif ext == ".webp":
        params = [int(cv2.IMWRITE_WEBP_QUALITY), 95]
    ok, buf = cv2.imencode(ext, img, params) if params else cv2.imencode(ext, img)
    if not ok:
        path = os.path.splitext(path)[0] + ".png"
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise RuntimeError("图片编码失败")
    buf.tofile(path)
    return path


def _write_label_file(path, polys, w, h):
    lines = []
    for poly in polys:
        parts = ["0"]
        for x, y in poly:
            parts.append(f"{min(1.0, max(0.0, x / float(w))):.6f}")
            parts.append(f"{min(1.0, max(0.0, y / float(h))):.6f}")
        if len(parts) >= 7:
            lines.append(" ".join(parts))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def do_export(entries, out_dir, opt, emit=None):
    """导出 YOLO 分割数据集。entries: [{path,name,w,h,polys}]，polys 为图像像素坐标。"""
    emit = emit or (lambda s: None)
    img_root = os.path.join(out_dir, "images")
    lbl_root = os.path.join(out_dir, "labels")
    yaml_path = os.path.join(out_dir, "data.yaml")
    if opt.get("overwrite"):
        for d in (img_root, lbl_root):
            if os.path.isdir(d):
                shutil.rmtree(d)
        if os.path.exists(yaml_path):
            os.remove(yaml_path)
    for split in ("train", "val"):
        os.makedirs(os.path.join(img_root, split), exist_ok=True)
        os.makedirs(os.path.join(lbl_root, split), exist_ok=True)

    seq = entries[:]
    random.Random(42).shuffle(seq)
    if len(seq) >= 2:
        n_val = max(1, int(round(len(seq) * float(opt.get("val_ratio", 0.2)))))
        n_val = min(n_val, len(seq) - 1)
        val_set, train_set = seq[:n_val], seq[n_val:]
    else:
        val_set, train_set = seq, seq

    variants = _variant_list(opt)
    used = set()
    total_files = 0

    def export_one(entry, split):
        nonlocal total_files
        base, ext = os.path.splitext(entry["name"])
        bgr = imread_cn(entry["path"])
        polys = entry["polys"]
        for (angle, fh, fv) in variants:
            identity = (angle == 0 and not fh and not fv)
            img, out_polys = (bgr, polys) if identity else apply_variant(bgr, polys, angle, fh, fv)
            suffix = f"_r{int(angle):03d}" + ("_fh" if fh else "") + ("_fv" if fv else "")
            name = base + suffix + ext
            i = 1
            while name.lower() in used:
                i += 1
                name = f"{base}{suffix}_{i}{ext}"
            used.add(name.lower())

            img_path = os.path.join(img_root, split, name)
            if identity:
                shutil.copy2(entry["path"], img_path)
            else:
                img_path = _write_image_file(img_path, img)
            stem = os.path.splitext(os.path.basename(img_path))[0]
            h2, w2 = img.shape[:2]
            _write_label_file(os.path.join(lbl_root, split, stem + ".txt"),
                              out_polys, w2, h2)
            total_files += 1
        emit(f"导出 {split}: {entry['name']} ×{len(variants)}")

    for entry in train_set:
        export_one(entry, "train")
    for entry in val_set:
        export_one(entry, "val")

    posix = out_dir.replace("\\", "/")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {posix}\ntrain: images/train\nval: images/val\nnames:\n  0: skewer\n")

    return {"train": len(train_set), "val": len(val_set),
            "files": total_files, "variants": len(variants), "yaml": yaml_path}


# ---------- GUI ----------

class App:
    def __init__(self, root):
        self.root = root
        root.title(APP_TITLE)
        root.geometry("1360x900")
        root.minsize(1120, 760)

        self.records = {}
        self.path_set = set()
        self.current_key = None
        self.bgr = None
        self.pil = None
        self.scale = 1.0
        self.ox = 0.0
        self.oy = 0.0
        self.calib = {"rod_area": 0.0, "ref_w": 0, "ref_h": 0}
        self.calib_armed = False
        self.stroke_img = []
        self.stroke_canvas = []
        self.rect_start = None
        self.rect_id = None
        self.click_start = None
        self.click_last = None
        self.pan_last = None
        self._photo = None
        self._cfg_job = None
        self._suppress_select = False
        self._batch = None
        self.proc = None
        self._train_queue = None
        self._export_queue = None
        self._export_info = None
        self.last_yaml = ""
        self.last_model = "yolo11s-seg.pt"

        saved = self._load_params_file()
        self.v = {}
        self._build_vars(saved)
        self._load_calib_file()
        self._build_ui()
        self._sync_seg_ui()
        self._update_calib_label()
        self._update_status()
        self.log("流程：添加图片/文件夹 → 调分割参数 → 「标定单根」框选一根签子 → "
                 "「自动标注本图」或「全部自动标注」→ 检查（点实例可排除/恢复）→ 导出数据集 → 训练")
        self.log("规则：连通域面积在最小~最大倍单根面积之间即视为一根签子；文件名里的数字（如 9.jpg）仅作可选校验。")

    # ---------- 持久化 ----------
    def _load_params_file(self):
        try:
            with open(PARAMS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {k: v for k, v in data.items() if k in DEFAULT_SEG}
        except Exception:
            return {}

    def _save_params_file(self):
        try:
            os.makedirs(SIDECAR_DIR, exist_ok=True)
            data = {k: var.get() for k, var in self.v.items()}
            with open(PARAMS_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
        except Exception as e:
            self.log(f"保存参数失败：{e}")

    def _load_calib_file(self):
        try:
            with open(CALIB_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.calib = {"rod_area": float(data.get("rod_area", 0)),
                          "ref_w": int(data.get("ref_w", 0)),
                          "ref_h": int(data.get("ref_h", 0))}
        except Exception:
            pass

    def _save_calib_file(self):
        try:
            os.makedirs(SIDECAR_DIR, exist_ok=True)
            with open(CALIB_PATH, "w", encoding="utf-8") as f:
                json.dump(self.calib, f, ensure_ascii=False, indent=1)
        except Exception as e:
            self.log(f"保存标定失败：{e}")

    def _sidecar_path(self, key):
        return os.path.join(SIDECAR_DIR, key + ".json")

    def _save_record(self, rec):
        try:
            os.makedirs(SIDECAR_DIR, exist_ok=True)
            data = {"version": 2, "name": rec["name"], "path": rec["path"],
                    "width": rec["w"], "height": rec["h"],
                    "skip": rec["skip_all"], "instances": rec["instances"]}
            with open(self._sidecar_path(rec["key"]), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
        except Exception as e:
            self.log(f"保存标注失败：{e}")

    def _load_record(self, rec):
        path = self._sidecar_path(rec["key"])
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return
        if os.path.normcase(data.get("path", "")) != os.path.normcase(rec["path"]):
            return
        insts = []
        raw = data.get("instances")
        if raw is None:  # 兼容旧版自由画笔 sidecar
            raw = [{"poly": poly, "source": "manual"} for poly in data.get("polygons", [])]
        for item in raw:
            try:
                poly = [[int(round(float(p[0]))), int(round(float(p[1])))]
                        for p in item.get("poly", [])]
            except Exception:
                continue
            if len(poly) < 3:
                continue
            insts.append({
                "poly": poly,
                "area": int(item.get("area", 0)),
                "ratio": float(item.get("ratio", 0)),
                "source": item.get("source", "auto"),
                "status": item.get("status", "manual"),
                "inc": bool(item.get("inc", True)),
            })
        rec["instances"] = insts
        rec["skip_all"] = bool(data.get("skip", False))
        if data.get("width") and data.get("height"):
            rec["w"] = int(data["width"])
            rec["h"] = int(data["height"])

    # ---------- 界面 ----------
    def _build_vars(self, saved):
        for key, default in DEFAULT_SEG.items():
            val = saved.get(key, default)
            if isinstance(default, bool):
                self.v[key] = tk.BooleanVar(value=bool(val))
            else:
                self.v[key] = tk.StringVar(value=str(val))
        self.v["brush"] = tk.BooleanVar(value=False)

    def _build_ui(self):
        toolbar = tk.Frame(self.root)
        toolbar.pack(side="top", fill="x", padx=6, pady=4)

        def add_btn(text, command):
            b = tk.Button(toolbar, text=text, command=command)
            b.pack(side="left", padx=2)
            return b

        add_btn("添加图片", self.add_images)
        add_btn("添加文件夹", self.add_folder)
        add_btn("移除选中", self.remove_selected)
        tk.Label(toolbar, text="｜", fg="#999").pack(side="left", padx=2)
        add_btn("上一张", lambda: self.step_image(-1))
        add_btn("下一张", lambda: self.step_image(1))
        tk.Label(toolbar, text="｜", fg="#999").pack(side="left", padx=2)
        self.btn_export = add_btn("导出数据集", self.open_export_dialog)
        self.btn_train = add_btn("开始训练", self.open_train_dialog)
        self.btn_stop = add_btn("停止训练", self.stop_training)
        self.btn_stop.configure(state="disabled")

        self.status_var = tk.StringVar()
        status = tk.Label(self.root, textvariable=self.status_var, anchor="w",
                          relief="sunken", padx=8)
        status.pack(side="bottom", fill="x", padx=6, pady=(0, 4))

        log_frame = tk.Frame(self.root)
        log_frame.pack(side="bottom", fill="x", padx=6, pady=(0, 2))
        tk.Label(log_frame, text="日志", anchor="w").pack(side="top", fill="x")
        self.log_text = tk.Text(log_frame, height=8, state="disabled", wrap="none")
        log_scroll = tk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side="right", fill="y")
        self.log_text.pack(side="left", fill="x", expand=True)

        body = tk.Frame(self.root)
        body.pack(side="top", fill="both", expand=True, padx=6, pady=4)

        left = tk.Frame(body, width=440)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        tree_frame = tk.Frame(left)
        tree_frame.pack(side="top", fill="x")
        self.tree = ttk.Treeview(tree_frame, height=10,
                                 columns=("no", "name", "fcount", "inst", "state"),
                                 show="headings", selectmode="browse")
        for col, text, width in (("no", "#", 34), ("name", "文件名", 150),
                                 ("fcount", "名数", 44), ("inst", "采用/总", 62),
                                 ("state", "状态", 62)):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width,
                             anchor="center" if col != "name" else "w")
        self.tree.tag_configure("done", foreground="#1a7f37")
        self.tree.tag_configure("doing", foreground="#b26a00")
        self.tree.tag_configure("skip", foreground="#808080")
        tree_scroll = tk.Scrollbar(tree_frame, command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)
        tree_scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="x", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        self._build_param_panel(left)
        self._build_calib_panel(left)
        self._build_action_panel(left)

        self.canvas = tk.Canvas(body, bg="#2b2b2b", highlightthickness=1,
                                highlightbackground="#555")
        self.canvas.pack(side="left", fill="both", expand=True, padx=(6, 0))
        self.canvas.bind("<Button-1>", self._on_b1)
        self.canvas.bind("<B1-Motion>", self._on_b1_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_b1_release)
        self.canvas.bind("<Button-2>", self._on_pan_press)
        self.canvas.bind("<B2-Motion>", self._on_pan_move)
        self.canvas.bind("<ButtonRelease-2>", self._on_pan_release)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Button-3>", self._on_b3)
        self.canvas.bind("<Configure>", self._on_configure)
        self.root.bind("<Escape>", lambda e: self._cancel_pending())
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _entry(self, parent, var, width=6):
        return tk.Entry(parent, textvariable=var, width=width)

    def _build_param_panel(self, parent):
        frame = tk.LabelFrame(parent, text="分割参数（与主程序「散落计数」一致）")
        frame.pack(side="top", fill="x", pady=(6, 2))

        row = tk.Frame(frame)
        row.pack(side="top", fill="x", padx=4, pady=2)
        tk.Label(row, text="分割方式").pack(side="left")
        combo = ttk.Combobox(row, textvariable=self.v["seg_mode"], state="readonly",
                             values=("HSV", "灰度"), width=8)
        combo.pack(side="left", padx=(4, 12))
        combo.bind("<<ComboboxSelected>>", lambda e: self._sync_seg_ui())
        tk.Label(row, text="内核").pack(side="left")
        self._entry(row, self.v["kernel"], 4).pack(side="left", padx=(2, 10))
        tk.Label(row, text="最小面积").pack(side="left")
        self._entry(row, self.v["min_area"], 6).pack(side="left", padx=2)

        self.hsv_frame = tk.Frame(frame)
        self.hsv_frame.pack(side="top", fill="x", padx=4, pady=2)
        self.hsv_widgets = []
        spec = (("H", "h_min", "h_max"), ("S", "s_min", "s_max"), ("V", "v_min", "v_max"))
        for r, (label, lo, hi) in enumerate(spec):
            tk.Label(self.hsv_frame, text=label).grid(row=r, column=0, sticky="e")
            self.hsv_widgets.append(self._entry(self.hsv_frame, self.v[lo], 5))
            self.hsv_widgets[-1].grid(row=r, column=1, padx=2, pady=1)
            tk.Label(self.hsv_frame, text="~").grid(row=r, column=2)
            self.hsv_widgets.append(self._entry(self.hsv_frame, self.v[hi], 5))
            self.hsv_widgets[-1].grid(row=r, column=3, padx=2, pady=1)
        tk.Label(self.hsv_frame, text="（OpenCV H:0-179，S/V:0-255）",
                 fg="#888").grid(row=0, column=4, rowspan=3, padx=6, sticky="w")

        self.gray_frame = tk.Frame(frame)
        self.gray_frame.pack(side="top", fill="x", padx=4, pady=2)
        self.gray_widgets = []
        tk.Label(self.gray_frame, text="灰度阈值").pack(side="left")
        self.gray_widgets.append(self._entry(self.gray_frame, self.v["gray_thresh"], 5))
        self.gray_widgets[-1].pack(side="left", padx=2)
        cb = tk.Checkbutton(self.gray_frame, text="亮部=签子", variable=self.v["gray_bright"])
        cb.pack(side="left", padx=8)
        self.gray_widgets.append(cb)

        row2 = tk.Frame(frame)
        row2.pack(side="top", fill="x", padx=4, pady=(2, 4))
        tk.Label(row2, text="有效面积比").pack(side="left")
        self._entry(row2, self.v["min_ratio"], 5).pack(side="left", padx=2)
        tk.Label(row2, text="~").pack(side="left")
        self._entry(row2, self.v["max_ratio"], 5).pack(side="left", padx=2)
        tk.Label(row2, text="× 单根面积（区间外不采用）", fg="#888").pack(side="left")

    def _build_calib_panel(self, parent):
        frame = tk.LabelFrame(parent, text="面积标定")
        frame.pack(side="top", fill="x", pady=2)
        self.calib_var = tk.StringVar(value="未标定")
        tk.Label(frame, textvariable=self.calib_var, anchor="w",
                 wraplength=410).pack(side="top", fill="x", padx=4, pady=(2, 0))
        tk.Button(frame, text="标定单根（框选一根完整签子）",
                  command=self.arm_calibration).pack(side="left", padx=4, pady=4)
        tk.Label(frame, text="自动按分辨率换算", fg="#888").pack(side="left")

    def _build_action_panel(self, parent):
        frame = tk.Frame(parent)
        frame.pack(side="top", fill="x", pady=2)
        grid = tk.Frame(frame)
        grid.pack(side="top", fill="x")
        tk.Button(grid, text="自动标注本图", command=self.auto_label_current).grid(
            row=0, column=0, sticky="we", padx=2, pady=2)
        tk.Button(grid, text="全部自动标注", command=self.auto_label_all).grid(
            row=0, column=1, sticky="we", padx=2, pady=2)
        tk.Button(grid, text="清空本图", command=self.clear_current).grid(
            row=1, column=0, sticky="we", padx=2, pady=2)
        self.btn_skip = tk.Button(grid, text="跳过/恢复本图", command=self.toggle_skip)
        self.btn_skip.grid(row=1, column=1, sticky="we", padx=2, pady=2)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        tk.Button(grid, text="撤销", command=self.undo).grid(
            row=2, column=0, sticky="we", padx=2, pady=2)
        tk.Checkbutton(grid, text="手动补画模式（左键沿签子画一圈）",
                       variable=self.v["brush"], command=self._update_status).grid(
            row=2, column=1, sticky="w", padx=2, pady=2)

    def _sync_seg_ui(self):
        hsv_state = "normal" if self.v["seg_mode"].get() == "HSV" else "disabled"
        for w in self.hsv_widgets:
            w.configure(state=hsv_state)
        gray_state = "disabled" if hsv_state == "normal" else "normal"
        for w in self.gray_widgets:
            w.configure(state=gray_state)

    # ---------- 工具 ----------
    def log(self, text):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _read_params(self):
        def _int(key, name, lo, hi):
            try:
                val = int(str(self.v[key].get()).strip())
            except Exception:
                raise ValueError(f"{name} 必须是整数")
            if not (lo <= val <= hi):
                raise ValueError(f"{name} 范围 {lo}-{hi}")
            return val

        seg = {
            "seg_mode": self.v["seg_mode"].get(),
            "h_min": _int("h_min", "H 最小", 0, 255),
            "h_max": _int("h_max", "H 最大", 0, 255),
            "s_min": _int("s_min", "S 最小", 0, 255),
            "s_max": _int("s_max", "S 最大", 0, 255),
            "v_min": _int("v_min", "V 最小", 0, 255),
            "v_max": _int("v_max", "V 最大", 0, 255),
            "gray_thresh": _int("gray_thresh", "灰度阈值", 0, 255),
            "gray_bright": bool(self.v["gray_bright"].get()),
            "kernel": _int("kernel", "内核", 0, 99),
            "min_area": _int("min_area", "最小面积", 0, 10 ** 8),
        }
        try:
            min_r = float(str(self.v["min_ratio"].get()).strip())
            max_r = float(str(self.v["max_ratio"].get()).strip())
        except Exception:
            raise ValueError("面积比必须是数字")
        if not (0.02 <= min_r < max_r <= 20):
            raise ValueError("面积比需满足 0.02 ≤ 最小 < 最大 ≤ 20")
        return seg, min_r, max_r

    def _rod_for(self, rec):
        return scale_rod_area(self.calib, rec["w"], rec["h"])

    def _update_calib_label(self):
        rod = float(self.calib.get("rod_area", 0) or 0)
        if rod > 0:
            self.calib_var.set(f"单根面积：{rod:.0f} px²"
                               f"（参考 {self.calib['ref_w']}×{self.calib['ref_h']}，按分辨率自动换算）")
        else:
            self.calib_var.set("未标定：先框选一根完整签子")

    def _update_status(self):
        rec = self.records.get(self.current_key) if self.current_key else None
        if rec:
            n_ok = sum(1 for it in rec["instances"] if it["inc"])
            rod = self._rod_for(rec)
            extra = f"已跳过" if rec["skip_all"] else f"采用 {n_ok}/{len(rec['instances'])}"
            mode = "手动补画" if self.v["brush"].get() else "点选排除/恢复实例"
            self.status_var.set(
                f"{rec['name']} ｜ {extra} ｜ 单根 {rod:.0f}px² ｜ {mode}；"
                "滚轮缩放，中键平移，Ctrl+Z 撤销")
        else:
            self.status_var.set("未加载图片。添加图片后：调参 → 标定单根 → 自动标注 → 导出 → 训练；"
                                "文件名数字（如 9.jpg）仅作可选校验")

    # ---------- 列表 ----------
    def _state_of(self, rec):
        n_ok = sum(1 for it in rec["instances"] if it["inc"])
        if rec["skip_all"]:
            return "已跳过", ("skip",)
        if not rec["instances"]:
            return "待标注", ()
        if n_ok > 0:
            return "已标注", ("done",)
        return "无有效实例", ("doing",)

    def refresh_tree(self):
        self._suppress_select = True
        self.tree.delete(*self.tree.get_children())
        for i, (key, rec) in enumerate(self.records.items()):
            state, tags = self._state_of(rec)
            n_ok = sum(1 for it in rec["instances"] if it["inc"])
            inst_text = f"{n_ok}/{len(rec['instances'])}" if rec["instances"] else "-"
            fcount = rec["file_count"] if rec["file_count"] else "-"
            self.tree.insert("", "end", iid=key, tags=tags,
                             values=(i + 1, rec["name"], fcount, inst_text, state))
        if self.current_key and self.tree.exists(self.current_key):
            self.tree.selection_set(self.current_key)
        self._suppress_select = False

    def _assign_key(self, stem, path):
        key, i = stem, 1
        while True:
            other = self.records.get(key)
            if other is None:
                side = self._sidecar_path(key)
                if not os.path.exists(side):
                    return key
                try:
                    with open(side, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if os.path.normcase(data.get("path", "")) == os.path.normcase(path):
                        return key
                except Exception:
                    return key
            elif os.path.normcase(other["path"]) == os.path.normcase(path):
                return key
            i += 1
            key = f"{stem}_{i}"

    def _ingest(self, paths):
        added, dup = 0, 0
        for p in paths:
            p = os.path.abspath(p)
            if p in self.path_set:
                dup += 1
                continue
            name = os.path.basename(p)
            stem = os.path.splitext(name)[0]
            key = self._assign_key(stem, p)
            rec = {"key": key, "path": p, "name": name,
                   "file_count": parse_count(stem),
                   "instances": [], "skip_all": False,
                   "history": [], "w": 0, "h": 0}
            self._load_record(rec)
            self.records[key] = rec
            self.path_set.add(p)
            added += 1
        self.refresh_tree()
        msg = f"新增 {added} 张"
        if dup:
            msg += f"，跳过重复 {dup} 张"
        self.log(msg)
        if added and self.current_key is None and self.records:
            self.tree.selection_set(next(iter(self.records)))

    def add_images(self):
        paths = filedialog.askopenfilenames(
            title="选择图片", filetypes=[("图片", " ".join("*" + e for e in IMG_EXTS)),
                                         ("所有文件", "*.*")])
        if paths:
            self._ingest(list(paths))

    def add_folder(self):
        folder = filedialog.askdirectory(title="选择图片文件夹")
        if not folder:
            return
        paths = [os.path.join(folder, n) for n in sorted(os.listdir(folder))
                 if n.lower().endswith(IMG_EXTS)]
        if not paths:
            messagebox.showwarning("为空", "该文件夹下没有支持的图片")
            return
        self._ingest(paths)

    def remove_selected(self):
        sel = self.tree.selection()
        if not sel:
            return
        for key in sel:
            rec = self.records.pop(key, None)
            if rec:
                self.path_set.discard(rec["path"])
            if key == self.current_key:
                self._clear_canvas()
        self.refresh_tree()
        self.log("已从列表移除（标注文件仍保留在 annotations/，重新添加可恢复）")

    def _on_tree_select(self, event):
        if self._suppress_select:
            return
        sel = self.tree.selection()
        if sel:
            key = sel[0]
            if key != self.current_key:
                self._open_record(key)

    def step_image(self, delta):
        keys = list(self.records)
        if not keys:
            return
        if self.current_key in keys:
            idx = keys.index(self.current_key)
        else:
            idx = -1 if delta > 0 else 0
        idx = max(0, min(len(keys) - 1, idx + delta))
        self.tree.selection_set(keys[idx])

    # ---------- 图片显示 ----------
    def _canvas_size(self):
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 30 or ch < 30:
            cw, ch = 900, 640
        return cw, ch

    def _fit_view(self):
        if self.pil is None:
            return
        cw, ch = self._canvas_size()
        iw, ih = self.pil.size
        s = min((cw - 24) / float(iw), (ch - 24) / float(ih))
        self.scale = max(0.02, min(s, 8.0))
        self.ox = (cw - iw * self.scale) / 2.0
        self.oy = (ch - ih * self.scale) / 2.0

    def _img_to_canvas(self, x, y):
        return self.ox + x * self.scale, self.oy + y * self.scale

    def _canvas_to_img(self, cx, cy):
        return (cx - self.ox) / self.scale, (cy - self.oy) / self.scale

    def _clear_canvas(self):
        self.current_key = None
        self.bgr = None
        self.pil = None
        self.stroke_img = []
        self.stroke_canvas = []
        self._cancel_rect()
        self.canvas.delete("all")
        self._update_status()

    def _open_record(self, key):
        rec = self.records.get(key)
        if not rec:
            return
        try:
            bgr = imread_cn(rec["path"])
        except Exception as e:
            messagebox.showerror("读取失败", str(e))
            return
        rec["w"], rec["h"] = bgr.shape[1], bgr.shape[0]
        self.bgr = bgr
        self.pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self.current_key = key
        self.stroke_img = []
        self.stroke_canvas = []
        self.calib_armed = False
        self._cancel_rect()
        self._fit_view()
        self.redraw()
        self._update_status()

    def redraw(self):
        self.canvas.delete("all")
        if self.pil is None:
            return
        iw, ih = self.pil.size
        w = max(1, int(round(iw * self.scale)))
        h = max(1, int(round(ih * self.scale)))
        disp = self.pil.resize((w, h), Image.BILINEAR)
        self._photo = ImageTk.PhotoImage(disp)
        self.canvas.create_image(self.ox, self.oy, image=self._photo, anchor="nw")
        rec = self.records.get(self.current_key)
        if rec:
            for idx, inst in enumerate(rec["instances"]):
                poly = inst["poly"]
                flat = []
                for x, y in poly:
                    cx, cy = self._img_to_canvas(x, y)
                    flat.extend((cx, cy))
                if inst["inc"]:
                    color = PALETTE[idx % len(PALETTE)]
                    self.canvas.create_polygon(*flat, outline=color, fill=color,
                                               stipple="gray25", width=2, tags="poly")
                else:
                    color = "#999999"
                    self.canvas.create_polygon(*flat, outline=color, fill="",
                                               width=1, dash=(4, 3), tags="poly")
                mx = sum(p[0] for p in poly) / len(poly)
                my = sum(p[1] for p in poly) / len(poly)
                cx, cy = self._img_to_canvas(mx, my)
                self.canvas.create_text(cx, cy, text=str(idx + 1), fill=color,
                                        font=("Arial", 11, "bold"), tags="poly")
        self._draw_stroke()
        if self.rect_id:
            self.canvas.tag_raise("rect")

    def _draw_stroke(self):
        self.canvas.delete("stroke")
        if not self.stroke_canvas:
            return
        flat = [c for p in self.stroke_canvas for c in p]
        if len(self.stroke_canvas) > 1:
            self.canvas.create_line(*flat, fill="#ff4136", width=2, tags="stroke")
            fx, fy = self.stroke_canvas[0]
            lx, ly = self.stroke_canvas[-1]
            self.canvas.create_line(lx, ly, fx, fy, fill="#ff851b", width=1,
                                    dash=(4, 2), tags="stroke")
            self.canvas.create_oval(fx - 5, fy - 5, fx + 5, fy + 5,
                                    outline="#ff4136", width=2, tags="stroke")

    def _on_configure(self, event):
        if event.widget is not self.canvas:
            return
        if self._cfg_job:
            self.root.after_cancel(self._cfg_job)
        self._cfg_job = self.root.after(150, self._apply_resize)

    def _apply_resize(self):
        self._cfg_job = None
        if self.pil is None:
            return
        self._fit_view()
        self.redraw()

    # ---------- 交互 ----------
    def _on_b1(self, event):
        if self.pil is None:
            return
        if self.calib_armed:
            self.rect_start = (event.x, event.y)
            if self.rect_id:
                self.canvas.delete(self.rect_id)
            self.rect_id = self.canvas.create_rectangle(
                event.x, event.y, event.x, event.y, outline="#00c8ff",
                width=2, dash=(5, 3), tags="rect")
            return
        if self.v["brush"].get():
            self.stroke_canvas = [(event.x, event.y)]
            self.stroke_img = [self._canvas_to_img(event.x, event.y)]
            self._draw_stroke()
            return
        self.click_start = (event.x, event.y)
        self.click_last = (event.x, event.y)

    def _on_b1_move(self, event):
        if self.rect_start:
            x0, y0 = self.rect_start
            self.canvas.coords(self.rect_id, min(x0, event.x), min(y0, event.y),
                               max(x0, event.x), max(y0, event.y))
            return
        if self.stroke_canvas:
            lx, ly = self.stroke_canvas[-1]
            if (event.x - lx) ** 2 + (event.y - ly) ** 2 < 6:
                return
            self.stroke_canvas.append((event.x, event.y))
            self.stroke_img.append(self._canvas_to_img(event.x, event.y))
            self._draw_stroke()
            return
        if self.click_start:
            self.click_last = (event.x, event.y)

    def _on_b1_release(self, event):
        if self.rect_start:
            self._finish_calibration(event)
            return
        if self.stroke_canvas:
            self._finish_stroke()
            return
        if self.click_start:
            x0, y0 = self.click_start
            lx, ly = self.click_last or (x0, y0)
            self.click_start = None
            if (event.x - x0) ** 2 + (event.y - y0) ** 2 < 36 and \
                    (lx - x0) ** 2 + (ly - y0) ** 2 < 36:
                self._toggle_instance_at(event.x, event.y)

    def _on_b3(self, event):
        self._cancel_pending()

    def _cancel_pending(self):
        if self.calib_armed or self.rect_start:
            self.calib_armed = False
            self._cancel_rect()
            self._update_status()
        if self.stroke_canvas:
            self.stroke_canvas = []
            self.stroke_img = []
            self.canvas.delete("stroke")
            self._update_status()

    def _cancel_rect(self):
        self.rect_start = None
        if self.rect_id:
            self.canvas.delete(self.rect_id)
            self.rect_id = None

    # ---------- 面积标定 ----------
    def arm_calibration(self):
        if self.pil is None:
            messagebox.showinfo("提示", "请先选择一张图片")
            return
        try:
            self._read_params()
        except ValueError as e:
            messagebox.showerror("参数错误", str(e))
            return
        self.calib_armed = True
        self.status_var.set("标定模式：在画布上按住左键框住一根完整签子，松开完成标定（右键/Esc 取消）")

    def _finish_calibration(self, event):
        x0, y0 = self.rect_start
        x1, y1 = event.x, event.y
        self._cancel_rect()
        if abs(x1 - x0) < 8 or abs(y1 - y0) < 8:
            self.status_var.set("标定框太小，已取消。重新框选一根完整签子。")
            return
        rec = self.records.get(self.current_key)
        if rec is None or self.bgr is None:
            return
        try:
            seg, _min_r, _max_r = self._read_params()
            ix0, iy0 = self._canvas_to_img(min(x0, x1), min(y0, y1))
            ix1, iy1 = self._canvas_to_img(max(x0, x1), max(y0, y1))
            h, w = self.bgr.shape[:2]
            box = (max(0, int(ix0)), max(0, int(iy0)),
                   min(w, int(round(ix1))), min(h, int(round(iy1))))
            if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                self.status_var.set("标定框无效，已取消。")
                return
            area = counter_scatter.measure_rod_area(self.bgr, seg, box)
        except ValueError as e:
            messagebox.showerror("标定失败", str(e))
            self.calib_armed = False
            return
        self.calib_armed = False
        self.calib = {"rod_area": float(area), "ref_w": rec["w"], "ref_h": rec["h"]}
        self._save_calib_file()
        self._save_params_file()
        self._update_calib_label()
        self._update_status()
        self.log(f"标定完成：单根面积 {area} px²（参考 {rec['w']}×{rec['h']}）")
        messagebox.showinfo("标定完成",
                            f"单根面积已记录为 {area} 像素。\n"
                            "其他分辨率的图片会自动按面积比例换算。")

    # ---------- 实例编辑 ----------
    def _push_history(self, rec):
        rec.setdefault("history", []).append(copy.deepcopy(rec["instances"]))
        if len(rec["history"]) > 30:
            rec["history"] = rec["history"][-30:]

    def undo(self):
        rec = self.records.get(self.current_key)
        if rec is None or not rec.get("history"):
            return
        rec["instances"] = rec["history"].pop()
        self._save_record(rec)
        self.refresh_tree()
        self.redraw()
        self._update_status()

    def clear_current(self):
        rec = self.records.get(self.current_key)
        if rec is None or not rec["instances"]:
            return
        if not messagebox.askyesno("确认", f"清空 {rec['name']} 的全部实例？"):
            return
        self._push_history(rec)
        rec["instances"] = []
        self._save_record(rec)
        self.refresh_tree()
        self.redraw()
        self._update_status()

    def toggle_skip(self):
        rec = self.records.get(self.current_key)
        if rec is None:
            return
        rec["skip_all"] = not rec["skip_all"]
        self._save_record(rec)
        self.refresh_tree()
        self._update_status()
        self.log(f"{rec['name']}: {'已跳过（不参与导出）' if rec['skip_all'] else '恢复参与导出'}")

    def _toggle_instance_at(self, cx, cy):
        rec = self.records.get(self.current_key)
        if rec is None or not rec["instances"]:
            return
        x, y = self._canvas_to_img(cx, cy)
        for inst in reversed(rec["instances"]):
            poly = np.array(inst["poly"], np.int32)
            if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
                self._push_history(rec)
                inst["inc"] = not inst["inc"]
                self._save_record(rec)
                self.refresh_tree()
                self.redraw()
                self._update_status()
                return

    def _finish_stroke(self):
        pts = self.stroke_img
        self.stroke_canvas = []
        self.stroke_img = []
        self.canvas.delete("stroke")
        rec = self.records.get(self.current_key)
        if rec is None or len(pts) < 5:
            self._update_status()
            return
        arr = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
        perimeter = float(cv2.arcLength(arr, True))
        approx = cv2.approxPolyDP(arr, max(1.5, perimeter * 0.0025), True)
        poly = [[int(round(float(p[0][0]))), int(round(float(p[0][1])))] for p in approx]
        area_px = float(cv2.contourArea(np.array(poly, np.int32))) if len(poly) >= 3 else 0.0
        if len(poly) < 3 or area_px < 40:
            self.redraw()
            self.status_var.set("圈子太小，已忽略。按住左键沿签子轮廓画一圈再松开。")
            return
        rod = self._rod_for(rec)
        self._push_history(rec)
        rec["instances"].append({
            "poly": poly,
            "area": int(area_px),
            "ratio": round(area_px / rod, 3) if rod > 0 else 0.0,
            "source": "manual",
            "status": "manual",
            "inc": True,
        })
        self._save_record(rec)
        self.refresh_tree()
        self.redraw()
        self._update_status()

    # ---------- 自动标注 ----------
    def auto_label_current(self):
        rec = self.records.get(self.current_key)
        if rec is None:
            messagebox.showinfo("提示", "请先选择一张图片")
            return
        try:
            seg, min_r, max_r = self._read_params()
        except ValueError as e:
            messagebox.showerror("参数错误", str(e))
            return
        rod = self._rod_for(rec)
        if rod <= 0:
            messagebox.showinfo("需要标定", "请先「标定单根」：框选一根完整签子，得到单根面积。")
            return
        try:
            bgr = self.bgr if self.bgr is not None else imread_cn(rec["path"])
        except Exception as e:
            messagebox.showerror("读取失败", str(e))
            return
        rec["w"], rec["h"] = bgr.shape[1], bgr.shape[0]
        instances, fg_area = extract_instances(bgr, seg, rod, min_r, max_r)
        self._push_history(rec)
        rec["instances"] = instances
        self._save_record(rec)
        self._save_params_file()
        self.refresh_tree()
        self.redraw()
        self._update_status()
        n_ok = sum(1 for it in instances if it["inc"])
        est = int(round(fg_area / rod)) if rod > 0 else 0
        self.log(f"{rec['name']}: 前景面积 ≈{est} 根，检测 {len(instances)} 个实例，"
                 f"采用 {n_ok} 个（{min_r}-{max_r}× 单根）")

    def auto_label_all(self):
        if not self.records:
            messagebox.showinfo("提示", "请先添加图片")
            return
        try:
            seg, min_r, max_r = self._read_params()
        except ValueError as e:
            messagebox.showerror("参数错误", str(e))
            return
        if float(self.calib.get("rod_area", 0) or 0) <= 0:
            messagebox.showinfo("需要标定", "请先「标定单根」：框选一根完整签子，得到单根面积。")
            return
        if any(r["instances"] for r in self.records.values()):
            if not messagebox.askyesno("确认", "将对全部图片重新自动标注，已有标注（含手工修改）会被覆盖。继续？"):
                return
        self._save_params_file()
        self._batch = {"keys": list(self.records), "seg": seg, "min_r": min_r,
                       "max_r": max_r, "i": 0, "ok": 0, "total_inst": 0}
        self.log(f"批量自动标注开始：共 {len(self._batch['keys'])} 张")
        self.root.after(10, self._batch_step)

    def _batch_step(self):
        b = self._batch
        if b is None:
            return
        if b["i"] >= len(b["keys"]):
            self.log(f"批量自动标注完成：成功 {b['ok']}/{len(b['keys'])} 张，"
                     f"共生成 {b['total_inst']} 个实例")
            self._batch = None
            self.refresh_tree()
            self._update_status()
            return
        key = b["keys"][b["i"]]
        b["i"] += 1
        rec = self.records.get(key)
        if rec:
            try:
                bgr = imread_cn(rec["path"])
                rec["w"], rec["h"] = bgr.shape[1], bgr.shape[0]
                rod = self._rod_for(rec)
                instances, _fg = extract_instances(bgr, b["seg"], rod, b["min_r"], b["max_r"])
                self._push_history(rec)
                rec["instances"] = instances
                self._save_record(rec)
                b["ok"] += 1
                b["total_inst"] += sum(1 for it in instances if it["inc"])
            except Exception as e:
                self.log(f"  {rec['name']} 标注失败：{e}")
        self.status_var.set(f"批量自动标注 {b['i']}/{len(b['keys'])}："
                            f"{rec['name'] if rec else ''}")
        self.root.after(1, self._batch_step)

    # ---------- 缩放 / 平移 ----------
    def _on_wheel(self, event):
        if self.pil is None:
            return
        iw, ih = self.pil.size
        max_zoom = max(1.0, min(8.0, 8000.0 / max(iw, ih)))
        factor = 1.12 ** (event.delta / 120.0)
        new_scale = min(max(self.scale * factor, 0.03), max_zoom)
        if abs(new_scale - self.scale) < 1e-9:
            return
        px, py = self._canvas_to_img(event.x, event.y)
        self.scale = new_scale
        self.ox = event.x - px * new_scale
        self.oy = event.y - py * new_scale
        self.redraw()

    def _on_pan_press(self, event):
        if self.pil is None:
            return
        self.pan_last = (event.x, event.y)

    def _on_pan_move(self, event):
        if self.pan_last is None:
            return
        dx = event.x - self.pan_last[0]
        dy = event.y - self.pan_last[1]
        self.pan_last = (event.x, event.y)
        self.ox += dx
        self.oy += dy
        self.canvas.move("all", dx, dy)

    def _on_pan_release(self, event):
        if self.pan_last is not None:
            self.pan_last = None
            self.redraw()

    # ---------- 导出 ----------
    def _collect_entries(self):
        entries = []
        skipped = 0
        empty = 0
        for rec in self.records.values():
            if rec["skip_all"]:
                skipped += 1
                continue
            polys = [inst["poly"] for inst in rec["instances"] if inst["inc"]]
            if not polys:
                empty += 1
                continue
            entries.append({"path": rec["path"], "name": rec["name"],
                            "w": rec["w"], "h": rec["h"], "polys": polys})
        return entries, skipped, empty

    def open_export_dialog(self):
        entries, skipped, empty = self._collect_entries()
        if not entries:
            messagebox.showwarning("没有可导出的实例",
                                   "先用面积标定法自动标注（或手动补画），并保留至少一个实例。")
            return
        win = tk.Toplevel(self.root)
        win.title("导出数据集")
        win.transient(self.root)
        win.grab_set()
        win.resizable(False, False)

        vars_ = {}
        rows = [
            ("输出目录", "out", os.path.dirname(self.last_yaml) if self.last_yaml
             else DEFAULT_OUT_DIR, 58),
        ]
        r = 0
        for label, key, default, width in rows:
            tk.Label(win, text=label).grid(row=r, column=0, sticky="e", padx=(12, 6), pady=5)
            vars_[key] = tk.StringVar(value=default)
            tk.Entry(win, textvariable=vars_[key], width=width).grid(
                row=r, column=1, sticky="we", pady=5)
            r += 1
        tk.Button(win, text="浏览…",
                  command=lambda: self._browse_dir(vars_["out"])).grid(
            row=r - 1, column=2, padx=(0, 12))

        tk.Label(win, text="旋转增广").grid(row=r, column=0, sticky="e", padx=(12, 6), pady=5)
        vars_["angle"] = tk.StringVar(value="8 方向（45° 步进，推荐）")
        ttk.Combobox(win, textvariable=vars_["angle"], state="readonly", width=28,
                     values=("不旋转", "4 方向（90° 步进）",
                             "8 方向（45° 步进，推荐）", "12 方向（30° 步进）")).grid(
            row=r, column=1, sticky="w", pady=5)
        r += 1
        vars_["flip_h"] = tk.BooleanVar(value=False)
        vars_["flip_v"] = tk.BooleanVar(value=False)
        fl = tk.Frame(win)
        fl.grid(row=r, column=1, sticky="w", pady=2)
        tk.Checkbutton(fl, text="加水平翻转", variable=vars_["flip_h"]).pack(side="left")
        tk.Checkbutton(fl, text="加垂直翻转", variable=vars_["flip_v"]).pack(side="left", padx=12)
        r += 1
        tk.Label(win, text="验证集比例").grid(row=r, column=0, sticky="e", padx=(12, 6), pady=5)
        vars_["val"] = tk.StringVar(value="0.2")
        tk.Entry(win, textvariable=vars_["val"], width=8).grid(row=r, column=1, sticky="w")
        r += 1
        tk.Label(win, text=f"可导出 {len(entries)} 张（跳过 {skipped} 张，无实例 {empty} 张）。"
                           "旋转增广会按角度生成多份图像，显著提升换角度识别能力。",
                 fg="#555", wraplength=460).grid(row=r, column=0, columnspan=3,
                                                 padx=12, pady=(2, 0), sticky="w")
        r += 1
        btns = tk.Frame(win)
        btns.grid(row=r, column=0, columnspan=3, pady=10)

        def start():
            out = vars_["out"].get().strip()
            if not out:
                messagebox.showerror("错误", "请填写输出目录", parent=win)
                return
            out = os.path.abspath(out)
            angle_map = {"不旋转": 1, "4 方向（90° 步进）": 4,
                         "8 方向（45° 步进，推荐）": 8, "12 方向（30° 步进）": 12}
            try:
                val_ratio = float(vars_["val"].get())
                if not (0.05 <= val_ratio <= 0.5):
                    raise ValueError
            except Exception:
                messagebox.showerror("错误", "验证集比例 0.05-0.5", parent=win)
                return
            opt = {"angle_count": angle_map.get(vars_["angle"].get(), 8),
                   "flip_h": bool(vars_["flip_h"].get()),
                   "flip_v": bool(vars_["flip_v"].get()),
                   "val_ratio": val_ratio, "overwrite": True}
            if os.path.exists(os.path.join(out, "images")) or \
                    os.path.exists(os.path.join(out, "labels")) or \
                    os.path.exists(os.path.join(out, "data.yaml")):
                if not messagebox.askyesno(
                        "确认", "输出目录已有 images/、labels/ 或 data.yaml，清空后重新导出？",
                        parent=win):
                    return
            win.destroy()
            self._start_export(entries, out, opt)

        tk.Button(btns, text="开始导出", width=14, command=start).pack(side="left", padx=8)
        tk.Button(btns, text="取消", width=10, command=win.destroy).pack(side="left", padx=8)

    def _browse_dir(self, var):
        folder = filedialog.askdirectory(title="选择输出目录")
        if folder:
            var.set(folder)

    def _start_export(self, entries, out, opt):
        if self._export_queue is not None:
            messagebox.showwarning("请稍候", "导出正在进行中")
            return
        self._export_queue = queue.Queue()
        self._export_info = None
        self.btn_export.configure(state="disabled")
        self.log(f"开始导出：{len(entries)} 张原图 → 每张 ×{opt['angle_count']}"
                 + ("，含水平翻转" if opt["flip_h"] else "")
                 + ("，含垂直翻转" if opt["flip_v"] else ""))

        def worker():
            try:
                self._export_info = do_export(entries, out, opt,
                                              emit=self._export_queue.put)
            except Exception as e:
                self._export_info = {"error": str(e)}
            finally:
                self._export_queue.put(None)

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, self._poll_export)

    def _poll_export(self):
        if self._export_queue is None:
            return
        shown = 0
        finished = False
        while shown < 200:
            try:
                line = self._export_queue.get_nowait()
            except queue.Empty:
                break
            if line is None:
                finished = True
                break
            self.log(str(line)[:300])
            shown += 1
        if not finished:
            self.root.after(100, self._poll_export)
            return
        info = self._export_info or {}
        self._export_queue = None
        self.btn_export.configure(state="normal")
        if "error" in info:
            self.log(f"导出失败：{info['error']}")
            messagebox.showerror("导出失败", info["error"])
            return
        self.last_yaml = info["yaml"]
        self.log(f"导出完成：train {info['train']} 张 / val {info['val']} 张，"
                 f"共 {info['files']} 个文件（每张 ×{info['variants']} 变体）→ {info['yaml']}")
        messagebox.showinfo(
            "导出完成",
            f"训练集 {info['train']} 张，验证集 {info['val']} 张，"
            f"共写出 {info['files']} 个图像/标签文件。\n数据配置：{info['yaml']}")

    # ---------- 训练 ----------
    def open_train_dialog(self):
        try:
            import importlib.util
            if importlib.util.find_spec("ultralytics") is None:
                messagebox.showerror("缺少依赖", "未安装 ultralytics，请先运行 install_yolo.bat")
                return
        except Exception:
            pass
        if self.proc is not None:
            messagebox.showwarning("请稍候", "训练正在进行中")
            return
        win = tk.Toplevel(self.root)
        win.title("训练参数")
        win.transient(self.root)
        win.grab_set()
        win.resizable(False, False)

        vars_ = {}

        def mk_row(r, label, key, default):
            tk.Label(win, text=label).grid(row=r, column=0, sticky="e", padx=(14, 6), pady=5)
            vars_[key] = tk.StringVar(value=str(default))
            tk.Entry(win, textvariable=vars_[key], width=52).grid(
                row=r, column=1, padx=(0, 14), pady=5, sticky="w")

        mk_row(0, "模型", "model", self.last_model)
        mk_row(1, "数据配置", "data", self.last_yaml or os.path.join(DEFAULT_OUT_DIR, "data.yaml"))
        mk_row(2, "epochs", "epochs", "100")
        mk_row(3, "imgsz", "imgsz", "1024")
        mk_row(4, "batch", "batch", "8")
        mk_row(5, "旋转增广 degrees", "degrees", "180")

        tk.Label(win, text="关键：degrees=180 表示训练时随机旋转 ±180°（旧版默认 0 = 不旋转，"
                           "换个摆放角度就认不出）。", fg="#b26a00",
                 wraplength=430).grid(row=6, column=0, columnspan=2, pady=(0, 4), sticky="w",
                                      padx=14)
        vars_["fliplr"] = tk.BooleanVar(value=True)
        vars_["flipud"] = tk.BooleanVar(value=True)
        fl = tk.Frame(win)
        fl.grid(row=7, column=0, columnspan=2, pady=2)
        tk.Checkbutton(fl, text="水平翻转增广 (fliplr 0.5)",
                       variable=vars_["fliplr"]).pack(side="left", padx=8)
        tk.Checkbutton(fl, text="垂直翻转增广 (flipud 0.5)",
                       variable=vars_["flipud"]).pack(side="left", padx=8)
        btns = tk.Frame(win)
        btns.grid(row=8, column=0, columnspan=2, pady=10)

        def start():
            data = vars_["data"].get().strip()
            if not os.path.isfile(data):
                messagebox.showerror("错误", f"数据配置不存在：{data}\n请先「导出数据集」", parent=win)
                return
            try:
                cfg = {
                    "data": data,
                    "model": vars_["model"].get().strip() or "yolo11s-seg.pt",
                    "epochs": int(vars_["epochs"].get()),
                    "imgsz": int(vars_["imgsz"].get()),
                    "batch": int(vars_["batch"].get()),
                    "degrees": float(vars_["degrees"].get()),
                    "fliplr": 0.5 if vars_["fliplr"].get() else 0.0,
                    "flipud": 0.5 if vars_["flipud"].get() else 0.0,
                }
                ok = (1 <= cfg["epochs"] <= 1000 and 256 <= cfg["imgsz"] <= 2048
                      and 1 <= cfg["batch"] <= 64 and 0 <= cfg["degrees"] <= 180)
                if not ok:
                    raise ValueError
            except Exception:
                messagebox.showerror(
                    "错误", "epochs 1-1000，imgsz 256-2048，batch 1-64，degrees 0-180", parent=win)
                return
            self.last_model = cfg["model"]
            win.destroy()
            self.start_training(cfg)

        tk.Button(btns, text="启动训练", width=14, command=start).pack(side="left", padx=8)
        tk.Button(btns, text="取消", width=10, command=win.destroy).pack(side="left", padx=8)

    def start_training(self, cfg):
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = [sys.executable, "-u", TRAIN_SCRIPT,
               "--data", cfg["data"], "--model", cfg["model"],
               "--epochs", str(cfg["epochs"]), "--imgsz", str(cfg["imgsz"]),
               "--batch", str(cfg["batch"]), "--degrees", str(cfg["degrees"]),
               "--fliplr", str(cfg["fliplr"]), "--flipud", str(cfg["flipud"])]
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        try:
            self.proc = subprocess.Popen(
                cmd, cwd=BASE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", env=env,
                creationflags=flags)
        except Exception as e:
            self.proc = None
            messagebox.showerror("启动失败", str(e))
            return
        self._train_queue = queue.Queue()
        threading.Thread(target=self._reader, args=(self.proc.stdout, self._train_queue),
                         daemon=True).start()
        self.btn_train.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.log(f"开始训练：model={cfg['model']} epochs={cfg['epochs']} imgsz={cfg['imgsz']} "
                 f"batch={cfg['batch']} degrees={cfg['degrees']}")
        self.root.after(150, self._poll_train)

    @staticmethod
    def _reader(pipe, q):
        try:
            for line in pipe:
                parts = [p for p in line.split("\r") if p.strip()]
                if parts:
                    q.put(parts[-1].rstrip())
        except Exception:
            pass

    def _poll_train(self):
        if self._train_queue is None:
            return
        shown = 0
        while shown < 100:
            try:
                line = self._train_queue.get_nowait()
            except queue.Empty:
                break
            self.log(line[:400])
            shown += 1
        if self.proc is not None and self.proc.poll() is not None:
            while True:
                try:
                    self.log(self._train_queue.get_nowait()[:400])
                except queue.Empty:
                    break
            code = self.proc.returncode
            self.proc = None
            self._train_queue = None
            self.btn_train.configure(state="normal")
            self.btn_stop.configure(state="disabled")
            if code == 0:
                self.log("训练进程结束：成功（权重应已复制到 models/skewer_seg.pt）")
                messagebox.showinfo("训练完成",
                                    "训练结束。best 权重由 train_yolo.py 复制到 models/skewer_seg.pt，\n"
                                    "回到主程序用 YOLO分割 子方法即可。")
            else:
                self.log(f"训练进程结束：退出码 {code}（失败或被停止）")
                messagebox.showwarning("训练未成功",
                                       f"训练进程退出码 {code}。请查看下方日志，常见原因：\n"
                                       "显存不足（调小 imgsz/batch）、数据配置错误、磁盘空间不足。")
        else:
            self.root.after(150, self._poll_train)

    def stop_training(self):
        if self.proc is None:
            return
        if messagebox.askyesno("停止训练", "确定要停止当前训练吗？"):
            try:
                self.proc.kill()
            except Exception:
                pass

    def _on_close(self):
        self._save_params_file()
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
