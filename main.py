"""烧烤店数签子 PoC 主程序：tkinter 图形界面，负责显示、交互与记录。"""

import csv
import json
import os
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageTk
except ImportError as exc:
    raise SystemExit(
        f"缺少依赖 {exc.name}：本程序依赖项目虚拟环境。请双击 start.bat 启动，"
        "或在项目目录启用虚拟环境后再运行（命令提示符：.venv\\Scripts\\activate；"
        "PowerShell/直接调用：.venv\\Scripts\\python.exe main.py）")

import counter_scatter
import counter_section
import counter_yolo
import gpu_check

APP_TITLE = "烧烤店数签子收银 V2"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_PATH = os.path.join(BASE_DIR, "results.csv")
CSV_FIELDS = ["时间", "文件名", "模式", "子方法", "算法计数", "真实根数", "绝对误差", "耗时毫秒", "参数快照"]
SALES_PATH = os.path.join(BASE_DIR, "sales.csv")
SALES_FIELDS = ["时间", "计数", "单价", "金额", "图片"]
SETTINGS_PATH = os.path.join(BASE_DIR, "settings.json")
CAPTURE_DIR = os.path.join(BASE_DIR, "captures")
MAX_EDGE = 1600
MODE_NAMES = {"scatter": "散落计数", "section": "截面计数", "camera": "摄像头收银"}


def imread_cn(path):
    """支持中文路径的图片读取。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图片：{path}")
    return img


def imwrite_cn(path, img):
    """支持中文路径的图片保存。"""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError("图片编码失败")
    buf.tofile(path)


def resize_long_edge(img, max_edge=MAX_EDGE):
    """处理前统一缩放到长边不超过 max_edge。"""
    h, w = img.shape[:2]
    scale = max_edge / float(max(h, w))
    if scale >= 1.0:
        return img.copy(), 1.0
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA), scale


def _palette_color(index):
    """按序号生成稳定的实例配色（BGR float32）。"""
    hsv = np.uint8([[[int((index * 47) % 180), 210, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return np.array((int(b), int(g), int(r)), np.float32)


class App:
    def __init__(self, root):
        self.root = root
        root.title(APP_TITLE)
        root.geometry("1400x900")
        root.minsize(1100, 760)

        self.mode = "camera"
        self.bgr = None
        self.infer = None
        self.image_path = None
        self.file_list = []
        self.file_index = -1
        self.results = {"scatter": None, "section": None}
        self.roi = None              # 归一化 (x1, y1, x2, y2)，仅截面模式使用
        self.calib_armed = False     # 是否等待"标定单根"拖框
        self.drag_start = None       # 拖拽起点（画布坐标 + 推理图坐标）
        self.rubber_id = None
        self.disp_scale = 1.0
        self.disp_off = (0, 0)
        self.photo = None
        self.backend_name = "检测中…"
        self._backend_result = None

        self.cam = None
        self.cam_frame = None        # 摄像头最新帧（BGR）
        self.cam_view = None         # 拍照后的带标注冻结帧
        self.cam_result = None
        self.cam_last = None         # 最近一单 {count, price, amount}
        self.cam_busy = False
        self.cam_frozen = False
        self.cam_job = None
        self.cam_resume_job = None
        self._cam_choices = ["0", "1", "2", "3"]
        self._cam_scanning = False
        self._scan_result = None
        self._capture_payload = None

        settings = self._load_settings()
        self.unit_price_var = tk.StringVar(value=settings.get("unit_price", "1.0"))
        self.cam_index_var = tk.StringVar(value=settings.get("cam_index", "0"))
        self.today_var = tk.StringVar()
        self.cam_roi = settings.get("cam_roi")   # 归一化 (x1, y1, x2, y2)，None=全画面
        self.cam_roi_armed = False
        self._roi_frame_wh = None

        self.mode_var = tk.StringVar(value="camera")
        self.show_mask_var = tk.BooleanVar(value=True)
        self.show_lines_var = tk.BooleanVar(value=True)
        self.show_num_var = tk.BooleanVar(value=True)
        self.truth_var = tk.StringVar()
        self.stats_var = tk.StringVar()
        self.info_var = tk.StringVar()
        self.status_var = tk.StringVar()

        self._build_vars()
        self._build_menu()
        self._build_widgets()
        self._bind_canvas()
        self.switch_mode()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.after(150, self._load_backend_async)

    # ---------- 参数变量 ----------

    def _build_vars(self):
        self.scatter_vars = {
            "sub_method": tk.StringVar(value="YOLO分割"),
            "seg_mode": tk.StringVar(value="HSV"),
            "h_min": tk.StringVar(value="8"),
            "h_max": tk.StringVar(value="45"),
            "s_min": tk.StringVar(value="30"),
            "s_max": tk.StringVar(value="255"),
            "v_min": tk.StringVar(value="80"),
            "v_max": tk.StringVar(value="255"),
            "gray_thresh": tk.StringVar(value="120"),
            "gray_bright": tk.BooleanVar(value=True),
            "min_area": tk.StringVar(value="150"),
            "kernel": tk.StringVar(value="3"),
            "rod_area": tk.StringVar(value="0"),
            "yolo_model": tk.StringVar(value="models/skewer_seg.pt"),
            "yolo_conf": tk.StringVar(value="0.25"),
            "yolo_imgsz": tk.StringVar(value="1600"),
            "yolo_min_area_pct": tk.StringVar(value="0.1"),
            "yolo_min_aspect": tk.StringVar(value="1"),
        }
        self.section_vars = {
            "sub_method": tk.StringVar(value="距离变换峰值"),
            "bin_mode": tk.StringVar(value="Otsu"),
            "manual_thresh": tk.StringVar(value="128"),
            "polarity": tk.StringVar(value="亮端"),
            "use_clahe": tk.BooleanVar(value=True),
            "blur_sigma": tk.StringVar(value="1.2"),
            "open_kernel": tk.StringVar(value="3"),
            "min_distance": tk.StringVar(value="9"),
            "peak_thresh": tk.StringVar(value="2.0"),
            "min_sigma": tk.StringVar(value="2.5"),
            "max_sigma": tk.StringVar(value="6.5"),
            "blob_threshold": tk.StringVar(value="0.08"),
        }

    # ---------- 界面搭建 ----------

    def _build_menu(self):
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="打开图片…", command=self.open_image)
        file_menu.add_command(label="打开文件夹…", command=self.open_folder)
        file_menu.add_command(label="上一张", command=lambda: self.navigate(-1))
        file_menu.add_command(label="下一张", command=lambda: self.navigate(1))
        file_menu.add_separator()
        file_menu.add_command(label="保存标注结果图…", command=self.save_annotated)
        file_menu.add_command(label="打开 results.csv", command=self.open_csv)
        file_menu.add_command(label="打开 sales.csv", command=self.open_sales)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.quit)
        menubar.add_cascade(label="文件", menu=file_menu)

        tool_menu = tk.Menu(menubar, tearoff=0)
        tool_menu.add_command(label="环境信息", command=self.show_env_info)
        menubar.add_cascade(label="工具", menu=tool_menu)
        self.root.config(menu=menubar)

    def _build_widgets(self):
        toolbar = ttk.Frame(self.root, padding=(8, 6))
        toolbar.pack(side="top", fill="x")

        ttk.Button(toolbar, text="打开图片", command=self.open_image).pack(side="left")
        ttk.Button(toolbar, text="打开文件夹", command=self.open_folder).pack(side="left", padx=(6, 0))
        ttk.Button(toolbar, text="上一张", command=lambda: self.navigate(-1)).pack(side="left", padx=(6, 0))
        ttk.Button(toolbar, text="下一张", command=lambda: self.navigate(1)).pack(side="left", padx=(6, 0))
        ttk.Button(toolbar, text="保存结果图", command=self.save_annotated).pack(side="left", padx=(6, 0))

        ttk.Separator(toolbar, orient="vertical").pack(side="left", fill="y", padx=10)
        ttk.Radiobutton(toolbar, text="散落计数", value="scatter", variable=self.mode_var,
                        command=self.switch_mode).pack(side="left")
        ttk.Radiobutton(toolbar, text="截面计数", value="section", variable=self.mode_var,
                        command=self.switch_mode).pack(side="left", padx=(8, 0))
        ttk.Radiobutton(toolbar, text="摄像头收银", value="camera", variable=self.mode_var,
                        command=self.switch_mode).pack(side="left", padx=(8, 0))

        ttk.Separator(toolbar, orient="vertical").pack(side="left", fill="y", padx=10)
        ttk.Checkbutton(toolbar, text="显示掩膜", variable=self.show_mask_var,
                        command=self.render).pack(side="left")
        self.lines_check = ttk.Checkbutton(toolbar, text="显示分割线", variable=self.show_lines_var,
                                           command=self.render)
        self.lines_check.pack(side="left", padx=(8, 0))
        ttk.Checkbutton(toolbar, text="显示编号", variable=self.show_num_var,
                        command=self.render).pack(side="left", padx=(8, 0))

        ttk.Label(self.root, textvariable=self.info_var, anchor="w", padding=(10, 2)).pack(side="top", fill="x")
        ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=(10, 4),
                  relief="sunken").pack(side="bottom", fill="x")

        main = ttk.Frame(self.root)
        main.pack(side="top", fill="both", expand=True)

        self.canvas = tk.Canvas(main, bg="#1e1e1e", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)

        panel = ttk.Frame(main, padding=8, width=350)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        self._build_panels(panel)

    def _build_panels(self, panel):
        top = ttk.Frame(panel)
        top.pack(side="top", fill="x")
        self.scatter_frame = ttk.LabelFrame(top, text="散落计数参数", padding=6)
        self.section_frame = ttk.LabelFrame(top, text="截面计数参数", padding=6)
        self.camera_frame = ttk.LabelFrame(top, text="摄像头收银", padding=6)
        self._build_scatter_panel(self.scatter_frame)
        self._build_section_panel(self.section_frame)
        self._build_camera_panel(self.camera_frame)

        bottom = ttk.Frame(panel)
        bottom.pack(side="top", fill="x", pady=(8, 0))
        ttk.Button(bottom, text="开始计数", command=self.run_count).pack(fill="x", pady=(0, 8))
        ttk.Separator(bottom).pack(fill="x", pady=4)

        row = ttk.Frame(bottom)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text="真实根数").pack(side="left")
        ttk.Entry(row, textvariable=self.truth_var, width=8).pack(side="left", padx=6)
        ttk.Button(row, text="记录本次", command=self.record_result).pack(side="left")

        ttk.Label(bottom, textvariable=self.stats_var, wraplength=320,
                  justify="left").pack(fill="x", pady=(6, 2))
        ttk.Button(bottom, text="打开 results.csv", command=self.open_csv).pack(fill="x", pady=(4, 0))

    def _build_scatter_panel(self, parent):
        v = self.scatter_vars
        ttk.Label(parent, text="子方法").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Combobox(parent, textvariable=v["sub_method"], state="readonly", width=12,
                     values=["YOLO分割", "面积标定"]).grid(row=0, column=1, columnspan=3, sticky="w")
        ttk.Label(parent, text="分割方式").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Combobox(parent, textvariable=v["seg_mode"], state="readonly", width=12,
                     values=["HSV", "灰度"]).grid(row=1, column=1, columnspan=3, sticky="w")

        self._pair_row(parent, 2, "H 下限/上限", v["h_min"], v["h_max"])
        self._pair_row(parent, 3, "S 下限/上限", v["s_min"], v["s_max"])
        self._pair_row(parent, 4, "V 下限/上限", v["v_min"], v["v_max"])

        ttk.Label(parent, text="灰度阈值").grid(row=5, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=v["gray_thresh"], width=6).grid(row=5, column=1, sticky="w")
        ttk.Checkbutton(parent, text="前景为亮", variable=v["gray_bright"]).grid(
            row=5, column=2, columnspan=2, sticky="w")

        self._single_row(parent, 6, "最小连通域面积", v["min_area"])
        self._single_row(parent, 7, "形态学核大小", v["kernel"])

        ttk.Button(parent, text="标定单根", command=self.arm_calibration).grid(
            row=8, column=0, columnspan=2, sticky="w", pady=(6, 2))
        ttk.Entry(parent, textvariable=v["rod_area"], width=9).grid(row=8, column=2, columnspan=2, sticky="w")
        ttk.Label(parent, text="单根面积(px²)：面积标定法用，点击按钮后在画布上拖框选中一根完整签子",
                  wraplength=310, foreground="#666666").grid(
            row=9, column=0, columnspan=4, sticky="w")

        ttk.Label(parent, text="YOLO 模型").grid(row=10, column=0, sticky="w", pady=(8, 2))
        ttk.Entry(parent, textvariable=v["yolo_model"], width=16).grid(
            row=10, column=1, columnspan=2, sticky="w")
        ttk.Button(parent, text="…", width=3, command=self.browse_yolo_model).grid(
            row=10, column=3, sticky="w")
        ttk.Label(parent, text="置信度").grid(row=11, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=v["yolo_conf"], width=5).grid(row=11, column=1, sticky="w")
        ttk.Label(parent, text="imgsz").grid(row=11, column=2, sticky="w", padx=(6, 0))
        ttk.Entry(parent, textvariable=v["yolo_imgsz"], width=5).grid(row=11, column=3, sticky="w")
        ttk.Label(parent, text="最小面积占比%").grid(row=12, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=v["yolo_min_area_pct"], width=5).grid(row=12, column=1, sticky="w")
        ttk.Label(parent, text="最小长宽比").grid(row=12, column=2, sticky="w", padx=(6, 0))
        ttk.Entry(parent, textvariable=v["yolo_min_aspect"], width=5).grid(row=12, column=3, sticky="w")
        ttk.Label(parent, text="后处理过滤：实例面积占画面%<阈值即丢弃（0=关）；长宽比<阈值即丢弃（1=关，跨框/交叉签子慎用）。模型/置信度/imgsz/过滤对散落与摄像头收银共用",
                  wraplength=310, foreground="#666666").grid(
            row=13, column=0, columnspan=4, sticky="w")

    def _build_camera_panel(self, parent):
        ttk.Label(parent, text="摄像头").grid(row=0, column=0, sticky="w", pady=2)
        self.cam_combo = ttk.Combobox(parent, textvariable=self.cam_index_var, width=5,
                                      values=self._cam_choices)
        self.cam_combo.grid(row=0, column=1, sticky="w")
        self.cam_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_cam_index_change())
        self.cam_scan_btn = ttk.Button(parent, text="检测", width=6, command=self._detect_cameras)
        self.cam_scan_btn.grid(row=0, column=2, columnspan=2, sticky="w", padx=(6, 0))
        ttk.Label(parent, text="选择摄像头序号（0 为默认；已打开时切换会自动重开）",
                  wraplength=310, foreground="#666666").grid(
            row=1, column=0, columnspan=4, sticky="w")

        self.cam_btn = ttk.Button(parent, text="打开摄像头", command=self.toggle_camera)
        self.cam_btn.grid(row=2, column=0, columnspan=2, sticky="we", pady=(8, 4))
        self.capture_btn = ttk.Button(parent, text="拍照并计数", command=self.capture_and_count)
        self.capture_btn.grid(row=2, column=2, columnspan=2, sticky="we", padx=(6, 0), pady=(8, 4))
        ttk.Label(parent, text="预览期间不进行任何计数；点“拍照并计数”才结算一单并写入 sales.csv",
                  wraplength=310, foreground="#666666").grid(
            row=3, column=0, columnspan=4, sticky="w")

        ttk.Button(parent, text="框选计数区域", command=self._arm_cam_roi).grid(
            row=4, column=0, columnspan=2, sticky="we", pady=(6, 2))
        ttk.Button(parent, text="清除区域", command=self._clear_cam_roi).grid(
            row=4, column=2, columnspan=2, sticky="we", padx=(6, 0), pady=(6, 2))
        ttk.Label(parent, text="点“框选计数区域”后在实时画面上按住左键拖出矩形，只统计框内（绿框）；未框选=全画面。框选随 settings.json 保存",
                  wraplength=310, foreground="#666666").grid(
            row=5, column=0, columnspan=4, sticky="w")

        ttk.Separator(parent).grid(row=6, column=0, columnspan=4, sticky="we", pady=8)
        ttk.Label(parent, text="每根单价（元）").grid(row=7, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=self.unit_price_var, width=8).grid(row=7, column=1, sticky="w")
        ttk.Button(parent, text="保存单价", command=self._save_settings).grid(
            row=7, column=2, columnspan=2, sticky="w", padx=(6, 0))
        ttk.Label(parent, text="今日收入").grid(row=8, column=0, sticky="w", pady=(8, 0))
        ttk.Label(parent, textvariable=self.today_var, font=("Microsoft YaHei", 15, "bold"),
                  foreground="#c62828", wraplength=310).grid(
            row=9, column=0, columnspan=4, sticky="w", pady=(2, 6))
        ttk.Button(parent, text="打开 sales.csv", command=self.open_sales).grid(
            row=10, column=0, columnspan=2, sticky="w")
        ttk.Button(parent, text="刷新统计", command=self._refresh_today_stats).grid(
            row=10, column=2, columnspan=2, sticky="w", padx=(6, 0))

    def _build_section_panel(self, parent):
        v = self.section_vars
        ttk.Label(parent, text="子方法").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Combobox(parent, textvariable=v["sub_method"], state="readonly", width=14,
                     values=["距离变换峰值", "LoG斑点"]).grid(row=0, column=1, columnspan=3, sticky="w")
        ttk.Label(parent, text="二值化方式").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Combobox(parent, textvariable=v["bin_mode"], state="readonly", width=10,
                     values=["Otsu", "手动"]).grid(row=1, column=1, columnspan=3, sticky="w")

        self._single_row(parent, 2, "手动阈值", v["manual_thresh"])
        ttk.Label(parent, text="极性").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Combobox(parent, textvariable=v["polarity"], state="readonly", width=10,
                     values=["亮端", "暗端"]).grid(row=3, column=1, columnspan=3, sticky="w")
        ttk.Checkbutton(parent, text="启用 CLAHE（提升局部对比度）",
                        variable=v["use_clahe"]).grid(row=4, column=0, columnspan=4, sticky="w", pady=2)

        self._single_row(parent, 5, "模糊 sigma", v["blur_sigma"])
        self._single_row(parent, 6, "开运算核", v["open_kernel"])
        self._single_row(parent, 7, "峰值最小间距", v["min_distance"])
        ttk.Label(parent, text="min_distance ≈ 签子端面直径（像素，约 8–15）",
                  foreground="#666666", wraplength=310).grid(
            row=8, column=0, columnspan=4, sticky="w")
        self._single_row(parent, 9, "峰值阈值", v["peak_thresh"])
        self._pair_row(parent, 10, "blob sigma 范围", v["min_sigma"], v["max_sigma"])
        self._single_row(parent, 11, "blob 阈值", v["blob_threshold"])

        roi_row = ttk.Frame(parent)
        roi_row.grid(row=12, column=0, columnspan=4, sticky="w", pady=(6, 0))
        ttk.Button(roi_row, text="清除 ROI", command=self.clear_roi).pack(side="left")
        ttk.Label(roi_row, text="在画布上拖拽框选 ROI", foreground="#666666").pack(side="left", padx=6)

    def _single_row(self, parent, row, label, var, width=8):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=var, width=width).grid(row=row, column=1, sticky="w")

    def _pair_row(self, parent, row, label, var1, var2):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=var1, width=6).grid(row=row, column=1, sticky="w")
        ttk.Entry(parent, textvariable=var2, width=6).grid(row=row, column=2, sticky="w")

    def _bind_canvas(self):
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_motion)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

    def _on_canvas_configure(self, _event):
        if self.mode == "camera" and (self.cam_roi_armed or self.drag_start is not None):
            return
        self.render()

    # ---------- 模式与状态 ----------

    def switch_mode(self):
        self.mode = self.mode_var.get()
        self.calib_armed = False
        if self.drag_start is not None:
            if self.rubber_id is not None:
                self.canvas.delete(self.rubber_id)
            self.rubber_id = None
            self.drag_start = None
        frames = {
            "scatter": self.scatter_frame,
            "section": self.section_frame,
            "camera": self.camera_frame,
        }
        for frame in frames.values():
            frame.pack_forget()
        frames[self.mode].pack(fill="x")
        self.lines_check.configure(text="显示分割线")
        self._update_info()
        self._update_status()
        self._refresh_stats()
        self.render()

    def _update_info(self):
        if self.mode == "camera":
            area = "框选" if self.cam_roi is not None else "全画面"
            if self.cam_roi_armed:
                text = "摄像头：框选计数区域 — 请在画面上按住左键拖出矩形"
            elif self.cam is None:
                text = "摄像头：未打开"
            elif self.cam_busy:
                text = "摄像头：正在计数…"
            elif self.cam_frozen and self.cam_last is not None:
                extra = (f"    过滤：{self.cam_last['filtered']}"
                         if self.cam_last.get("filtered") else "")
                text = (f"摄像头：已拍照    计数：{self.cam_last['count']}{extra}    "
                        f"金额：¥{self.cam_last['amount']:.2f}")
            else:
                text = "摄像头：预览中（点“拍照并计数”才会计数）"
            self.info_var.set(text + f"｜计数区域：{area}    " + self._sales_summary())
            return
        if self.infer is None:
            self.info_var.set("文件：未打开    计数：--    耗时：--")
            return
        name = os.path.basename(self.image_path or "")
        entry = self.results[self.mode]
        if entry is None:
            self.info_var.set(f"文件：{name}    计数：--    耗时：--")
        else:
            extra = (f"    过滤：{entry['result']['filtered']}"
                     if entry["result"].get("filtered") else "")
            self.info_var.set(
                f"文件：{name}    计数：{entry['result']['count']}{extra}    耗时：{entry['ms']:.1f} ms")

    def _update_status(self):
        self.status_var.set(f"模式：{MODE_NAMES[self.mode]}    后端：{self.backend_name}")

    def _load_backend_async(self):
        def worker():
            self._backend_result = gpu_check.get_backend_name()

        threading.Thread(target=worker, daemon=True).start()
        self._poll_backend(0)

    def _poll_backend(self, tries):
        if self._backend_result is not None:
            self.backend_name = self._backend_result
            self._backend_result = None
            self._update_status()
        elif tries < 120:
            self.root.after(250, lambda: self._poll_backend(tries + 1))

    # ---------- 图片加载与翻页 ----------

    def open_image(self):
        path = filedialog.askopenfilename(
            title="打开图片",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("所有文件", "*.*")],
        )
        if not path:
            return
        self.file_list = []
        self.file_index = -1
        self._load_path(path)

    def open_folder(self):
        folder = filedialog.askdirectory(title="打开文件夹")
        if not folder:
            return
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
        files = sorted(
            os.path.join(folder, name)
            for name in os.listdir(folder)
            if name.lower().endswith(exts)
        )
        if not files:
            messagebox.showwarning("提示", "该文件夹中没有找到图片")
            return
        self.file_list = files
        self.file_index = 0
        self._load_path(files[0])

    def navigate(self, delta):
        if not self.file_list:
            messagebox.showinfo("提示", "请先打开文件夹")
            return
        new_index = self.file_index + delta
        if new_index < 0 or new_index >= len(self.file_list):
            messagebox.showinfo("提示", "已经到头了")
            return
        self.file_index = new_index
        self._load_path(self.file_list[new_index])

    def _load_path(self, path):
        try:
            bgr = imread_cn(path)
        except Exception as exc:
            messagebox.showerror("读取失败", str(exc))
            return
        try:
            self.infer, _scale = resize_long_edge(bgr)
        except Exception as exc:
            messagebox.showerror("读取失败", f"图片缩放失败：{exc}")
            return
        self.bgr = bgr
        self.image_path = path
        self.results = {"scatter": None, "section": None}
        self.roi = None
        self.calib_armed = False
        self.root.title(f"{APP_TITLE} - {os.path.basename(path)}")
        self._update_info()
        self.render()

    # ---------- 参数读取 ----------

    def _int(self, var, name, lo=0, hi=10 ** 9):
        try:
            val = int(float(str(var.get()).strip()))
        except Exception:
            raise ValueError(f"参数“{name}”需为数字")
        if val < lo or val > hi:
            raise ValueError(f"参数“{name}”需在 {lo}–{hi} 之间")
        return val

    def _float(self, var, name, lo=0.0, hi=1e6):
        try:
            val = float(str(var.get()).strip())
        except Exception:
            raise ValueError(f"参数“{name}”需为数字")
        if val < lo or val > hi:
            raise ValueError(f"参数“{name}”需在 {lo}–{hi} 之间")
        return val

    def _read_scatter_params(self):
        v = self.scatter_vars
        params = {
            "sub_method": v["sub_method"].get(),
            "seg_mode": v["seg_mode"].get(),
            "h_min": self._int(v["h_min"], "H 下限", 0, 179),
            "h_max": self._int(v["h_max"], "H 上限", 0, 179),
            "s_min": self._int(v["s_min"], "S 下限", 0, 255),
            "s_max": self._int(v["s_max"], "S 上限", 0, 255),
            "v_min": self._int(v["v_min"], "V 下限", 0, 255),
            "v_max": self._int(v["v_max"], "V 上限", 0, 255),
            "gray_thresh": self._int(v["gray_thresh"], "灰度阈值", 0, 255),
            "gray_bright": bool(v["gray_bright"].get()),
            "min_area": self._int(v["min_area"], "最小连通域面积", 0, 10 ** 8),
            "kernel": self._int(v["kernel"], "形态学核大小", 1, 51),
            "rod_area": self._int(v["rod_area"], "单根面积", 0, 10 ** 8),
            "yolo_model": str(v["yolo_model"].get()).strip(),
            "yolo_conf": self._float(v["yolo_conf"], "YOLO 置信度", 0.01, 1.0),
            "yolo_imgsz": self._int(v["yolo_imgsz"], "YOLO 推理尺寸", 256, 2048),
            "yolo_min_area_pct": self._float(v["yolo_min_area_pct"], "最小面积占比%", 0.0, 100.0),
            "yolo_min_aspect": self._float(v["yolo_min_aspect"], "最小长宽比", 0.0, 100.0),
        }
        if params["h_max"] < params["h_min"]:
            raise ValueError("H 上限不能小于 H 下限")
        if params["s_max"] < params["s_min"]:
            raise ValueError("S 上限不能小于 S 下限")
        if params["v_max"] < params["v_min"]:
            raise ValueError("V 上限不能小于 V 下限")
        return params

    def _read_yolo_params(self):
        v = self.scatter_vars
        return {
            "sub_method": "YOLO分割",
            "yolo_model": str(v["yolo_model"].get()).strip(),
            "yolo_conf": self._float(v["yolo_conf"], "YOLO 置信度", 0.01, 1.0),
            "yolo_imgsz": self._int(v["yolo_imgsz"], "YOLO 推理尺寸", 256, 2048),
            "yolo_min_area_pct": self._float(v["yolo_min_area_pct"], "最小面积占比%", 0.0, 100.0),
            "yolo_min_aspect": self._float(v["yolo_min_aspect"], "最小长宽比", 0.0, 100.0),
        }

    def _read_section_params(self):
        v = self.section_vars
        params = {
            "sub_method": v["sub_method"].get(),
            "bin_mode": v["bin_mode"].get(),
            "manual_thresh": self._int(v["manual_thresh"], "手动阈值", 0, 255),
            "polarity": v["polarity"].get(),
            "use_clahe": bool(v["use_clahe"].get()),
            "blur_sigma": self._float(v["blur_sigma"], "模糊 sigma", 0.0, 50.0),
            "open_kernel": self._int(v["open_kernel"], "开运算核", 1, 51),
            "min_distance": self._int(v["min_distance"], "峰值最小间距", 1, 200),
            "peak_thresh": self._float(v["peak_thresh"], "峰值阈值", 0.0, 100.0),
            "min_sigma": self._float(v["min_sigma"], "blob min_sigma", 0.5, 50.0),
            "max_sigma": self._float(v["max_sigma"], "blob max_sigma", 0.5, 100.0),
            "blob_threshold": self._float(v["blob_threshold"], "blob 阈值", 0.0, 1.0),
        }
        if params["max_sigma"] < params["min_sigma"]:
            raise ValueError("blob max_sigma 不能小于 min_sigma")
        return params

    def _roi_pixels(self):
        if self.roi is None or self.infer is None:
            return None
        h, w = self.infer.shape[:2]
        x1, y1, x2, y2 = self.roi
        return (int(x1 * w), int(y1 * h), min(w, int(x2 * w)), min(h, int(y2 * h)))

    # ---------- 计数 ----------

    def run_count(self):
        if self.mode == "camera":
            messagebox.showinfo("提示", "摄像头收银模式请点击右侧“拍照并计数”。")
            return
        if self.infer is None:
            messagebox.showinfo("提示", "请先打开图片")
            return
        mode = self.mode
        try:
            if mode == "scatter":
                params = self._read_scatter_params()
                t0 = time.perf_counter()
                if params["sub_method"] == "YOLO分割":
                    result = counter_yolo.count(self.infer, params)
                else:
                    result = counter_scatter.count(self.infer, params)
            else:
                params = self._read_section_params()
                t0 = time.perf_counter()
                result = counter_section.count(self.infer, params, self._roi_pixels())
            elapsed = (time.perf_counter() - t0) * 1000.0
        except ValueError as exc:
            messagebox.showerror("计数失败", str(exc))
            return
        except Exception as exc:
            messagebox.showerror("计数失败", f"{type(exc).__name__}: {exc}")
            return
        self.results[mode] = {
            "result": result,
            "params": params,
            "ms": elapsed,
            "file": os.path.basename(self.image_path or ""),
            "sub": params["sub_method"],
        }
        self._update_info()
        self.render()

    # ---------- 叠加显示 ----------

    def _compose_view(self):
        img = self.infer.copy()
        if self.mode == "section" and self.roi is not None:
            rx1, ry1, rx2, ry2 = self._roi_pixels()
            cv2.rectangle(img, (rx1, ry1), (rx2, ry2), (0, 255, 0), 2)

        entry = self.results[self.mode]
        if entry is None:
            return img
        res = entry["result"]

        instances = res.get("instances")
        if self.show_mask_var.get():
            if instances:
                for idx, instance in enumerate(instances):
                    sel = instance > 0
                    if sel.any():
                        color = _palette_color(idx)
                        img[sel] = (img[sel].astype(np.float32) * 0.55 + color * 0.45).astype(np.uint8)
            elif res.get("mask") is not None:
                mask = res["mask"]
                if mask.any():
                    color = np.array((0, 160, 255), np.float32)
                    img[mask > 0] = (img[mask > 0].astype(np.float32) * 0.65 + color * 0.35).astype(np.uint8)

        if self.mode == "scatter":
            skeleton = res.get("skeleton")
            if self.show_lines_var.get() and skeleton is not None:
                img[skeleton > 0] = (255, 255, 0)
            for i, (x, y) in enumerate(res.get("endpoints", [])):
                cv2.circle(img, (x, y), 4, (0, 0, 255), -1)
                if self.show_num_var.get():
                    cv2.putText(img, str(i + 1), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, (0, 255, 255), 1, cv2.LINE_AA)
        else:
            boundary = res.get("boundary")
            if self.show_lines_var.get() and boundary is not None:
                img[boundary] = (255, 255, 0)
            for i, (x, y, r) in enumerate(res.get("peaks", [])):
                cv2.circle(img, (x, y), r, (0, 0, 255), 2)
                if self.show_num_var.get():
                    cv2.putText(img, str(i + 1), (x + r + 2, y - r), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, (0, 255, 255), 1, cv2.LINE_AA)
        return img

    def render(self):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 20 or ch < 20:
            return
        self.canvas.delete("all")
        if self.mode == "camera":
            frame = self.cam_view if self.cam_view is not None else self.cam_frame
            if frame is None:
                hint = "点击右侧“打开摄像头”开始实时预览\n\n预览期间不计数，点“拍照并计数”才结算一单"
                self.canvas.create_text(cw // 2, ch // 2, text=hint, fill="#aaaaaa",
                                        font=("Microsoft YaHei", 14), justify="center")
                return
            view = frame
            interp = Image.LANCZOS if self.cam_view is not None else Image.BILINEAR
        else:
            if self.infer is None:
                self.canvas.create_text(cw // 2, ch // 2, text="请通过“文件”菜单或工具栏打开图片",
                                        fill="#aaaaaa", font=("Microsoft YaHei", 14))
                return
            view = self._compose_view()
            interp = Image.LANCZOS
        h, w = view.shape[:2]
        scale = min(cw / float(w), ch / float(h))
        dw, dh = max(1, int(w * scale)), max(1, int(h * scale))
        rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((dw, dh), interp)
        self.photo = ImageTk.PhotoImage(pil)
        ox, oy = (cw - dw) // 2, (ch - dh) // 2
        self.disp_scale = scale
        self.disp_off = (ox, oy)
        self.canvas.create_image(ox, oy, anchor="nw", image=self.photo)
        if self.mode == "camera" and self.cam_roi is not None:
            rx1 = int(ox + self.cam_roi[0] * dw)
            ry1 = int(oy + self.cam_roi[1] * dh)
            rx2 = int(ox + self.cam_roi[2] * dw)
            ry2 = int(oy + self.cam_roi[3] * dh)
            self.canvas.create_rectangle(rx1, ry1, rx2, ry2, outline="#39ff14", width=2)
        if self.mode == "camera" and self.cam_view is not None and self.cam_last is not None:
            info = self.cam_last
            banner = f"计数 {info['count']} 根 × ¥{info['price']:.2f} = ¥{info['amount']:.2f}"
            tid = self.canvas.create_text(ox + 14, oy + 12, anchor="nw", text=banner,
                                          fill="#ffffff", font=("Microsoft YaHei", 19, "bold"))
            x1, y1, x2, y2 = self.canvas.bbox(tid)
            rect = self.canvas.create_rectangle(x1 - 10, y1 - 6, x2 + 10, y2 + 6,
                                                fill="#000000", outline="")
            self.canvas.tag_lower(rect, tid)

    # ---------- 画布交互（ROI / 标定） ----------

    def _canvas_to_infer(self, cx, cy):
        if self.infer is None:
            return None
        ox, oy = self.disp_off
        x = (cx - ox) / self.disp_scale
        y = (cy - oy) / self.disp_scale
        h, w = self.infer.shape[:2]
        if x < 0 or y < 0 or x >= w or y >= h:
            return None
        return int(x), int(y)

    def _clamp_canvas(self, cx, cy):
        ox, oy = self.disp_off
        dw = int(self.infer.shape[1] * self.disp_scale)
        dh = int(self.infer.shape[0] * self.disp_scale)
        return min(max(cx, ox), ox + dw - 1), min(max(cy, oy), oy + dh - 1)

    def on_press(self, event):
        if self.mode == "camera":
            if not self.cam_roi_armed or self.cam_frame is None:
                return
            self.drag_start = (event.x, event.y, event.x, event.y)
            if self.rubber_id is not None:
                self.canvas.delete(self.rubber_id)
            self.rubber_id = self.canvas.create_rectangle(
                event.x, event.y, event.x, event.y, outline="#39ff14", width=2, dash=(4, 3))
            return
        if self.infer is None:
            return
        if self.mode == "scatter" and not self.calib_armed:
            return
        pt = self._canvas_to_infer(event.x, event.y)
        if pt is None:
            return
        self.drag_start = (event.x, event.y, pt[0], pt[1])
        if self.rubber_id is not None:
            self.canvas.delete(self.rubber_id)
        self.rubber_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#39ff14", width=2, dash=(4, 3))

    def on_motion(self, event):
        if self.drag_start is None or self.rubber_id is None:
            return
        x0, y0 = self.drag_start[0], self.drag_start[1]
        self.canvas.coords(self.rubber_id, min(x0, event.x), min(y0, event.y),
                           max(x0, event.x), max(y0, event.y))

    def on_release(self, event):
        if self.drag_start is None:
            return
        if self.mode == "camera":
            x0, y0, _x, _y = self.drag_start
            self.drag_start = None
            if self.rubber_id is not None:
                self.canvas.delete(self.rubber_id)
                self.rubber_id = None
            self._finish_cam_roi(x0, y0, event.x, event.y)
            return
        _x0c, _y0c, xi0, yi0 = self.drag_start
        self.drag_start = None
        if self.rubber_id is not None:
            self.canvas.delete(self.rubber_id)
            self.rubber_id = None
        cx, cy = self._clamp_canvas(event.x, event.y)
        pt = self._canvas_to_infer(cx, cy)
        if pt is None:
            return
        x1, x2 = sorted((xi0, pt[0]))
        y1, y2 = sorted((yi0, pt[1]))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return
        if self.mode == "section":
            h, w = self.infer.shape[:2]
            self.roi = (x1 / float(w), y1 / float(h), x2 / float(w), y2 / float(h))
            self.render()
            return
        if self.calib_armed:
            self.calib_armed = False
            try:
                params = self._read_scatter_params()
                area = counter_scatter.measure_rod_area(self.infer, params, (x1, y1, x2, y2))
            except ValueError as exc:
                messagebox.showerror("标定失败", str(exc))
                return
            self.scatter_vars["rod_area"].set(str(area))
            messagebox.showinfo("标定完成", f"单根面积已记录为 {area} 像素（推理分辨率）。")

    def arm_calibration(self):
        if self.infer is None:
            messagebox.showinfo("提示", "请先打开图片")
            return
        self.calib_armed = True
        messagebox.showinfo("标定单根", "请在画布上按住鼠标左键拖出一个框，框住一根完整签子。")

    def browse_yolo_model(self):
        path = filedialog.askopenfilename(
            title="选择 YOLO 模型权重",
            filetypes=[("YOLO 模型", "*.pt"), ("所有文件", "*.*")],
        )
        if path:
            self.scatter_vars["yolo_model"].set(path)

    def clear_roi(self):
        self.roi = None
        self.render()

    # ---------- 保存与记录 ----------

    def save_annotated(self):
        if self.mode == "camera":
            if self.cam_view is None:
                messagebox.showinfo("提示", "请先点击“拍照并计数”")
                return
            view = self.cam_view
            initial_dir = CAPTURE_DIR if os.path.isdir(CAPTURE_DIR) else BASE_DIR
            default_name = time.strftime("拍照计数_%Y%m%d_%H%M%S.png")
        else:
            if self.infer is None:
                messagebox.showinfo("提示", "请先打开图片")
                return
            view = self._compose_view()
            stem = os.path.splitext(os.path.basename(self.image_path or "result"))[0]
            initial_dir = os.path.dirname(self.image_path) if self.image_path else BASE_DIR
            default_name = f"{stem}_{MODE_NAMES[self.mode]}_标注.png"
        path = filedialog.asksaveasfilename(
            title="保存标注结果图",
            initialdir=initial_dir,
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG 图片", "*.png"), ("JPEG 图片", "*.jpg")],
        )
        if not path:
            return
        try:
            imwrite_cn(path, view)
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        messagebox.showinfo("已保存", path)

    def record_result(self):
        if self.mode == "camera":
            messagebox.showinfo("提示", "摄像头收银模式会自动记账到 sales.csv，无需“记录本次”。")
            return
        entry = self.results[self.mode]
        if entry is None:
            messagebox.showinfo("提示", "请先点击“开始计数”得到结果")
            return
        try:
            truth = int(str(self.truth_var.get()).strip())
        except ValueError:
            messagebox.showerror("输入错误", "真实根数需填写整数")
            return
        algo = int(entry["result"]["count"])
        row = [
            time.strftime("%Y-%m-%d %H:%M:%S"),
            entry["file"],
            MODE_NAMES[self.mode],
            entry["sub"],
            str(algo),
            str(truth),
            str(abs(algo - truth)),
            f"{entry['ms']:.1f}",
            json.dumps(entry["params"], ensure_ascii=False),
        ]
        try:
            if not os.path.exists(RESULTS_PATH):
                with open(RESULTS_PATH, "w", newline="", encoding="utf-8-sig") as f:
                    writer = csv.writer(f)
                    writer.writerow(CSV_FIELDS)
                    writer.writerow(row)
            else:
                with open(RESULTS_PATH, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(row)
        except OSError as exc:
            messagebox.showerror("写入失败", f"无法写入 results.csv：{exc}")
            return
        self._refresh_stats()

    def _refresh_stats(self):
        if self.mode == "camera":
            self._refresh_today_stats()
            self.stats_var.set("摄像头收银：每拍一单自动写入 sales.csv（时间/计数/单价/金额/图片）")
            return
        mode_name = MODE_NAMES[self.mode]
        total = 0
        errors = []
        times = []
        if os.path.exists(RESULTS_PATH):
            try:
                with open(RESULTS_PATH, "r", newline="", encoding="utf-8-sig") as f:
                    for row in csv.DictReader(f):
                        if row.get("模式") != mode_name:
                            continue
                        total += 1
                        try:
                            errors.append(abs(int(row.get("绝对误差", ""))))
                        except (TypeError, ValueError):
                            pass
                        try:
                            times.append(float(row.get("耗时毫秒", "")))
                        except (TypeError, ValueError):
                            pass
            except Exception:
                pass
        if total == 0:
            self.stats_var.set(f"{mode_name}：暂无可统计记录")
            return
        mae = sum(errors) / len(errors) if errors else 0.0
        avg_ms = sum(times) / len(times) if times else 0.0
        self.stats_var.set(f"{mode_name}：已记录 {total} 条 | MAE {mae:.2f} | 平均耗时 {avg_ms:.0f} ms")

    def open_csv(self):
        if not os.path.exists(RESULTS_PATH):
            messagebox.showinfo("提示", "还没有记录文件，请先“记录本次”")
            return
        try:
            os.startfile(RESULTS_PATH)
        except Exception as exc:
            messagebox.showerror("打开失败", str(exc))

    def open_sales(self):
        if not os.path.exists(SALES_PATH):
            messagebox.showinfo("提示", "还没有销售记录，拍照计数后会自动记账")
            return
        try:
            os.startfile(SALES_PATH)
        except Exception as exc:
            messagebox.showerror("打开失败", str(exc))

    # ---------- 摄像头收银 ----------

    def _load_settings(self):
        price = "1.0"
        cam_index = "0"
        cam_roi = None
        if os.path.exists(SETTINGS_PATH):
            try:
                with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                price = str(data.get("unit_price", price))
                cam_index = str(data.get("cam_index", cam_index))
                raw_roi = data.get("cam_roi")
                if isinstance(raw_roi, (list, tuple)) and len(raw_roi) == 4:
                    vals = [float(v) for v in raw_roi]
                    if all(0.0 <= v <= 1.0 for v in vals) and vals[2] > vals[0] and vals[3] > vals[1]:
                        cam_roi = tuple(vals)
            except Exception:
                pass
        return {"unit_price": price, "cam_index": cam_index, "cam_roi": cam_roi}

    def _save_settings_quiet(self):
        try:
            with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
                json.dump({"unit_price": str(self.unit_price_var.get()).strip(),
                           "cam_index": str(self.cam_index_var.get()).strip(),
                           "cam_roi": list(self.cam_roi) if self.cam_roi is not None else None},
                          f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _save_settings(self):
        try:
            self._read_price()
        except ValueError as exc:
            messagebox.showerror("输入错误", str(exc))
            return
        self._save_settings_quiet()

    def _read_price(self):
        try:
            price = float(str(self.unit_price_var.get()).strip())
        except ValueError:
            raise ValueError("单价需为数字（元/根）")
        if price < 0:
            raise ValueError("单价不能为负数")
        return price

    def toggle_camera(self):
        if self.cam is not None:
            self._close_camera()
            return
        if self.mode != "camera":
            self.mode_var.set("camera")
            self.switch_mode()
        self._open_camera()

    def _open_camera(self):
        try:
            index = int(str(self.cam_index_var.get()).strip())
            if index < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("参数错误", "摄像头序号需为 0、1、2… 这样的整数")
            return
        cap = None
        for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
            try:
                cap = cv2.VideoCapture(index, backend)
                if cap.isOpened():
                    break
                cap.release()
            except Exception:
                pass
            cap = None
        if cap is None:
            messagebox.showerror(
                "摄像头",
                f"无法打开摄像头 {index}：设备不存在或被其他程序占用。\n可点“检测”查看本机可用序号。")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        self.cam = cap
        self.cam_frozen = False
        self.cam_view = None
        self.cam_result = None
        self.cam_btn.configure(text="关闭摄像头")
        self._save_settings_quiet()
        self._update_info()
        self._cam_tick()

    def _close_camera(self):
        if self.cam_job is not None:
            try:
                self.root.after_cancel(self.cam_job)
            except Exception:
                pass
            self.cam_job = None
        if self.cam_resume_job is not None:
            try:
                self.root.after_cancel(self.cam_resume_job)
            except Exception:
                pass
            self.cam_resume_job = None
        if self.cam is not None:
            self.cam.release()
            self.cam = None
        self.cam_frame = None
        self.cam_view = None
        self.cam_result = None
        self.cam_frozen = False
        self.cam_roi_armed = False
        if self.drag_start is not None and self.mode == "camera":
            self.drag_start = None
            if self.rubber_id is not None:
                self.canvas.delete(self.rubber_id)
                self.rubber_id = None
        if not self.cam_busy:
            self.capture_btn.configure(state="normal")
        self.cam_btn.configure(text="打开摄像头")
        self._update_info()
        self.render()

    def _cam_tick(self):
        if self.cam is None:
            return
        ok, frame = self.cam.read()
        if ok and frame is not None:
            self.cam_frame = frame
            if self.mode == "camera" and not self.cam_frozen and not self.cam_roi_armed:
                self.render()
        self.cam_job = self.root.after(30, self._cam_tick)

    def _arm_cam_roi(self):
        if self.mode != "camera":
            self.mode_var.set("camera")
            self.switch_mode()
        if self.cam is None:
            messagebox.showinfo("提示", "请先打开摄像头。")
            return
        if self.cam_frozen:
            if self.cam_resume_job is not None:
                try:
                    self.root.after_cancel(self.cam_resume_job)
                except Exception:
                    pass
                self.cam_resume_job = None
            self.cam_frozen = False
            self.cam_view = None
            self.cam_result = None
        frame = self.cam_frame
        if frame is None:
            messagebox.showinfo("提示", "摄像头画面还未就绪，请稍候再试。")
            return
        self._roi_frame_wh = (frame.shape[1], frame.shape[0])
        self.cam_roi_armed = True
        self._update_info()
        self.render()

    def _finish_cam_roi(self, x0, y0, x1, y1):
        self.cam_roi_armed = False
        fw, fh = self._roi_frame_wh or (0, 0)
        ox, oy = self.disp_off
        sc = self.disp_scale or 1.0
        if fw > 0 and fh > 0:
            dx0, dx1 = sorted((x0, x1))
            dy0, dy1 = sorted((y0, y1))
            rx1 = min(max((dx0 - ox) / sc / fw, 0.0), 1.0)
            rx2 = min(max((dx1 - ox) / sc / fw, 0.0), 1.0)
            ry1 = min(max((dy0 - oy) / sc / fh, 0.0), 1.0)
            ry2 = min(max((dy1 - oy) / sc / fh, 0.0), 1.0)
            if (rx2 - rx1) * fw >= 32 and (ry2 - ry1) * fh >= 32:
                self.cam_roi = (rx1, ry1, rx2, ry2)
                self._save_settings_quiet()
            else:
                messagebox.showinfo("提示", "框选区域太小，已忽略。")
        self._update_info()
        self.render()

    def _clear_cam_roi(self):
        self.cam_roi_armed = False
        if self.mode == "camera" and self.drag_start is not None:
            self.drag_start = None
            if self.rubber_id is not None:
                self.canvas.delete(self.rubber_id)
                self.rubber_id = None
        if self.cam_roi is not None:
            self.cam_roi = None
            self._save_settings_quiet()
        self._update_info()
        self.render()

    def _detect_cameras(self):
        if self.cam is not None:
            messagebox.showinfo("提示", "摄像头正在使用中，请先关闭再检测。")
            return
        if self._cam_scanning:
            return
        self._cam_scanning = True
        self._scan_result = None
        self.cam_scan_btn.configure(state="disabled", text="检测中")

        def worker():
            found = []
            for index in range(5):
                cap = None
                try:
                    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
                    if cap.isOpened():
                        found.append(str(index))
                except Exception:
                    pass
                finally:
                    if cap is not None:
                        cap.release()
            self._scan_result = found

        threading.Thread(target=worker, daemon=True).start()
        self._poll_scan()

    def _poll_scan(self):
        if self._scan_result is not None:
            found = self._scan_result
            self._scan_result = None
            self._cam_scan_done(found)
            return
        self.root.after(150, self._poll_scan)

    def _cam_scan_done(self, found):
        self._cam_scanning = False
        self.cam_scan_btn.configure(state="normal", text="检测")
        if found:
            self._cam_choices = found
            self.cam_combo.configure(values=found)
            if str(self.cam_index_var.get()).strip() not in found:
                self.cam_index_var.set(found[0])
            messagebox.showinfo("摄像头", "可用摄像头序号：" + "、".join(found) + "\n选择序号后点“打开摄像头”。")
        else:
            messagebox.showwarning("摄像头", "未检测到可用摄像头。")

    def _on_cam_index_change(self):
        self._save_settings_quiet()
        if self.cam is not None:
            self._close_camera()
            self._open_camera()

    def capture_and_count(self):
        if self.cam_busy:
            return
        if self.mode != "camera":
            self.mode_var.set("camera")
            self.switch_mode()
        if self.cam_roi_armed:
            self.cam_roi_armed = False
            if self.drag_start is not None:
                self.drag_start = None
            if self.rubber_id is not None:
                self.canvas.delete(self.rubber_id)
                self.rubber_id = None
        if self.cam is None:
            messagebox.showinfo("提示", "请先点击“打开摄像头”。")
            return
        try:
            price = self._read_price()
            params = self._read_yolo_params()
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        ok, frame = self.cam.read()
        if not ok or frame is None:
            messagebox.showerror("拍照失败", "没有取到摄像头画面，请重试。")
            return
        crop_box = None
        if self.cam_roi is not None:
            fh, fw = frame.shape[:2]
            x1 = max(0, min(fw - 1, int(round(self.cam_roi[0] * fw))))
            y1 = max(0, min(fh - 1, int(round(self.cam_roi[1] * fh))))
            x2 = max(0, min(fw, int(round(self.cam_roi[2] * fw))))
            y2 = max(0, min(fh, int(round(self.cam_roi[3] * fh))))
            if x2 - x1 >= 32 and y2 - y1 >= 32 and (x2 - x1) * (y2 - y1) < fw * fh * 0.98:
                crop_box = (x1, y1, x2, y2)
        infer_frame = frame[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]] if crop_box else frame
        self._save_settings_quiet()
        if self.cam_resume_job is not None:
            try:
                self.root.after_cancel(self.cam_resume_job)
            except Exception:
                pass
            self.cam_resume_job = None
        self.cam_frozen = True
        self.cam_busy = True
        self.cam_result = None
        self.cam_frame = frame
        self.cam_view = None
        self.capture_btn.configure(state="disabled")
        self._update_info()
        shot_path = self._save_capture(frame)

        def worker():
            try:
                result = counter_yolo.count(infer_frame, params)
                err = None
            except Exception as exc:
                result, err = None, exc
            self._capture_payload = (frame, result, err, price, shot_path, crop_box)

        threading.Thread(target=worker, daemon=True).start()
        self._poll_capture()

    def _poll_capture(self):
        payload = self._capture_payload
        if payload is not None:
            self._capture_payload = None
            self._capture_done(*payload)
            return
        if self.cam_busy:
            self.root.after(100, self._poll_capture)

    def _capture_done(self, frame, result, err, price, shot_path, crop_box=None):
        self.cam_busy = False
        self.capture_btn.configure(state="normal")
        if err is not None:
            self.cam_frozen = False
            self._update_info()
            self.render()
            messagebox.showerror("计数失败", f"{type(err).__name__}: {err}")
            return
        count = int(result["count"])
        amount = round(count * price, 2)
        self.cam_result = result
        self.cam_last = {"count": count, "price": price, "amount": amount,
                         "filtered": int(result.get("filtered", 0))}
        if crop_box:
            x1, y1, x2, y2 = crop_box
            view = frame.copy()
            view[y1:y2, x1:x2] = self._compose_camera_view(frame[y1:y2, x1:x2], result)
            self.cam_view = view
        else:
            self.cam_view = self._compose_camera_view(frame, result)
        self._append_sale(count, price, amount, shot_path)
        self._refresh_today_stats()
        self._update_info()
        self.render()
        self.cam_resume_job = self.root.after(4000, self._resume_camera)

    def _resume_camera(self):
        self.cam_resume_job = None
        self.cam_frozen = False
        self.cam_view = None
        self.cam_result = None
        self._update_info()
        self.render()

    def _compose_camera_view(self, frame, result):
        img = frame.copy()
        instances = result.get("instances")
        if self.show_mask_var.get():
            if instances:
                for idx, instance in enumerate(instances):
                    sel = instance > 0
                    if sel.any():
                        color = _palette_color(idx)
                        img[sel] = (img[sel].astype(np.float32) * 0.55 + color * 0.45).astype(np.uint8)
            elif result.get("mask") is not None:
                mask = result["mask"]
                if mask.any():
                    color = np.array((0, 160, 255), np.float32)
                    img[mask > 0] = (img[mask > 0].astype(np.float32) * 0.65 + color * 0.35).astype(np.uint8)
        skeleton = result.get("skeleton")
        if self.show_lines_var.get() and skeleton is not None:
            img[skeleton > 0] = (255, 255, 0)
        for i, (x, y) in enumerate(result.get("endpoints", [])):
            cv2.circle(img, (int(x), int(y)), 5, (0, 0, 255), -1)
            if self.show_num_var.get():
                cv2.putText(img, str(i + 1), (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (0, 255, 255), 2, cv2.LINE_AA)
        return img

    def _append_sale(self, count, price, amount, shot_path):
        image_ref = ""
        if shot_path:
            try:
                image_ref = os.path.relpath(shot_path, BASE_DIR)
            except ValueError:
                image_ref = shot_path
        row = [
            time.strftime("%Y-%m-%d %H:%M:%S"),
            str(count),
            f"{price:.2f}",
            f"{amount:.2f}",
            image_ref,
        ]
        try:
            if not os.path.exists(SALES_PATH):
                with open(SALES_PATH, "w", newline="", encoding="utf-8-sig") as f:
                    writer = csv.writer(f)
                    writer.writerow(SALES_FIELDS)
                    writer.writerow(row)
            else:
                with open(SALES_PATH, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(row)
        except OSError as exc:
            messagebox.showerror("记账失败", f"无法写入 sales.csv：{exc}")

    def _save_capture(self, frame):
        try:
            folder = os.path.join(CAPTURE_DIR, time.strftime("%Y%m%d"))
            os.makedirs(folder, exist_ok=True)
            name = time.strftime("%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}" + ".jpg"
            path = os.path.join(folder, name)
            imwrite_cn(path, frame)
            return path
        except Exception:
            return ""

    def _sales_summary(self):
        today = time.strftime("%Y-%m-%d")
        n_today = 0
        sum_today = 0.0
        n_all = 0
        sum_all = 0.0
        if os.path.exists(SALES_PATH):
            try:
                with open(SALES_PATH, "r", newline="", encoding="utf-8-sig") as f:
                    for row in csv.DictReader(f):
                        try:
                            amount = float(row.get("金额", ""))
                        except (TypeError, ValueError):
                            continue
                        n_all += 1
                        sum_all += amount
                        if str(row.get("时间", "")).startswith(today):
                            n_today += 1
                            sum_today += amount
            except Exception:
                pass
        return f"今日收入 ¥{sum_today:.2f}（{n_today} 单）｜ 累计 ¥{sum_all:.2f}"

    def _refresh_today_stats(self):
        self.today_var.set(self._sales_summary())

    def _on_close(self):
        try:
            if self.cam_job is not None:
                self.root.after_cancel(self.cam_job)
                self.cam_job = None
            if self.cam_resume_job is not None:
                self.root.after_cancel(self.cam_resume_job)
                self.cam_resume_job = None
            if self.cam is not None:
                self.cam.release()
                self.cam = None
        except Exception:
            pass
        self.root.destroy()

    # ---------- 环境信息 ----------

    def show_env_info(self):
        win = tk.Toplevel(self.root)
        win.title("环境信息")
        win.geometry("600x380")
        text = tk.Text(win, wrap="word")
        text.pack(fill="both", expand=True, padx=8, pady=8)
        info = gpu_check.collect_env_info()
        text.insert("1.0", info)

        btns = ttk.Frame(win)
        btns.pack(fill="x", padx=8, pady=(0, 8))

        def copy_info():
            self.root.clipboard_clear()
            self.root.clipboard_append(info)
            messagebox.showinfo("已复制", "环境信息已复制到剪贴板", parent=win)

        ttk.Button(btns, text="复制信息", command=copy_info).pack(side="right")


def main():
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
