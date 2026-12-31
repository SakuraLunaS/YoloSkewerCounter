"""V4 前端：保留 V2 界面（摄像头收银 / 图片计数），计数能力封装为独立 HTTP API，
并由本面板启停 Node.js 网页前端（web_v4/server.js）。

V4 不再由 Python 提供计数网页：api_v4.py 只返回 JSON；网页前端是依赖该 API 的
独立 JavaScript 程序，直接使用电脑上已有的 Node.js 环境运行。
V2 的 main.py 与 V3 的 main_v3.py / web_server.py 保持原样，本文件通过子类复用 main.App。
"""

import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from tkinter import messagebox, ttk

import main as v2

APP_TITLE = "烧烤店数签子收银 V4"
API_SERVER = os.path.join(v2.BASE_DIR, "api_v4.py")
WEB_DIR = os.path.join(v2.BASE_DIR, "web_v4")
WEB_SERVER = os.path.join(WEB_DIR, "server.js")


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class AppV4(v2.App):
    def __init__(self, root):
        super().__init__(root)
        root.title(APP_TITLE)
        self.api_proc = None
        self.node_proc = None
        self.svc_queue = queue.Queue()
        self.api_port_var = tk.StringVar(value="8010")
        self.web_port_var = tk.StringVar(value="8080")
        self.api_addr_var = tk.StringVar(value="API 未启动")
        self.web_addr_var = tk.StringVar(value="网页前端未启动")
        self._build_v4_panel()
        self.root.after(200, self._svc_drain)

    # ---------- V4 服务面板 ----------

    def _build_v4_panel(self):
        frame = ttk.LabelFrame(self.root, text="V4 服务面板（计数 HTTP API + Node.js 网页前端）",
                               padding=6)
        frame.pack(side="bottom", fill="x", padx=8, pady=(0, 4))

        row1 = ttk.Frame(frame)
        row1.pack(fill="x")
        ttk.Label(row1, text="API 端口").pack(side="left")
        ttk.Entry(row1, textvariable=self.api_port_var, width=6).pack(side="left", padx=(4, 8))
        self.api_start_btn = ttk.Button(row1, text="启动 API", command=self.api_start)
        self.api_start_btn.pack(side="left")
        self.api_stop_btn = ttk.Button(row1, text="停止 API", command=self.api_stop, state="disabled")
        self.api_stop_btn.pack(side="left", padx=(6, 0))
        ttk.Label(row1, textvariable=self.api_addr_var, foreground="#1565c0").pack(
            side="left", padx=(12, 0))

        row2 = ttk.Frame(frame)
        row2.pack(fill="x", pady=(4, 0))
        ttk.Label(row2, text="网页端口").pack(side="left")
        ttk.Entry(row2, textvariable=self.web_port_var, width=6).pack(side="left", padx=(4, 8))
        self.web_start_btn = ttk.Button(row2, text="启动网页前端", command=self.web_start)
        self.web_start_btn.pack(side="left")
        self.web_stop_btn = ttk.Button(row2, text="停止网页前端", command=self.web_stop, state="disabled")
        self.web_stop_btn.pack(side="left", padx=(6, 0))
        self.web_open_btn = ttk.Button(row2, text="打开本机网页", command=self.web_open)
        self.web_open_btn.pack(side="left", padx=(6, 0))
        ttk.Label(row2, textvariable=self.web_addr_var, foreground="#2e7d32").pack(
            side="left", padx=(12, 0))

        log_row = ttk.Frame(frame)
        log_row.pack(fill="x", pady=(6, 0))
        self.svc_log = tk.Text(log_row, height=8, wrap="word", state="disabled",
                               bg="#101418", fg="#cfd8dc", font=("Consolas", 9),
                               relief="sunken", borderwidth=1)
        scroll = ttk.Scrollbar(log_row, orient="vertical", command=self.svc_log.yview)
        self.svc_log.configure(yscrollcommand=scroll.set)
        self.svc_log.pack(side="left", fill="x", expand=True)
        scroll.pack(side="left", fill="y")
        ttk.Label(frame, text="API 只返回 JSON（/api/health、/api/info、/api/count），不含网页；"
                              "网页由 Node.js 前端（web_v4/server.js）托管并把 /api 转发给 API。"
                              "手机与电脑连同一 Wi-Fi 后打开上方网页地址；日志为 API 与 Node 的实时输出",
                  foreground="#666666").pack(fill="x", pady=(4, 0))

    def _svc_log_append(self, text):
        self.svc_log.configure(state="normal")
        self.svc_log.insert("end", text)
        lines = int(self.svc_log.index("end-1c").split(".")[0])
        if lines > 3000:
            self.svc_log.delete("1.0", f"{lines - 2500}.0")
        self.svc_log.see("end")
        self.svc_log.configure(state="disabled")

    def _read_port(self, var, name):
        try:
            port = int(str(var.get()).strip())
        except ValueError:
            raise ValueError(f"{name}需为整数，如 {var.get()}")
        if not 1 <= port <= 65535:
            raise ValueError(f"{name}需在 1–65535 之间")
        return port

    # ---------- 计数 API ----------

    def api_start(self):
        if self.api_proc is not None:
            return
        try:
            port = self._read_port(self.api_port_var, "API 端口")
            web_port = self._read_port(self.web_port_var, "网页端口")
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        if port == web_port:
            messagebox.showerror("参数错误", "API 端口与网页端口不能相同")
            return
        try:
            proc = subprocess.Popen(
                [sys.executable, API_SERVER, str(port)],
                cwd=v2.BASE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1)
        except Exception as exc:
            messagebox.showerror("启动失败", f"无法启动 api_v4.py：{exc}")
            return
        self.api_proc = proc
        threading.Thread(target=self._reader, args=("API", proc), daemon=True).start()
        self.api_start_btn.configure(state="disabled")
        self.api_stop_btn.configure(state="normal")
        self.api_addr_var.set(f"API 地址：http://{lan_ip()}:{port}")
        self._svc_log_append(f"[V4] 已启动计数 API 进程 PID {proc.pid}，端口 {port}\n")

    def api_stop(self):
        proc = self.api_proc
        if proc is None:
            return
        self._svc_log_append(f"[V4] 正在停止计数 API 进程 PID {proc.pid}…\n")
        try:
            proc.terminate()
        except Exception:
            pass

    # ---------- Node.js 网页前端 ----------

    def web_start(self):
        if self.node_proc is not None:
            return
        node = shutil.which("node")
        if not node:
            messagebox.showerror("未找到 Node.js", "未在 PATH 中找到 node，请确认电脑上已安装 Node.js。")
            return
        try:
            web_port = self._read_port(self.web_port_var, "网页端口")
            api_port = self._read_port(self.api_port_var, "API 端口")
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        if web_port == api_port:
            messagebox.showerror("参数错误", "API 端口与网页端口不能相同")
            return
        try:
            proc = subprocess.Popen(
                [node, WEB_SERVER, str(web_port), str(api_port)],
                cwd=WEB_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1)
        except Exception as exc:
            messagebox.showerror("启动失败", f"无法启动 web_v4/server.js：{exc}")
            return
        self.node_proc = proc
        threading.Thread(target=self._reader, args=("WEB", proc), daemon=True).start()
        self.web_start_btn.configure(state="disabled")
        self.web_stop_btn.configure(state="normal")
        self.web_addr_var.set(f"网页地址：http://{lan_ip()}:{web_port}")
        self._svc_log_append(f"[V4] 已启动网页前端进程 PID {proc.pid}（Node.js），端口 {web_port} → API {api_port}\n")
        if self.api_proc is None:
            self._svc_log_append("[V4] 提示：计数 API 尚未启动，网页计数前请先点“启动 API”\n")

    def web_stop(self):
        proc = self.node_proc
        if proc is None:
            return
        self._svc_log_append(f"[V4] 正在停止网页前端进程 PID {proc.pid}…\n")
        try:
            proc.terminate()
        except Exception:
            pass

    def web_open(self):
        try:
            web_port = self._read_port(self.web_port_var, "网页端口")
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        webbrowser.open(f"http://127.0.0.1:{web_port}/")

    # ---------- 日志与进程回收 ----------

    def _reader(self, tag, proc):
        try:
            for line in proc.stdout:
                self.svc_queue.put((tag, line))
        except Exception:
            pass
        self.svc_queue.put((tag, None))

    def _svc_drain(self):
        while True:
            try:
                tag, item = self.svc_queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                self._svc_exited(tag)
            else:
                self._svc_log_append(item)
        self.root.after(200, self._svc_drain)

    def _svc_exited(self, tag):
        if tag == "API":
            proc = self.api_proc
            self.api_proc = None
            code = proc.poll() if proc is not None else None
            self._svc_log_append(f"[V4] 计数 API 进程已退出（返回码 {code}）\n")
            self.api_start_btn.configure(state="normal")
            self.api_stop_btn.configure(state="disabled")
            self.api_addr_var.set("API 未启动")
        else:
            proc = self.node_proc
            self.node_proc = None
            code = proc.poll() if proc is not None else None
            self._svc_log_append(f"[V4] 网页前端进程已退出（返回码 {code}）\n")
            self.web_start_btn.configure(state="normal")
            self.web_stop_btn.configure(state="disabled")
            self.web_addr_var.set("网页前端未启动")

    def _on_close(self):
        for proc in (self.node_proc, self.api_proc):
            if proc is not None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        super()._on_close()


def main():
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    AppV4(root)
    root.mainloop()


if __name__ == "__main__":
    main()
