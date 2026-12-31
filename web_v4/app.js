"use strict";

/* V4 网页前端逻辑：只负责界面与交互，计数全部交给后端 HTTP API。
   页面由 web_v4/server.js（Node.js）托管，/api/* 由其反向代理到 Python 计数 API：
   GET /api/health、GET /api/info、POST /api/count。 */

const $ = (id) => document.getElementById(id);
const video = $("video"), preview = $("preview"), pctx = preview.getContext("2d");
const src = document.createElement("canvas"); // 原图（全分辨率）
let stream = null, pts = [], drawing = false, busy = false, hasImage = false;

function msg(t) { $("msg").textContent = t || ""; }

async function checkApi() {
  const pill = $("apiState");
  try {
    const [health, info] = await Promise.all([
      fetch("/api/health").then((r) => r.json()),
      fetch("/api/info").then((r) => r.json()),
    ]);
    if (!health.ok || !info.ok) throw new Error("API 返回异常");
    pill.textContent = "API 在线 · " + health.service + " v" + health.version;
    pill.classList.add("ok");
    pill.classList.remove("bad");
    $("tip").textContent = "单价：" + info.unit_price.toFixed(2) +
      " 元/根（来自 settings.json，经后端 API 获取）";
  } catch (e) {
    pill.textContent = "API 离线 · 点击重试";
    pill.classList.add("bad");
    pill.classList.remove("ok");
    $("tip").textContent = "无法连接后端 API：请在电脑端启动计数 API（api_v4.py）后点右上角重试或刷新本页";
  }
}

function setStage(mode) { // mode: "live" | "edit" | "idle"
  video.style.display = mode === "live" ? "block" : "none";
  preview.style.display = mode === "edit" ? "block" : "none";
  $("empty").style.display = mode === "idle" ? "block" : "none";
  $("btnCam").disabled = mode === "live" || busy;
  $("btnShot").disabled = mode !== "live" || busy;
  $("btnFile").disabled = busy;
  $("btnClear").disabled = mode !== "edit" || busy;
  $("btnCount").disabled = mode !== "edit" || busy;
  $("btnRedo").disabled = mode !== "edit" || busy;
}

async function openCam() {
  msg("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    msg("当前浏览器不支持直接调摄像头，请点“选择照片”。");
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } }, audio: false });
    video.srcObject = stream;
    setStage("live");
    video.play().catch((e) => msg("摄像头画面播放失败：" + e.name + "，可改用“选择照片”。"));
  } catch (e) {
    msg("打开摄像头失败：" + e.name + "。可改用“选择照片”。");
  }
}

function stopCam() {
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  video.srcObject = null;
}

function loadImageIntoSrc(img) {
  src.width = img.naturalWidth || img.videoWidth;
  src.height = img.naturalHeight || img.videoHeight;
  src.getContext("2d").drawImage(img, 0, 0);
  preview.width = src.width;
  preview.height = src.height;
  pts = [];
  hasImage = true;
  $("result").style.display = "none";
  redraw();
  setStage("edit");
}

function redraw() {
  pctx.drawImage(src, 0, 0);
  if (pts.length) {
    pctx.beginPath();
    pctx.moveTo(pts[0][0], pts[0][1]);
    for (const p of pts) pctx.lineTo(p[0], p[1]);
    pctx.strokeStyle = "#39ff14";
    pctx.lineWidth = Math.max(3, src.width / 300);
    pctx.lineJoin = "round";
    pctx.stroke();
  }
}

function canvasPoint(ev) {
  const r = preview.getBoundingClientRect();
  const x = (ev.clientX - r.left) / r.width * preview.width;
  const y = (ev.clientY - r.top) / r.height * preview.height;
  return [Math.round(Math.min(Math.max(x, 0), preview.width - 1)),
          Math.round(Math.min(Math.max(y, 0), preview.height - 1))];
}

preview.addEventListener("pointerdown", (ev) => {
  if (busy) return;
  ev.preventDefault();
  drawing = true;
  pts = [canvasPoint(ev)];
  try { preview.setPointerCapture(ev.pointerId); } catch (e) { /* 合成事件无真实指针，忽略 */ }
  redraw();
});
preview.addEventListener("pointermove", (ev) => {
  if (!drawing || busy) return;
  ev.preventDefault();
  pts.push(canvasPoint(ev));
  redraw();
});
preview.addEventListener("pointerup", () => {
  if (!drawing) return;
  drawing = false;
  if (pts.length >= 3) { // 闭合圈选
    pctx.beginPath();
    pctx.moveTo(pts[0][0], pts[0][1]);
    for (const p of pts) pctx.lineTo(p[0], p[1]);
    pctx.closePath();
    pctx.strokeStyle = "#39ff14";
    pctx.lineWidth = Math.max(3, src.width / 300);
    pctx.stroke();
  } else {
    pts = [];
    redraw();
    msg("圈选点太少，已忽略；不画圈则按整张图计数。");
  }
});

let wasCam = false;
$("apiState").addEventListener("click", checkApi);
$("btnCam").addEventListener("click", () => { wasCam = true; });
$("btnFile").addEventListener("click", () => { wasCam = false; });
$("btnCam").onclick = openCam;
$("btnShot").onclick = () => {
  if (!video.videoWidth) { msg("摄像头画面还没就绪，请稍候。"); return; }
  loadImageIntoSrc(video);
  stopCam();
  msg("用手指沿要统计的签子区域画一圈（可不画，按整图计数）。");
};
$("btnFile").onclick = () => $("file").click();
$("file").onchange = (ev) => {
  const f = ev.target.files && ev.target.files[0];
  if (!f) return;
  const img = new Image();
  img.onload = () => {
    loadImageIntoSrc(img);
    URL.revokeObjectURL(img.src);
    msg("用手指沿要统计的签子区域画一圈（可不画，按整图计数）。");
  };
  img.onerror = () => msg("图片读取失败，请换一张。");
  img.src = URL.createObjectURL(f);
  ev.target.value = "";
};
$("btnClear").onclick = () => { pts = []; redraw(); };
$("btnRedo").onclick = () => {
  hasImage = false;
  pts = [];
  $("result").style.display = "none";
  $("out").style.display = "none";
  setStage("idle");
  if (wasCam) openCam();
  else $("btnFile").click();
};

$("btnCount").onclick = async () => {
  if (busy || !hasImage) return;
  busy = true;
  setStage("edit");
  msg("正在请求后端 API 计数，请稍候…");
  const norm = pts.length >= 3
    ? pts.map((p) => [+(p[0] / preview.width).toFixed(5), +(p[1] / preview.height).toFixed(5)])
    : [];
  const payload = { image: src.toDataURL("image/jpeg", 0.9), polygon: norm };
  try {
    const resp = await fetch("/api/count", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const d = await resp.json();
    if (!d.ok) throw new Error(d.error || ("HTTP " + resp.status));
    $("banner").textContent = "计数 " + d.count + " 根 × ¥" + d.unit_price.toFixed(2) +
                              " = ¥" + d.amount.toFixed(2);
    $("meta").textContent = "后端耗时 " + d.ms + " ms" +
      (d.filtered ? " · 过滤误检 " + d.filtered + " 个" : "") +
      " · 接口 POST /api/count";
    const out = $("out");
    out.src = d.image;
    out.style.display = "block";
    $("result").style.display = "block";
    msg("计数完成。绿圈为本次统计范围（不画圈则按整图计数）。");
  } catch (e) {
    msg("计数失败：" + e.message);
  } finally {
    busy = false;
    setStage("edit");
  }
};

setStage("idle");
checkApi();
