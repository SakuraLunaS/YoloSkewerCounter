"use strict";

/**
 * V4 网页前端服务（Node.js，仅用内置模块，无需 npm install）
 * - 托管 web_v4 的静态前端页面（index.html / app.js）
 * - 把 /api/* 原样反向代理给 Python 计数 API（默认 127.0.0.1:8010），页面只用相对路径即可
 * 用法：node server.js [网页端口=8080] [API端口=8010]
 */

const http = require("http");
const fs = require("fs");
const os = require("os");
const path = require("path");

const WEB_DIR = path.resolve(__dirname);
const API_HOST = "127.0.0.1";
const PORT = parsePort(process.argv[2] || process.env.PORT, 8080, "网页端口");
const API_PORT = parsePort(process.argv[3] || process.env.API_PORT, 8010, "API 端口");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
};

function parsePort(raw, fallback, name) {
  const n = Number.parseInt(raw, 10);
  if (!Number.isInteger(n) || n < 1 || n > 65535) {
    console.error(`[WEB] ${name}无效：${raw}，使用默认 ${fallback}`);
    return fallback;
  }
  return n;
}

function lanIp() {
  const nets = os.networkInterfaces();
  for (const name of Object.keys(nets)) {
    for (const info of nets[name] || []) {
      if (info.family === "IPv4" && !info.internal) return info.address;
    }
  }
  return "127.0.0.1";
}

function sendJson(res, code, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(code, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(body),
    "Cache-Control": "no-store",
  });
  res.end(body);
}

function serveStatic(req, res, pathname) {
  if (pathname === "/favicon.ico") {
    res.writeHead(204);
    return res.end();
  }
  const rel = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
  const filePath = path.resolve(WEB_DIR, rel);
  if (!filePath.startsWith(WEB_DIR + path.sep)) return sendJson(res, 404, { ok: false, error: "not found" });
  fs.stat(filePath, (statErr, st) => {
    if (statErr || !st.isFile()) return sendJson(res, 404, { ok: false, error: "not found" });
    fs.readFile(filePath, (err, data) => {
      if (err) {
        console.error(`[WEB] 读取文件失败：${rel} ${err.message}`);
        return sendJson(res, 500, { ok: false, error: "读取文件失败" });
      }
      res.writeHead(200, {
        "Content-Type": MIME[path.extname(filePath).toLowerCase()] || "application/octet-stream",
        "Content-Length": data.length,
        "Cache-Control": "no-store",
      });
      res.end(data);
    });
  });
}

function proxy(req, res, pathname) {
  const headers = { ...req.headers };
  delete headers.expect;
  delete headers.connection;
  headers.host = `${API_HOST}:${API_PORT}`;
  const upstream = http.request({
    host: API_HOST,
    port: API_PORT,
    path: req.url,
    method: req.method,
    headers,
    agent: false,
  }, up => {
    res.writeHead(up.statusCode || 502, up.headers);
    up.pipe(res);
  });
  upstream.on("error", err => {
    console.error(`[WEB] 代理到计数 API 失败：${pathname} ${err.code || err.message}`);
    if (!res.headersSent) {
      sendJson(res, 502, {
        ok: false,
        error: `计数 API 未启动或不可达（${API_HOST}:${API_PORT}），请先在电脑端启动 API`,
      });
    } else {
      res.destroy();
    }
  });
  req.pipe(upstream);
}

const server = http.createServer((req, res) => {
  const t0 = Date.now();
  const pathname = new URL(req.url, "http://localhost").pathname;
  res.on("finish", () => {
    console.log(`[WEB] ${req.method} ${pathname} -> ${res.statusCode} ${Date.now() - t0}ms`);
  });
  if (pathname.startsWith("/api/")) return proxy(req, res, pathname);
  if (req.method !== "GET") return sendJson(res, 405, { ok: false, error: "method not allowed" });
  serveStatic(req, res, pathname);
});

server.on("error", err => {
  if (err.code === "EADDRINUSE") {
    console.error(`[WEB] 端口 ${PORT} 已被占用，请换端口：node server.js <网页端口> <API端口>`);
  } else {
    console.error(`[WEB] 服务启动失败：${err.message}`);
  }
  process.exit(1);
});

server.listen(PORT, "0.0.0.0", () => {
  console.log(`[WEB] V4 网页前端已启动（Node.js ${process.version}，无需安装依赖）`);
  console.log(`[WEB] 本机访问：http://127.0.0.1:${PORT}`);
  console.log(`[WEB] 手机访问：http://${lanIp()}:${PORT}（需与电脑连同一 Wi-Fi）`);
  console.log(`[WEB] /api/* 已代理到计数 API：http://${API_HOST}:${API_PORT}`);
});

function shutdown() {
  server.close(() => {
    console.log("[WEB] V4 网页前端已停止");
    process.exit(0);
  });
  setTimeout(() => process.exit(0), 1000).unref();
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
