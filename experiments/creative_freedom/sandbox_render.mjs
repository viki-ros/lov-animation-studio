/**
 * Universal Deterministic Sandbox Renderer for Creative Freedom Experiment (Approaches B & C).
 * Renders any self-contained HTML file exposing window.__RENDER_FRAME(t, dur) to 1920x1080 @ 30fps MP4.
 * Usage: node sandbox_render.mjs <scene.html> <out.mp4> <duration_s> <fps>
 */
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { spawn } from "node:child_process";
import { chromium } from "../../runtime/node_modules/playwright/index.mjs";

const [htmlPath, outMp4, durArg = "10", fpsArg = "30"] = process.argv.slice(2);
if (!htmlPath || !outMp4) {
  console.error("Usage: node sandbox_render.mjs <scene.html> <out.mp4> [dur] [fps]");
  process.exit(1);
}

const dur = parseFloat(durArg);
const fps = parseInt(fpsArg, 10);
const totalFrames = Math.max(1, Math.round(dur * fps));
const width = 1920;
const height = 1080;
const absHtml = path.resolve(htmlPath);
const baseDir = path.dirname(absHtml);

const server = http.createServer((req, res) => {
  const urlObj = new URL(req.url || "/", "http://127.0.0.1");
  const full = urlObj.pathname === "/" ? absHtml : path.join(baseDir, urlObj.pathname.replace(/^\/+/, ""));
  if (!fs.existsSync(full) || fs.statSync(full).isDirectory()) {
    res.writeHead(404);
    res.end("Not found");
    return;
  }
  const ext = path.extname(full).toLowerCase();
  const mimes = { ".html": "text/html", ".js": "application/javascript", ".mjs": "application/javascript", ".css": "text/css", ".png": "image/png" };
  res.writeHead(200, { "Content-Type": mimes[ext] || "application/octet-stream" });
  fs.createReadStream(full).pipe(res);
});

await new Promise((r) => server.listen(0, "127.0.0.1", r));
const { port } = server.address();

const t0 = Date.now();
const consoleErrors = [];
const browser = await chromium.launch({
  headless: true,
  executablePath: fs.existsSync("/usr/bin/google-chrome") ? "/usr/bin/google-chrome" : undefined,
  args: ["--use-gl=angle", "--use-angle=swiftshader-webgl", "--enable-webgl", "--ignore-gpu-blocklist"],
});

const page = await browser.newPage({ viewport: { width, height } });
page.on("pageerror", (e) => consoleErrors.push(String(e)));
page.on("console", (m) => { if (m.type() === "error") consoleErrors.push(m.text()); });

await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: "load", timeout: 20000 });
await page.waitForTimeout(300);

const hasHook = await page.evaluate(() => typeof window.__RENDER_FRAME === "function");
if (!hasHook) {
  await browser.close();
  server.close();
  console.error(JSON.stringify({ ok: false, error: "Missing window.__RENDER_FRAME(t, dur)", console_errors: consoleErrors }));
  process.exit(2);
}

fs.mkdirSync(path.dirname(path.resolve(outMp4)), { recursive: true });
const ff = spawn(
  "ffmpeg",
  ["-y", "-f", "image2pipe", "-vcodec", "mjpeg", "-r", String(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", outMp4],
  { stdio: ["pipe", "ignore", "pipe"] }
);

for (let f = 0; f < totalFrames; f++) {
  const t = f / fps;
  await page.evaluate(([tt, dd]) => window.__RENDER_FRAME(tt, dd), [t, dur]);
  const buf = await page.screenshot({ type: "jpeg", quality: 90 });
  if (!ff.stdin.write(buf)) {
    await new Promise((r) => ff.stdin.once("drain", r));
  }
}
ff.stdin.end();
const exitCode = await new Promise((r) => ff.on("close", r));
await browser.close();
server.close();

if (exitCode !== 0) {
  console.error(JSON.stringify({ ok: false, error: "ffmpeg_failed", exitCode, console_errors: consoleErrors }));
  process.exit(1);
}
const wallS = +((Date.now() - t0) / 1000).toFixed(2);
console.log(JSON.stringify({ ok: true, out_mp4: outMp4, frames: totalFrames, wall_s: wallS, effective_fps: +(totalFrames / Math.max(0.01, wallS)).toFixed(2), console_errors: consoleErrors.slice(0, 5) }));
