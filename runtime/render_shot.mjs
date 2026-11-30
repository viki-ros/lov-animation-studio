/**
 * Deterministic Headless Playwright + PixiJS v8 -> FFmpeg Pipe Shot Renderer.
 * Usage: node render_shot.mjs <payload.json> <out.mp4>
 */
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const [payloadPath, outMp4] = process.argv.slice(2);
if (!payloadPath || !outMp4) {
  console.error("Usage: node render_shot.mjs <payload.json> <out.mp4>");
  process.exit(1);
}

const payload = JSON.parse(fs.readFileSync(payloadPath, "utf-8"));
const fps = payload.world?.render_fps || 30;
const dur = payload.shot?.duration_s || 5.0;
const totalFrames = Math.max(1, Math.round(dur * fps));
const width = payload.world?.resolution?.[0] || 1920;
const height = payload.world?.resolution?.[1] || 1080;

const mimeTypes = {
  ".html": "text/html",
  ".js": "application/javascript",
  ".mjs": "application/javascript",
  ".json": "application/json",
  ".css": "text/css",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
};

const server = http.createServer((req, res) => {
  const urlObj = new URL(req.url || "/", "http://127.0.0.1");
  let full;
  if (urlObj.pathname === "/asset") {
    full = urlObj.searchParams.get("p") || "";
  } else {
    const rel = urlObj.pathname === "/" ? "index.html" : urlObj.pathname.replace(/^\/+/, "");
    full = path.join(__dirname, rel);
  }
  if (!full || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
    res.writeHead(404);
    res.end("Not found");
    return;
  }
  const ext = path.extname(full).toLowerCase();
  res.writeHead(200, { "Content-Type": mimeTypes[ext] || "application/octet-stream" });
  fs.createReadStream(full).pipe(res);
});

await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const { port } = server.address();

const t0 = Date.now();
const browser = await chromium.launch({
  headless: true,
  executablePath: fs.existsSync("/usr/bin/google-chrome") ? "/usr/bin/google-chrome" : undefined,
  args: ["--use-gl=angle", "--use-angle=swiftshader-webgl", "--enable-webgl", "--ignore-gpu-blocklist"],
});

const page = await browser.newPage({ viewport: { width, height } });
await page.goto(`http://127.0.0.1:${port}/index.html`, { waitUntil: "networkidle" });
await page.waitForFunction(() => window.__LOV_READY === true, null, { timeout: 15000 });
await page.evaluate((p) => window.__LOV_INIT(p), payload);

fs.mkdirSync(path.dirname(path.resolve(outMp4)), { recursive: true });
const ff = spawn(
  "ffmpeg",
  [
    "-y",
    "-f", "image2pipe",
    "-vcodec", "mjpeg",
    "-r", String(fps),
    "-i", "-",
    "-c:v", "libx264",
    "-pix_fmt", "yuv420p",
    "-crf", "18",
    outMp4,
  ],
  { stdio: ["pipe", "ignore", "pipe"] }
);

let ffErr = "";
ff.stderr.on("data", (d) => { ffErr += d.toString(); });

for (let f = 0; f < totalFrames; f++) {
  await page.evaluate(([idx, r]) => window.__LOV_SEEK(idx, r), [f, fps]);
  const buf = await page.screenshot({ type: "jpeg", quality: 92 });
  if (!ff.stdin.write(buf)) {
    await new Promise((r) => ff.stdin.once("drain", r));
  }
}
ff.stdin.end();
const exitCode = await new Promise((resolve) => ff.on("close", resolve));

await browser.close();
server.close();

if (exitCode !== 0) {
  console.error("FFmpeg error:", ffErr);
  process.exit(1);
}

const wallS = (Date.now() - t0) / 1000;
const effFps = totalFrames / Math.max(0.01, wallS);
console.log(JSON.stringify({ ok: true, out_mp4: outMp4, frames: totalFrames, wall_s: +wallS.toFixed(2), effective_fps: +effFps.toFixed(2) }));
