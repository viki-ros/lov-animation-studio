import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const [specPath, outMp4] = process.argv.slice(2);
if (!specPath || !outMp4) {
  console.error("Usage: node render_compositor_v3.mjs <scene_spec.json> <out.mp4>");
  process.exit(2);
}

const spec = JSON.parse(fs.readFileSync(specPath, "utf-8"));
const fps = Number(spec.fps || 30);
const durationS = Number(spec.duration_s || 12.0);
const totalFrames = Math.round(durationS * fps);

const htmlUrl = "file://" + path.resolve(__dirname, "cinematic_compositor_v3.html");
const browser = await chromium.launch({
  executablePath: "/usr/bin/google-chrome",
  headless: true,
  args: ["--no-sandbox", "--disable-dev-shm-usage", "--allow-file-access-from-files"],
});

const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
await page.goto(htmlUrl, { waitUntil: "load" });
await page.evaluate(async (s) => await window.loadScene(s), spec);

fs.mkdirSync(path.dirname(path.resolve(outMp4)), { recursive: true });
const ff = spawn("ffmpeg", [
  "-y",
  "-f", "image2pipe",
  "-vcodec", "mjpeg",
  "-r", String(fps),
  "-i", "-",
  "-c:v", "libx264",
  "-preset", "fast",
  "-crf", "15",
  "-pix_fmt", "yuv420p",
  path.resolve(outMp4),
], { stdio: ["pipe", "ignore", "pipe"] });

let ffErr = "";
ff.stderr.on("data", (d) => { ffErr += d.toString(); });

const t0 = Date.now();
for (let f = 0; f < totalFrames; f++) {
  const t = f / fps;
  await page.evaluate((ts) => window.renderFrame(ts), t);
  const buf = await page.screenshot({ type: "jpeg", quality: 95 });
  if (!ff.stdin.write(buf)) {
    await new Promise((res) => ff.stdin.once("drain", res));
  }
}
ff.stdin.end();
const code = await new Promise((res) => ff.on("close", res));
await browser.close();

const wallS = (Date.now() - t0) / 1000;
if (code !== 0) {
  console.error("FFmpeg error:", ffErr);
  process.exit(code);
}
console.log(JSON.stringify({
  ok: true,
  frames: totalFrames,
  fps,
  wall_s: Number(wallS.toFixed(2)),
  render_fps: Number((totalFrames / Math.max(0.01, wallS)).toFixed(2)),
  out_mp4: path.resolve(outMp4),
}));
