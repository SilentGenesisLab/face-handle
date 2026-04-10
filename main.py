# -*- coding: UTF-8 -*-
"""
main.py — 高性能人脸模糊 FastAPI 服务

上传接口（原有，保持不变）:
  POST /blur/image          — 上传图片文件，返回模糊图片
  POST /blur/video          — 上传视频文件，返回模糊视频

URL 接口（新增）:
  POST /blur/image/url      — 传入图片 URL，返回模糊图片
  POST /blur/video/url      — 传入视频 URL，返回模糊视频

其他:
  GET  /health              — 健康检查
"""
import asyncio
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import httpx
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, HttpUrl

from detector import blur_faces
from model_factory import load_detector
from oss_client import upload_bytes, upload_file
from tracker import FaceTracker, interp_boxes

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
MODEL_PATH     = os.getenv("MODEL_PATH",     "yolov8n-face.pt")
DEFAULT_CONF   = float(os.getenv("CONF_THRESHOLD", "0.25"))
DEFAULT_IOU    = float(os.getenv("IOU_THRESHOLD",  "0.45"))
DEFAULT_BLUR   = int(os.getenv("BLUR_KERNEL",      "99"))
WORKER_THREADS = int(os.getenv("WORKER_THREADS",   "4"))
# URL 下载超时（秒）
DOWNLOAD_TIMEOUT = float(os.getenv("DOWNLOAD_TIMEOUT", "60"))
# 视频 URL 下载最大字节（默认 500 MB）
MAX_VIDEO_BYTES  = int(os.getenv("MAX_VIDEO_BYTES", str(500 * 1024 * 1024)))

# ---------------------------------------------------------------------------
# 全局资源
# ---------------------------------------------------------------------------
_detector = None
_executor: ThreadPoolExecutor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _detector, _executor
    _detector = load_detector(MODEL_PATH, conf_threshold=DEFAULT_CONF, iou_threshold=DEFAULT_IOU)
    _executor = ThreadPoolExecutor(max_workers=WORKER_THREADS)
    print(f"[startup] model={MODEL_PATH}  backend={_detector.backend}  workers={WORKER_THREADS}")
    yield
    _executor.shutdown(wait=False)
    print("[shutdown] executor closed")


app = FastAPI(
    title="Face Blur API",
    description="YOLO（ONNX/PT）+ OpenCV 高性能人脸模糊服务，支持文件上传与 URL 输入",
    version="2.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------

async def _run_in_thread(fn, *args):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_executor, fn, *args)


def _detect_and_blur(bgr: np.ndarray, conf: float, blur_kernel: int) -> np.ndarray:
    """单帧：检测 + 模糊（在线程池中调用）。"""
    boxes, _ = _detector.detect_with_conf(bgr, conf)
    return blur_faces(bgr, boxes, kernel=blur_kernel)


def _to_h264(src: str, dst: str, audio_src: str | None = None) -> None:
    """
    将 OpenCV 输出的 mp4v 重新编码为浏览器兼容的 H.264。
    策略：优先 NVENC（GPU，极快）→ 失败则回退 libx264 ultrafast（CPU）。
    -movflags +faststart 将 moov atom 移到文件头，支持边下边播。

    audio_src: 若不为 None，则从该文件复用音轨（通常是原始输入视频），
               输出视频会合入该音轨；为 None 时保持无音轨（图片/无音频场景）。
    """
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"

    if audio_src is not None:
        inputs   = ["-i", src, "-i", audio_src]
        av_map   = ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-shortest"]
        base_out = ["-pix_fmt", "yuv420p", "-movflags", "+faststart", *av_map, dst]
    else:
        inputs   = ["-i", src]
        base_out = ["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", dst]

    # 优先尝试 NVENC（硬件编码，速度约 10-30× 快于 libx264）
    nvenc_cmd = [
        ffmpeg, "-y", *inputs,
        "-c:v", "h264_nvenc",
        "-preset", "p2",        # NVENC: p1(最快)~p7(最慢)，p2 速度/质量均衡
        "-rc", "vbr",
        "-cq", "23",
        *base_out,
    ]
    result = subprocess.run(nvenc_cmd, capture_output=True)
    if result.returncode == 0:
        return

    # 回退：libx264 ultrafast（比 fast 约快 4×，文件略大）
    cpu_cmd = [
        ffmpeg, "-y", *inputs,
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "23",
        *base_out,
    ]
    result = subprocess.run(cpu_cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 转码失败:\n{result.stderr[-1000:].decode(errors='replace')}")


def _process_video_cap(cap: cv2.VideoCapture, out_path: str,
                        conf: float, blur_kernel: int, frame_skip: int) -> None:
    """
    核心视频处理循环（在线程池中调用）。

    frame_skip == 0 : 逐帧检测
    frame_skip == 1 : 隔帧检测 + 中间帧做上下两帧的框插值（速度提升约 2×）
    frame_skip >= 2 : 每 N+1 帧检测一次，中间帧复用上一帧结果
    """
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    tracker = FaceTracker(high_thresh=conf, color_threshold=0.70, max_lost=4)

    if frame_skip == 1:
        # ---- 隔帧插值模式 ----------------------------------------
        # 每次取两帧：偶数帧检测，奇数帧缓存后做插值
        prev_boxes  = []          # 上一个检测帧的框
        buf_frame   = None        # 缓存的奇数帧

        while True:
            # --- 偶数帧：检测 ---
            ret, frame_even = cap.read()
            if not ret:
                # 视频结束，把最后缓存的奇数帧用 prev_boxes 补写
                if buf_frame is not None:
                    writer.write(blur_faces(buf_frame, prev_boxes, blur_kernel))
                break

            boxes_even, scores_even = _detector.detect_with_conf(frame_even, conf)
            tracks_even = tracker.update(boxes_even, frame_even, scores_even)
            curr_boxes  = [tk["box"] for tk in tracks_even]

            # 如果有上一帧缓存的奇数帧，用插值补全并先写出
            if buf_frame is not None:
                mid_boxes = interp_boxes(prev_boxes, curr_boxes, alpha=0.5)
                writer.write(blur_faces(buf_frame, mid_boxes, blur_kernel))

            # 写出当前偶数帧
            writer.write(blur_faces(frame_even, curr_boxes, blur_kernel))
            prev_boxes = curr_boxes

            # --- 奇数帧：缓存 ---
            ret, frame_odd = cap.read()
            if not ret:
                break
            buf_frame = frame_odd   # 等下一个偶数帧检测后再插值写出

    else:
        # ---- 通用模式：每 frame_skip+1 帧检测一次，中间帧复用 ----
        last_boxes = []
        frame_idx  = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_skip == 0 or frame_idx % (frame_skip + 1) == 0:
                boxes, scores = _detector.detect_with_conf(frame, conf)
                tracks     = tracker.update(boxes, frame, scores)
                last_boxes = [tk["box"] for tk in tracks]
            else:
                tracker.update([], frame)   # 保持 Kalman 预测

            writer.write(blur_faces(frame, last_boxes, blur_kernel))
            frame_idx += 1

    cap.release()
    writer.release()


async def _download_bytes(url: str, max_bytes: int) -> bytes:
    """异步 HTTP 下载，超大文件抛 413。"""
    async with httpx.AsyncClient(timeout=DOWNLOAD_TIMEOUT, follow_redirects=True) as client:
        async with client.stream("GET", url) as resp:
            if resp.status_code != 200:
                raise HTTPException(resp.status_code, f"下载失败: HTTP {resp.status_code}")
            chunks = []
            total  = 0
            async for chunk in resp.aiter_bytes(65536):
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(413, f"文件过大，超过限制 {max_bytes // 1024 // 1024} MB")
                chunks.append(chunk)
    return b"".join(chunks)


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------
@app.get("/health", summary="健康检查")
async def health():
    return {"status": "ok", "model": MODEL_PATH, "backend": _detector.backend}


# ===========================================================================
# 上传接口（原有，保持不变）
# ===========================================================================

# ---------------------------------------------------------------------------
# POST /blur/image  — 文件上传
# ---------------------------------------------------------------------------
@app.post("/blur/image", summary="[上传] 图片人脸模糊，处理后上传 OSS 返回 URL")
async def blur_image(
    file: UploadFile = File(..., description="图片文件（jpg/png/bmp/webp）"),
    conf: float = Query(DEFAULT_CONF, ge=0.01, le=1.0, description="置信度阈值"),
    blur_kernel: int = Query(DEFAULT_BLUR, ge=3, le=301, description="高斯核大小"),
    output_format: str = Query("jpeg", pattern="^(jpeg|png)$", description="输出格式"),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "上传文件为空")

    def _work():
        arr = np.frombuffer(raw, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("无法解码图片")
        result  = _detect_and_blur(bgr, conf, blur_kernel)
        ext     = ".jpg" if output_format == "jpeg" else ".png"
        ok, buf = cv2.imencode(ext, result)
        if not ok:
            raise ValueError("编码失败")
        img_bytes = buf.tobytes()
        url = upload_bytes(img_bytes, ext)
        return url, img_bytes, f"image/{output_format}"

    try:
        url, img_bytes, media_type = await _run_in_thread(_work)
    except ValueError as e:
        raise HTTPException(422, str(e))

    return {"url": url, "size": len(img_bytes)}


# ---------------------------------------------------------------------------
# POST /blur/video  — 文件上传
# ---------------------------------------------------------------------------
@app.post("/blur/video", summary="[上传] 视频人脸模糊，处理后上传 OSS 返回 URL")
async def blur_video(
    file: UploadFile = File(..., description="视频文件"),
    conf: float = Query(DEFAULT_CONF, ge=0.01, le=1.0, description="置信度阈值"),
    blur_kernel: int = Query(DEFAULT_BLUR, ge=3, le=301, description="高斯核大小"),
    frame_skip: int = Query(1, ge=0, le=10, description="跳帧数（0=逐帧；1=隔帧检测+插值，推荐；≥2=复用上帧）"),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "上传文件为空")

    def _work() -> str:
        suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(raw)
            in_path = f.name
        raw_path = in_path + "_raw.mp4"   # OpenCV mp4v 输出
        out_path = in_path + "_out.mp4"   # ffmpeg H.264 输出
        try:
            cap = cv2.VideoCapture(in_path)
            if not cap.isOpened():
                raise ValueError("无法解析视频")
            _process_video_cap(cap, raw_path, conf, blur_kernel, frame_skip)
            _to_h264(raw_path, out_path, audio_src=in_path)   # 转 H.264 + faststart + 复用原音轨
            url = upload_file(out_path, ".mp4")
            return url
        finally:
            for p in (in_path, raw_path, out_path):
                try: os.unlink(p)
                except OSError: pass

    try:
        url = await _run_in_thread(_work)
    except ValueError as e:
        raise HTTPException(422, str(e))

    return {"url": url}


# ===========================================================================
# URL 接口（新增）
# ===========================================================================

class ImageUrlRequest(BaseModel):
    url:           HttpUrl
    conf:          float = DEFAULT_CONF
    blur_kernel:   int   = DEFAULT_BLUR
    output_format: str   = "jpeg"   # "jpeg" | "png"


class VideoUrlRequest(BaseModel):
    url:         HttpUrl
    conf:        float = DEFAULT_CONF
    blur_kernel: int   = DEFAULT_BLUR
    frame_skip:  int   = 0


# ---------------------------------------------------------------------------
# POST /blur/image/url  — 图片 URL
# ---------------------------------------------------------------------------
@app.post("/blur/image/url", summary="[URL] 图片人脸模糊，处理后上传 OSS 返回 URL")
async def blur_image_url(req: ImageUrlRequest):
    if req.output_format not in ("jpeg", "png"):
        raise HTTPException(400, "output_format 仅支持 jpeg / png")

    # 1. 异步下载（图片限 50 MB）
    raw = await _download_bytes(str(req.url), max_bytes=50 * 1024 * 1024)

    # 2. 推理 + 上传
    def _work():
        arr = np.frombuffer(raw, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("URL 内容无法解码为图片")
        result    = _detect_and_blur(bgr, req.conf, req.blur_kernel)
        ext       = ".jpg" if req.output_format == "jpeg" else ".png"
        ok, buf   = cv2.imencode(ext, result)
        if not ok:
            raise ValueError("编码失败")
        img_bytes = buf.tobytes()
        url       = upload_bytes(img_bytes, ext)
        return url, len(img_bytes)

    try:
        url, size = await _run_in_thread(_work)
    except ValueError as e:
        raise HTTPException(422, str(e))

    return {"url": url, "size": size}


# ---------------------------------------------------------------------------
# POST /blur/video/url  — 视频 URL
# ---------------------------------------------------------------------------
@app.post("/blur/video/url", summary="[URL] 视频人脸模糊")
async def blur_video_url(req: VideoUrlRequest):
    # 1. 异步流式下载到临时文件（避免大视频撑爆内存）
    url_str = str(req.url)
    suffix  = Path(url_str.split("?")[0]).suffix or ".mp4"

    tmp_in = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        async with httpx.AsyncClient(timeout=DOWNLOAD_TIMEOUT, follow_redirects=True) as client:
            async with client.stream("GET", url_str) as resp:
                if resp.status_code != 200:
                    raise HTTPException(resp.status_code, f"下载失败: HTTP {resp.status_code}")
                total = 0
                async for chunk in resp.aiter_bytes(65536):
                    total += len(chunk)
                    if total > MAX_VIDEO_BYTES:
                        tmp_in.close()
                        os.unlink(tmp_in.name)
                        raise HTTPException(413, f"视频超过限制 {MAX_VIDEO_BYTES//1024//1024} MB")
                    tmp_in.write(chunk)
        tmp_in.close()
    except HTTPException:
        raise
    except Exception as e:
        tmp_in.close()
        try: os.unlink(tmp_in.name)
        except OSError: pass
        raise HTTPException(502, f"下载出错: {e}")

    in_path  = tmp_in.name
    raw_path = in_path + "_raw.mp4"
    out_path = in_path + "_out.mp4"

    # 2. 在线程池中处理 + 上传 OSS
    def _work() -> str:
        try:
            cap = cv2.VideoCapture(in_path)
            if not cap.isOpened():
                raise ValueError("无法解析视频")
            _process_video_cap(cap, raw_path, req.conf, req.blur_kernel, req.frame_skip)
            _to_h264(raw_path, out_path, audio_src=in_path)
            url = upload_file(out_path, ".mp4")
            return url
        finally:
            for p in (in_path, raw_path, out_path):
                try: os.unlink(p)
                except OSError: pass

    try:
        url = await _run_in_thread(_work)
    except ValueError as e:
        raise HTTPException(422, str(e))

    return {"url": url}


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, workers=1, reload=False)
