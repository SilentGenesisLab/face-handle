# -*- coding: UTF-8 -*-
"""
oss_client.py — 阿里云 OSS 上传工具

Bucket : chorify-nova
Region : oss-cn-shenzhen.aliyuncs.com
CDN    : oss3.sligenai.cn
路径   : temp/data/{YYYYMMDD}/{uuid}.{ext}
"""
import os
import uuid
from datetime import datetime

import oss2

# ---------------------------------------------------------------------------
# 配置（优先读环境变量，方便 Docker/k8s 注入）
# ---------------------------------------------------------------------------
OSS_ACCESS_KEY_ID     = os.getenv("OSS_ACCESS_KEY_ID",     "")
OSS_ACCESS_KEY_SECRET = os.getenv("OSS_ACCESS_KEY_SECRET", "")
OSS_ENDPOINT          = os.getenv("OSS_ENDPOINT",          "https://oss-cn-shenzhen.aliyuncs.com")
OSS_BUCKET            = os.getenv("OSS_BUCKET",            "chorify-nova")
OSS_CDN               = os.getenv("OSS_CDN",               "https://oss3.sligenai.cn")
OSS_PATH_PREFIX       = os.getenv("OSS_PATH_PREFIX",       "temp/data")

# ---------------------------------------------------------------------------
# 内部：懒加载 Bucket 实例（线程安全，oss2.Bucket 可复用）
# ---------------------------------------------------------------------------
_bucket: oss2.Bucket | None = None


def _get_bucket() -> oss2.Bucket:
    global _bucket
    if _bucket is None:
        auth    = oss2.Auth(OSS_ACCESS_KEY_ID, OSS_ACCESS_KEY_SECRET)
        _bucket = oss2.Bucket(auth, OSS_ENDPOINT, OSS_BUCKET)
    return _bucket


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------

def upload_bytes(data: bytes, ext: str) -> str:
    """
    上传 bytes 到 OSS，返回可公开访问的 URL。

    参数：
        data : 文件内容
        ext  : 扩展名，带点，如 ".jpg" / ".mp4"

    返回：
        CDN URL，如 https://oss3.sligenai.cn/temp/data/20260407/abc123.jpg
    """
    date_str = datetime.now().strftime("%Y%m%d")
    uid      = uuid.uuid4().hex[:12]
    key      = f"{OSS_PATH_PREFIX}/{date_str}/{uid}{ext}"   # 不带前导 /

    bucket = _get_bucket()
    # 根据 ext 设置 Content-Type
    content_type = _ext_to_mime(ext)
    bucket.put_object(key, data, headers={"Content-Type": content_type})

    return f"{OSS_CDN.rstrip('/')}/{key}"


def upload_file(local_path: str, ext: str | None = None) -> str:
    """
    上传本地文件到 OSS，返回 URL。
    ext 为 None 时从文件名推断。
    """
    from pathlib import Path
    if ext is None:
        ext = Path(local_path).suffix or ".bin"

    date_str = datetime.now().strftime("%Y%m%d")
    uid      = uuid.uuid4().hex[:12]
    key      = f"{OSS_PATH_PREFIX}/{date_str}/{uid}{ext}"

    bucket = _get_bucket()
    bucket.put_object_from_file(
        key, local_path,
        headers={"Content-Type": _ext_to_mime(ext)}
    )
    return f"{OSS_CDN.rstrip('/')}/{key}"


def _ext_to_mime(ext: str) -> str:
    mapping = {
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png":  "image/png",
        ".webp": "image/webp",
        ".mp4":  "video/mp4",
        ".mov":  "video/quicktime",
        ".avi":  "video/x-msvideo",
    }
    return mapping.get(ext.lower(), "application/octet-stream")
