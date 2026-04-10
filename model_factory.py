# -*- coding: UTF-8 -*-
"""
model_factory.py — 统一检测器接口，自动按后缀选择 ONNX / PT 推理后端

对外只暴露一个工厂函数:
    detector = load_detector(model_path, conf_threshold, iou_threshold)

两种后端均实现:
    detector.detect(bgr: np.ndarray) -> (boxes, scores)
        boxes : list of (x1, y1, x2, y2)
        scores: list of float
"""

from pathlib import Path
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# ONNX 后端（复用 detector.py）
# ---------------------------------------------------------------------------

class _OnnxBackend:
    """薄封装，暴露统一接口。"""

    def __init__(self, model_path: str, conf_threshold: float, iou_threshold: float):
        from detector import FaceDetector
        self._det = FaceDetector(model_path, conf_threshold=conf_threshold, iou_threshold=iou_threshold)
        self.conf_threshold = conf_threshold
        self.iou_threshold  = iou_threshold
        self.backend        = "onnx"

    def detect(self, bgr: np.ndarray):
        old = self._det.conf_threshold
        self._det.conf_threshold = self.conf_threshold
        try:
            return self._det.detect(bgr)
        finally:
            self._det.conf_threshold = old

    def detect_with_conf(self, bgr: np.ndarray, conf: float):
        old = self._det.conf_threshold
        self._det.conf_threshold = conf
        try:
            return self._det.detect(bgr)
        finally:
            self._det.conf_threshold = old


# ---------------------------------------------------------------------------
# PT 后端（ultralytics YOLO）
# ---------------------------------------------------------------------------

class _PtBackend:
    def __init__(self, model_path: str, conf_threshold: float, iou_threshold: float):
        from ultralytics import YOLO
        self._model         = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold  = iou_threshold
        self.backend        = "pt"
        print(f"[PTBackend] 模型加载完成: {model_path}")

    def _run(self, bgr: np.ndarray, conf: float):
        results = self._model.predict(
            bgr,
            conf=conf,
            iou=self.iou_threshold,
            verbose=False,
            max_det=1000,
        )
        boxes, scores = [], []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                sc = float(box.conf[0])
                # 只取 class 0（人脸）
                if int(box.cls[0]) == 0:
                    boxes.append((x1, y1, x2, y2))
                    scores.append(sc)
        return boxes, scores

    def detect(self, bgr: np.ndarray):
        return self._run(bgr, self.conf_threshold)

    def detect_with_conf(self, bgr: np.ndarray, conf: float):
        return self._run(bgr, conf)


# ---------------------------------------------------------------------------
# 工厂函数
# ---------------------------------------------------------------------------

def load_detector(model_path: str, conf_threshold: float = 0.25, iou_threshold: float = 0.45):
    """
    自动根据模型后缀选择后端：
      .onnx → ONNXRuntime（无框架依赖，推荐生产）
      .pt   → ultralytics YOLO（需安装 ultralytics）
    """
    ext = Path(model_path).suffix.lower()
    if ext == ".onnx":
        return _OnnxBackend(model_path, conf_threshold, iou_threshold)
    elif ext == ".pt":
        return _PtBackend(model_path, conf_threshold, iou_threshold)
    else:
        raise ValueError(f"不支持的模型格式: {ext}，仅支持 .onnx / .pt")
