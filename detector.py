# -*- coding: UTF-8 -*-
"""
detector.py — YOLOv8/v12 ONNX 单类人脸检测器（class 0 = face）

自动从模型元数据中解析：
  - 输入尺寸  (model_h, model_w)：动态维度时回退到 fallback_imgsz
  - 输出布局  (num_classes, num_anchors)：自动识别 [N,4+C] / [4+C,N] 两种格式
"""
import cv2
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)   # 屏蔽 WARNING（含 CUDA provider 回退）

_FALLBACK_IMGSZ = 640   # 动态维度时的默认推理尺寸


def _resolve_dim(v, fallback: int) -> int:
    """把 ONNX 维度值（int / str / None）转为具体整数。"""
    if isinstance(v, int) and v > 0:
        return v
    return fallback                 # 动态/符号维度


def _inspect_model(session: ort.InferenceSession):
    """
    解析输入输出元数据，返回：
      input_name, model_h, model_w,
      out_name,
      num_classes,            # 检测类别数（单类人脸 = 1）
      transpose_output        # 输出是否需要转置成 [N, 4+C]
    """
    # ---- 输入 ----
    inp         = session.get_inputs()[0]
    input_name  = inp.name
    in_shape    = inp.shape                     # e.g. [1,3,H,W] / [1,3,'h','w']
    model_h     = _resolve_dim(in_shape[2], _FALLBACK_IMGSZ)
    model_w     = _resolve_dim(in_shape[3], _FALLBACK_IMGSZ)

    # ---- 输出 ----
    out         = session.get_outputs()[0]
    out_name    = out.name
    out_shape   = out.shape                     # e.g. [1,5,8400] or [1,8400,5]

    # 去掉 batch 维
    dims = [_resolve_dim(d, 0) for d in out_shape[1:]]   # 两个维度

    # YOLOv8/v12 单类: 输出列数 = 4 (box) + num_classes
    # 锚点数通常远大于列数，所以取较大值为 num_anchors，较小值推导 num_classes
    d0, d1 = dims[0], dims[1]
    if d0 == 0 or d1 == 0:
        # 动态输出，假设标准 YOLOv8 单类格式 [1, 5, 8400]
        transpose_output = True
        num_classes      = 1
    elif d0 < d1:
        # [1, 4+C, num_anchors]  → 需转置
        transpose_output = True
        num_classes      = d0 - 4
    else:
        # [1, num_anchors, 4+C]  → 已经是行格式
        transpose_output = False
        num_classes      = d1 - 4

    num_classes = max(num_classes, 1)   # 保底

    print(
        f"[FaceDetector] input='{input_name}' {in_shape}  "
        f"→ model_size=({model_h},{model_w})\n"
        f"               output='{out_name}' {out_shape}  "
        f"→ num_classes={num_classes}  transpose={transpose_output}"
    )
    return input_name, model_h, model_w, out_name, num_classes, transpose_output


# ---------------------------------------------------------------------------
# 检测器
# ---------------------------------------------------------------------------

class FaceDetector:
    """线程安全的 ONNX 人脸检测器，启动时自动解析模型规格。"""

    def __init__(
        self,
        model_path:     str,
        conf_threshold: float = 0.20,
        iou_threshold:  float = 0.40,
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold  = iou_threshold

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4

        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)

        (
            self.input_name,
            self.model_h,
            self.model_w,
            self.out_name,
            self.num_classes,
            self.transpose_output,
        ) = _inspect_model(self.session)

    # ------------------------------------------------------------------
    # 预处理
    # ------------------------------------------------------------------
    def _preprocess(self, bgr: np.ndarray):
        """Letterbox 缩放 + BGR→RGB + 归一化，返回 (blob, scale, pad_x, pad_y)"""
        img_h, img_w = bgr.shape[:2]
        scale        = min(self.model_w / img_w, self.model_h / img_h)
        new_w        = int(img_w * scale)
        new_h        = int(img_h * scale)

        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_x = (self.model_w - new_w) / 2
        pad_y = (self.model_h - new_h) / 2
        top    = int(round(pad_y - 0.1));  bottom = int(round(pad_y + 0.1))
        left   = int(round(pad_x - 0.1));  right  = int(round(pad_x + 0.1))

        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb  = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[np.newaxis]   # [1,3,H,W]
        return blob, scale, pad_x, pad_y

    # ------------------------------------------------------------------
    # 后处理
    # ------------------------------------------------------------------
    def _postprocess(
        self,
        raw:    np.ndarray,
        orig_w: int, orig_h: int,
        scale:  float, pad_x: float, pad_y: float,
    ):
        """
        支持输出格式：
          [1, 4+num_classes, num_anchors]  (transpose_output=True)
          [1, num_anchors, 4+num_classes]  (transpose_output=False)

        最后一维的类别部分：
          - 单类：直接作为置信度
          - 多类：取各类最大值作为置信度（face = class 0）
        """
        pred = raw[0]                           # 去掉 batch 维

        if self.transpose_output:               # [4+C, N] → [N, 4+C]
            pred = pred.T

        # pred: [N, 4+C]
        boxes_raw = pred[:, :4]                 # cx, cy, w, h
        cls_raw   = pred[:, 4:]                 # [N, C]

        if cls_raw.shape[1] == 1:
            conf = cls_raw[:, 0]
        else:
            conf = cls_raw.max(axis=1)          # 取最高类置信度

        mask = conf >= self.conf_threshold
        if not mask.any():
            return [], []

        boxes_raw = boxes_raw[mask]
        conf      = conf[mask]

        # cx/cy/w/h → x1/y1/x2/y2（模型坐标系）
        x1 = boxes_raw[:, 0] - boxes_raw[:, 2] / 2
        y1 = boxes_raw[:, 1] - boxes_raw[:, 3] / 2
        x2 = boxes_raw[:, 0] + boxes_raw[:, 2] / 2
        y2 = boxes_raw[:, 1] + boxes_raw[:, 3] / 2
        boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

        # NMS
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(), conf.tolist(),
            self.conf_threshold, self.iou_threshold,
        )
        if len(indices) == 0:
            return [], []
        indices = indices.flatten()

        results, result_scores = [], []
        for i in indices:
            bx1, by1, bx2, by2 = boxes[i]
            ox1 = int(np.clip((bx1 - pad_x) / scale, 0, orig_w))
            oy1 = int(np.clip((by1 - pad_y) / scale, 0, orig_h))
            ox2 = int(np.clip((bx2 - pad_x) / scale, 0, orig_w))
            oy2 = int(np.clip((by2 - pad_y) / scale, 0, orig_h))
            if ox2 > ox1 and oy2 > oy1:
                results.append((ox1, oy1, ox2, oy2))
                result_scores.append(float(conf[i]))
        return results, result_scores

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------
    def detect(self, bgr: np.ndarray):
        """返回 (boxes, scores)；boxes: list[(x1,y1,x2,y2)]，scores: list[float]"""
        orig_h, orig_w = bgr.shape[:2]
        blob, scale, pad_x, pad_y = self._preprocess(bgr)
        raw = self.session.run(None, {self.input_name: blob})[0]
        return self._postprocess(raw, orig_w, orig_h, scale, pad_x, pad_y)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def blur_faces(bgr: np.ndarray, boxes: list, kernel: int = 99) -> np.ndarray:
    """就地高斯模糊 boxes 区域。"""
    k = kernel | 1
    for (x1, y1, x2, y2) in boxes:
        roi = bgr[y1:y2, x1:x2]
        if roi.size > 0:
            bgr[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return bgr
