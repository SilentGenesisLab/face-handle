"""
YOLO 视频检测 + imshow 实时显示（自动识别 PT / ONNX 模型）
imgsz 自动从模型元数据读取，无需手动指定。

使用方法:
    python test1model.py --model best.pt  --source video.mp4
    python test1model.py --model best.onnx --source video.mp4
    python test1model.py --model best.onnx --source 0            # 摄像头
    python test1model.py --model best.onnx --source 0 --save out.mp4
"""

import argparse
import time
import cv2
import numpy as np
from pathlib import Path

import onnxruntime as ort
ort.set_default_logger_severity(3)


# ================================================================
# 工具：解析 ONNX 模型规格（输入尺寸 + 输出布局）
# ================================================================

_FALLBACK_IMGSZ = 640


def _resolve_dim(v, fallback: int) -> int:
    return v if isinstance(v, int) and v > 0 else fallback


def _inspect_onnx(session: ort.InferenceSession):
    """
    返回:
      input_name, model_h, model_w,
      class_names (dict),
      transpose_output (bool),   # True=[1,4+C,N]  False=[1,N,5+C]
      num_classes (int),         # 真实类别数（从元数据读）
      conf_col (int),            # 置信度在列中的索引
      has_obj_score (bool)       # YOLOv5 格式独立 objectness
    """
    inp        = session.get_inputs()[0]
    input_name = inp.name
    in_shape   = inp.shape
    model_h    = _resolve_dim(in_shape[2], _FALLBACK_IMGSZ)
    model_w    = _resolve_dim(in_shape[3], _FALLBACK_IMGSZ)

    # 类别名从模型元数据读取
    meta  = session.get_modelmeta().custom_metadata_map
    names = {}
    try:
        names = eval(meta.get("names", "{}"))
    except Exception:
        pass
    if not names:
        names = {0: "face"}
    num_classes = len(names)

    # 输出格式自动判断
    out       = session.get_outputs()[0]
    out_shape = out.shape
    d0 = _resolve_dim(out_shape[1], 0)   # dim1（去掉 batch）
    d1 = _resolve_dim(out_shape[2], 0)   # dim2

    if d0 == 0 or d1 == 0:
        # 动态输出：假设 YOLOv8 格式
        transpose_output = True
        has_obj_score    = False
        num_cols         = 4 + num_classes   # 未知，用元数据推断
    elif d0 < d1:
        # [1, 4+extra, N] — YOLOv8/v12 格式，列数 = d0
        transpose_output = True
        has_obj_score    = False
        num_cols         = d0               # 总列数（含 box）
    else:
        # [1, N, 5+C] — YOLOv5 格式，列数 = d1
        transpose_output = False
        has_obj_score    = True
        num_cols         = d1

    # 推断 conf_col：
    #   YOLOv8 单类（4+1=5）或带关键点（4+1+kpts）：col 4 就是置信度
    #   YOLOv8 多类（4+num_classes）：col 4~4+nc-1 是类别分数，取 argmax
    #   YOLOv5（5+nc）：col 4 是 objectness
    extra = num_cols - 4  # box 之后的列数
    if extra == num_classes:
        # 标准多分类，argmax
        conf_col = -1           # -1 表示用 argmax
    else:
        # 单置信度列（单类 or 带关键点）
        conf_col = 4

    providers = session.get_providers()
    print(
        f"[ONNX] input='{input_name}' {in_shape} → size=({model_h},{model_w})\n"
        f"       output {out_shape}  total_cols={num_cols}  "
        f"transpose={transpose_output}  has_obj={has_obj_score}\n"
        f"       classes={num_classes}  conf_col={'argmax' if conf_col==-1 else conf_col}\n"
        f"       backend={providers}"
    )
    return input_name, model_h, model_w, names, transpose_output, num_classes, conf_col, has_obj_score


# ================================================================
# ONNX 检测器
# ================================================================

class ONNXDetector:
    def __init__(self, model_path: str, conf_thres: float = 0.5, iou_thres: float = 0.45):
        self.conf_thres = conf_thres
        self.iou_thres  = iou_thres

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)

        (
            self.input_name,
            self.model_h,
            self.model_w,
            self.names,
            self.transpose_output,
            self.num_classes,
            self.conf_col,
            self.has_obj_score,
        ) = _inspect_onnx(self.session)

    # ---- 预处理：letterbox（保持宽高比）----
    def _preprocess(self, frame: np.ndarray):
        orig_h, orig_w = frame.shape[:2]
        scale  = min(self.model_w / orig_w, self.model_h / orig_h)
        new_w  = int(orig_w * scale)
        new_h  = int(orig_h * scale)
        pad_x  = (self.model_w - new_w) / 2
        pad_y  = (self.model_h - new_h) / 2
        top    = int(round(pad_y - 0.1));  bottom = int(round(pad_y + 0.1))
        left   = int(round(pad_x - 0.1));  right  = int(round(pad_x + 0.1))

        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded  = cv2.copyMakeBorder(
            resized, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb  = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[np.newaxis]
        return blob, scale, pad_x, pad_y, orig_w, orig_h

    # ---- 后处理 ----
    def _postprocess(self, output, scale, pad_x, pad_y, orig_w, orig_h):
        # output 是 session.run 返回的列表，output[0] 是第一个输出 [1, ?, ?]
        # output[0][0] 才是去掉 batch 维的真实数据
        preds = output[0][0]   # [dim1, dim2]，例如 [20, 8400]

        if self.transpose_output:           # [4+extra, N] → [N, 4+extra]
            preds = preds.T                 # → [8400, 20]

        # preds: [N, total_cols]
        boxes_xywh = preds[:, :4]

        if self.conf_col == -1:
            # 标准多分类：col 4~4+nc 是类别分数
            cls_scores  = preds[:, 4 : 4 + self.num_classes]
            class_ids   = np.argmax(cls_scores, axis=1)
            confidences = cls_scores[np.arange(len(cls_scores)), class_ids]
        elif self.has_obj_score:
            # YOLOv5：col 4 = objectness，col 5~5+nc = 类别
            obj_conf   = preds[:, 4]
            cls_scores = preds[:, 5 : 5 + self.num_classes]
            class_ids  = np.argmax(cls_scores, axis=1)
            confidences = obj_conf * cls_scores[np.arange(len(cls_scores)), class_ids]
        else:
            # 单置信度列（单类 / 带关键点模型）：col 4 直接是置信度
            confidences = preds[:, 4]
            class_ids   = np.zeros(len(preds), dtype=int)

        mask        = confidences > self.conf_thres
        boxes_xywh  = boxes_xywh[mask]
        confidences = confidences[mask]
        class_ids   = class_ids[mask]

        if len(boxes_xywh) == 0:
            return []

        # 模型坐标 → 原图坐标（去 letterbox）
        x1 = np.clip((boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2 - pad_x) / scale, 0, orig_w)
        y1 = np.clip((boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2 - pad_y) / scale, 0, orig_h)
        x2 = np.clip((boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2 - pad_x) / scale, 0, orig_w)
        y2 = np.clip((boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2 - pad_y) / scale, 0, orig_h)
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        indices = cv2.dnn.NMSBoxes(
            boxes_xyxy.tolist(), confidences.tolist(),
            self.conf_thres, self.iou_thres
        )
        if len(indices) == 0:
            return []

        results = []
        for i in np.array(indices).flatten():
            results.append({
                "box":   boxes_xyxy[i].astype(int),
                "conf":  float(confidences[i]),
                "cls":   int(class_ids[i]),
                "label": self.names.get(int(class_ids[i]), str(class_ids[i])),
            })
        return results

    def detect(self, frame: np.ndarray):
        blob, scale, pad_x, pad_y, orig_w, orig_h = self._preprocess(frame)
        output = self.session.run(None, {self.input_name: blob})  # list of arrays
        return self._postprocess(output, scale, pad_x, pad_y, orig_w, orig_h)


# ================================================================
# PT 推理
# ================================================================

def run_pt(args):
    from ultralytics import YOLO
    model = YOLO(args.model)
    print(f"[PT] 模型加载完成: {args.model}")

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"无法打开视频源: {args.source}"); return

    writer = _init_writer(cap, args.save)
    print("按 Q 退出")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t0 = time.time()
        results = model(frame, conf=args.conf, verbose=False)[0]
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf  = float(box.conf[0])
            cls   = int(box.cls[0])
            label = f"{model.names[cls]} {conf:.2f}"
            _draw_box(frame, x1, y1, x2, y2, label)
        _draw_fps(frame, time.time() - t0)
        cv2.imshow("YOLO Detection (PT)", frame)
        if writer: writer.write(frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    _cleanup(cap, writer)


# ================================================================
# ONNX 推理
# ================================================================

def run_onnx(args):
    detector = ONNXDetector(args.model, conf_thres=args.conf)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"无法打开视频源: {args.source}"); return

    writer = _init_writer(cap, args.save)
    print("按 Q 退出")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t0 = time.time()
        detections = detector.detect(frame)
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            label = f"{det['label']} {det['conf']:.2f}"
            _draw_box(frame, x1, y1, x2, y2, label)
        _draw_fps(frame, time.time() - t0)
        cv2.imshow("YOLO Detection (ONNX)", frame)
        if writer: writer.write(frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    _cleanup(cap, writer)


# ================================================================
# 工具函数
# ================================================================

def _draw_box(frame, x1, y1, x2, y2, label):
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw, y1), (0, 255, 0), -1)
    cv2.putText(frame, label, (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)


def _draw_fps(frame, dt):
    cv2.putText(frame, f"FPS: {1/max(dt,1e-6):.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)


def _init_writer(cap, save_path):
    if not save_path:
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    print(f"将保存至: {save_path}")
    return writer


def _cleanup(cap, writer):
    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()
    print("结束")


# ================================================================
# 入口
# ================================================================

def main():
    parser = argparse.ArgumentParser(description="YOLO 视频检测 (自动识别 PT/ONNX，imgsz 自动读取)")
    parser.add_argument("--model",  type=str,   default="yolov8n-face.pt", help="模型路径 (.pt 或 .onnx)")
    parser.add_argument("--source", type=str,   default="test.mp4",  help="视频路径或摄像头编号")
    parser.add_argument("--conf",   type=float, default=0.5,         help="置信度阈值")
    parser.add_argument("--save",   type=str,   default="",          help="保存视频路径（可选）")
    args = parser.parse_args()

    ext = Path(args.model).suffix.lower()
    if ext == ".pt":
        print(">>> PT 模型，使用 ultralytics 推理")
        run_pt(args)
    elif ext == ".onnx":
        print(">>> ONNX 模型，使用 onnxruntime 推理")
        run_onnx(args)
    else:
        print(f"不支持的模型格式: {ext}")


if __name__ == "__main__":
    main()
