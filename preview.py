# -*- coding: UTF-8 -*-
"""
preview.py — YOLO + Tracker 人脸检测预览
颜色说明:
  绿色  — YOLO 当帧直接检出
  黄色  — Kalman 预测（YOLO 未检出，但轨迹在）
  橙色  — 色彩相似度兜底恢复（相似度 ≥ 70%）
用法: python preview.py [视频路径]
"""
import sys
import cv2
from detector import FaceDetector
from tracker  import FaceTracker, interp_boxes

VIDEO_PATH  = "./test.mp4"
MODEL_PATH  = "best.onnx"
CONF        = 0.25
INTERP      = True    # True=隔帧检测+插值（快 2×），False=逐帧检测

# 状态 → 颜色 / 标签
STATUS_STYLE = {
    "detected": ((0,  255,   0), "det"),    # 绿
    "kalman":   ((0,  220, 255), "kal"),    # 黄
    "color":    ((0,  140, 255), "clr"),    # 橙
}

detector = FaceDetector(MODEL_PATH, conf_threshold=CONF)
tracker = FaceTracker(
    high_thresh     = CONF,   # 与检测器阈值对齐，确保新轨迹可被创建
    color_threshold = 0.70,
    max_lost        = 4,
)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"无法打开: {VIDEO_PATH}")
    sys.exit(1)

fps   = cap.get(cv2.CAP_PROP_FPS) or 25
delay = max(1, int(1000 / fps))

print("按 Q 退出 | 按 S 截图保存")

prev_boxes: list = []
buf_frame        = None   # 缓存的奇数帧（插值模式用）
frame_parity     = 0      # 0=偶数帧检测，1=奇数帧缓存

while True:
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        prev_boxes = []; buf_frame = None; frame_parity = 0
        continue

    if INTERP:
        if frame_parity == 0:
            # 偶数帧：检测
            detections, scores = detector.detect(frame)
            tracks      = tracker.update(detections, frame, scores)
            curr_boxes  = [tk["box"] for tk in tracks]

            if buf_frame is not None:
                # 先把上一帧（奇数帧）插值显示
                mid_boxes = interp_boxes(prev_boxes, curr_boxes, alpha=0.5)
                vis_buf   = buf_frame.copy()
                for (x1, y1, x2, y2) in mid_boxes:
                    cv2.rectangle(vis_buf, (x1,y1),(x2,y2),(0,180,180),2)
                    cv2.putText(vis_buf,"interp",(x1,max(y1-6,12)),
                                cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,180,180),1,cv2.LINE_AA)
                cv2.imshow("Face Tracker  [Q=quit  S=screenshot]", vis_buf)
                cv2.waitKey(delay)

            prev_boxes   = curr_boxes
            buf_frame    = None
            frame_parity = 1
            vis          = frame   # 继续走下面的绘制逻辑
            tracks_to_draw = tracks
        else:
            # 奇数帧：缓存，直接跳过本帧绘制（等下一偶数帧插值后再显示）
            buf_frame    = frame.copy()
            frame_parity = 0
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"): break
            continue
    else:
        detections, scores  = detector.detect(frame)
        tracks_to_draw = tracker.update(detections, frame, scores)
        vis = frame

    vis = frame.copy()
    cnt = {"detected": 0, "kalman": 0, "color": 0}

    for tk in tracks_to_draw:
        x1, y1, x2, y2 = tk["box"]
        status = tk["status"]
        tid    = tk["track_id"]
        color, label = STATUS_STYLE.get(status, ((200, 200, 200), "?"))
        cnt[status] = cnt.get(status, 0) + 1

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        tag = f"#{tid} {label}"
        cv2.putText(vis, tag, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # 左上角统计
    summary = (f"total:{len(tracks)}  "
               f"det:{cnt['detected']}  "
               f"kal:{cnt['kalman']}  "
               f"clr:{cnt['color']}")
    cv2.putText(vis, summary, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2, cv2.LINE_AA)

    cv2.imshow("Face Tracker  [Q=quit  S=screenshot]", vis)

    key = cv2.waitKey(delay) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("s"):
        cv2.imwrite("screenshot.jpg", vis)
        print("截图已保存: screenshot.jpg")

cap.release()
cv2.destroyAllWindows()
