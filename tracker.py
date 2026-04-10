# -*- coding: UTF-8 -*-
"""
tracker.py — ByteTrack 人脸跟踪器 + HSV 色彩相似度兜底

ByteTrack 两阶段关联：
  第一阶段：高置信检测框（≥ high_thresh）↔ 活跃轨迹（IoU 匹配）
  第二阶段：低置信检测框（low_thresh ~ high_thresh）↔ 第一阶段未匹配的轨迹
  第三阶段：剩余高置信框 ↔ Lost 轨迹池（防止遮挡后重现）
  色彩兜底：Lost 轨迹用 HSV 直方图相似度验证，相似度 ≥ color_threshold 时恢复
"""
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def interp_boxes(boxes_a: list, boxes_b: list, alpha: float = 0.5) -> list:
    """
    在两帧的检测框之间做线性插值（用于隔帧检测时补全中间帧）。

    匹配策略（双判据，任一满足即配对）：
      - IoU  ≥ 0.10（轻微重叠就算）
      - 归一化中心点距离 < 1.5（人脸移动快时 IoU 低但中心仍接近）

    未匹配的框取两帧各自的中心位置保留（避免输出多余的老/新位置框）：
      - boxes_a 中未匹配的：用 alpha 衰减（偏向 a 侧）
      - boxes_b 中未匹配的：用 1-alpha 衰减（偏向 b 侧）
      这样中间帧只会出现已在该时刻"存在"的框，不会同时出现两帧的位置。
    """
    if not boxes_a and not boxes_b:
        return []
    if not boxes_a:
        return list(boxes_b)
    if not boxes_b:
        return list(boxes_a)

    arr_a = np.array(boxes_a, dtype=float)
    arr_b = np.array(boxes_b, dtype=float)

    # --- 计算中心点归一化距离矩阵 ---
    def centers(arr):
        cx = (arr[:, 0] + arr[:, 2]) / 2
        cy = (arr[:, 1] + arr[:, 3]) / 2
        return cx, cy

    def avg_diag(arr):
        w = arr[:, 2] - arr[:, 0]
        h = arr[:, 3] - arr[:, 1]
        return np.sqrt(w ** 2 + h ** 2)

    cx_a, cy_a = centers(arr_a)
    cx_b, cy_b = centers(arr_b)
    diag_a     = avg_diag(arr_a)   # [N]
    diag_b     = avg_diag(arr_b)   # [M]
    avg_diag_m = (diag_a[:, None] + diag_b[None, :]) / 2   # [N,M]
    dx         = cx_a[:, None] - cx_b[None, :]
    dy         = cy_a[:, None] - cy_b[None, :]
    dist_norm  = np.sqrt(dx ** 2 + dy ** 2) / np.maximum(avg_diag_m, 1)  # [N,M]

    iou_m = iou_matrix(arr_a, arr_b)   # [N,M]

    # 综合得分：两项任一满足即可配对
    can_match = (iou_m >= 0.10) | (dist_norm < 1.5)
    # 贪心：优先 IoU 大的（更可靠）
    score = iou_m.copy()
    score[~can_match] = -1

    matched_a, matched_b = set(), set()
    result = []

    order = np.argsort(-score.ravel())
    for idx in order:
        i, j = divmod(int(idx), len(boxes_b))
        if i in matched_a or j in matched_b:
            continue
        if score[i, j] < 0:
            break
        xa1, ya1, xa2, ya2 = arr_a[i]
        xb1, yb1, xb2, yb2 = arr_b[j]
        result.append((
            int(xa1 + (xb1 - xa1) * alpha),
            int(ya1 + (yb1 - ya1) * alpha),
            int(xa2 + (xb2 - xa2) * alpha),
            int(ya2 + (yb2 - ya2) * alpha),
        ))
        matched_a.add(i)
        matched_b.add(j)

    # 未匹配框：alpha < 0.5 时保留 a 侧（该脸刚消失），alpha > 0.5 保留 b 侧（该脸刚出现）
    # 中间帧 alpha=0.5，各自保留一半：a 侧用 boxes_a，b 侧用 boxes_b
    for i, box in enumerate(boxes_a):
        if i not in matched_a and alpha <= 0.5:
            result.append(tuple(int(v) for v in box))
    for j, box in enumerate(boxes_b):
        if j not in matched_b and alpha >= 0.5:
            result.append(tuple(int(v) for v in box))

    return result


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a:[N,4] b:[M,4] xyxy → [N,M] IoU"""
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ix1 = np.maximum(ax1[:, None], bx1)
    iy1 = np.maximum(ay1[:, None], by1)
    ix2 = np.minimum(ax2[:, None], bx2)
    iy2 = np.minimum(ay2[:, None], by2)
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def linear_assignment(cost: np.ndarray, thresh: float):
    """
    贪心最小代价匹配（cost 已是距离，越小越好）。
    返回 matched[(ti,di)], unmatched_trk[ti], unmatched_det[di]
    """
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))

    matched, used_t, used_d = [], set(), set()
    flat = np.argsort(cost.ravel())
    for idx in flat:
        ti, di = divmod(int(idx), cost.shape[1])
        if ti in used_t or di in used_d:
            continue
        if cost[ti, di] > thresh:
            break
        matched.append((ti, di))
        used_t.add(ti); used_d.add(di)

    unmatched_t = [i for i in range(cost.shape[0]) if i not in used_t]
    unmatched_d = [i for i in range(cost.shape[1]) if i not in used_d]
    return matched, unmatched_t, unmatched_d


def _xyxy_to_cxcywh(box):
    x1, y1, x2, y2 = box
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]


def _cxcywh_to_xyxy(s):
    cx, cy, w, h = s[:4]
    return (int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2))


def _safe_roi(frame: np.ndarray, box):
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def _hsv_hist(bgr: np.ndarray):
    if bgr is None or bgr.size == 0:
        return None
    hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1, norm_type=cv2.NORM_L1)
    return hist


def _color_sim(h1, h2) -> float:
    if h1 is None or h2 is None:
        return 0.0
    return float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))


# ---------------------------------------------------------------------------
# 单条轨迹（STrack）
# ---------------------------------------------------------------------------

class TrackState:
    Tracked = 0
    Lost    = 1
    Removed = 2


class STrack:
    _id_counter = 0

    def __init__(self, box, score: float, frame: np.ndarray):
        STrack._id_counter += 1
        self.track_id  = STrack._id_counter
        self.score     = score
        self.state     = TrackState.Tracked
        self.lost_age  = 0
        self.hits      = 1
        self.status    = "detected"   # detected / kalman / color

        # Kalman 滤波器：状态 [cx,cy,w,h, dcx,dcy]  ← 6D
        # w/h 用常量模型（不估速度），避免 YOLO 尺寸抖动积累成负速度导致框缩小
        kf = cv2.KalmanFilter(6, 4)

        # 状态转移矩阵：cx += dcx, cy += dcy, w/h 保持不变
        # 关键：dcx/dcy 带衰减系数 0.85，丢帧时速度自然消散，防止漂移
        F = np.eye(6, dtype=np.float32)
        F[0, 4] = 1.0    # cx += dcx
        F[1, 5] = 1.0    # cy += dcy
        F[4, 4] = 0.85   # dcx 每帧衰减 15%
        F[5, 5] = 0.85   # dcy 每帧衰减 15%
        kf.transitionMatrix = F

        # 观测矩阵：只观测 [cx, cy, w, h]
        H = np.zeros((4, 6), dtype=np.float32)
        H[0, 0] = H[1, 1] = H[2, 2] = H[3, 3] = 1.0
        kf.measurementMatrix = H

        # 过程噪声：
        #   位置 cx/cy 中等，允许目标移动
        #   尺寸 w/h 极小，防止尺寸漂移
        #   速度 dcx/dcy 极小，防止从检测噪声中学出虚假速度
        Q = np.diag([
            1e-2, 1e-2,   # cx, cy
            1e-4, 1e-4,   # w, h  ← 几乎不允许尺寸自发变化
            5e-4, 5e-4,   # dcx, dcy ← 速度变化极慢，抑制虚假速度
        ]).astype(np.float32)
        kf.processNoiseCov = Q

        # 观测噪声：适度信任 YOLO，位置噪声稍大以平滑抖动
        kf.measurementNoiseCov = np.diag(
            [1e-1, 1e-1,   # cx, cy：平滑位置噪声，减少虚假速度估计
             5e-2, 5e-2]   # w, h
        ).astype(np.float32)

        # 初始协方差：速度初始不确定度适中（不要太大，太大会激进学速度）
        P = np.diag([10., 10., 5., 5., 50., 50.]).astype(np.float32)
        kf.errorCovPost = P

        s = _xyxy_to_cxcywh(box)
        kf.statePost = np.array([*s, 0., 0.], dtype=np.float32).reshape(6, 1)
        # Bug fix: statePre 默认全零，新轨迹首帧 predicted_box() 会返回 (0,0,0,0)
        # 初始化 statePre = statePost，确保首帧就能输出正确的框
        kf.statePre = kf.statePost.copy()
        self.kf = kf

        roi = _safe_roi(frame, box)
        self.hist     = _hsv_hist(roi)
        self.last_box = box

    # ---- Kalman 接口 ----
    def predict(self):
        # predict() 把预测结果写入 statePre，不改变 statePost
        self.kf.predict()

    def predicted_box(self):
        # 必须读 statePre（predict() 的输出），而非 statePost（上帧矫正值）
        return _cxcywh_to_xyxy(self.kf.statePre.flatten())

    def update(self, box, score: float, frame: np.ndarray, status="detected"):
        s = np.array(_xyxy_to_cxcywh(box), dtype=np.float32).reshape(4, 1)
        self.kf.correct(s)
        # correct() 更新 statePost；同步 statePre 确保下一帧 predicted_box() 基准正确
        self.kf.statePre = self.kf.statePost.copy()
        self.score    = score
        self.hits    += 1
        self.lost_age = 0
        self.state    = TrackState.Tracked
        self.status   = status
        self.last_box = box
        roi = _safe_roi(frame, box)
        new_h = _hsv_hist(roi)
        if new_h is not None:
            self.hist = 0.7 * self.hist + 0.3 * new_h if self.hist is not None else new_h

    def mark_lost(self):
        self.state    = TrackState.Lost
        self.lost_age += 1
        self.status   = "kalman"
        # 丢帧时主动将速度砍半，防止残留速度持续漂移
        self.kf.statePost[4] *= 0.5
        self.kf.statePost[5] *= 0.5


# ---------------------------------------------------------------------------
# ByteTracker
# ---------------------------------------------------------------------------

class FaceTracker:
    """
    参数：
        high_thresh     : 新建轨迹的最低置信度，必须 ≤ 检测器 conf_threshold（默认 0.25）
        low_thresh      : 低置信检测框参与第二阶段匹配的下限（默认 0.10）
        match_thresh    : 第一阶段 IoU 匹配阈值（默认 0.50，降低以兼顾快速移动）
        second_thresh   : 第二阶段 IoU 阈值（默认 0.50，宽松）
        color_threshold : 色彩相似度兜底阈值（默认 0.70）
        max_lost        : Lost 轨迹最多保留帧数（默认 4）
    """

    def __init__(
        self,
        high_thresh:     float = 0.25,   # 与检测器 conf_threshold 对齐，否则新轨迹无法创建
        low_thresh:      float = 0.10,
        match_thresh:    float = 0.50,
        second_thresh:   float = 0.50,
        color_threshold: float = 0.70,
        max_lost:        int   = 4,
    ):
        self.high_thresh     = high_thresh
        self.low_thresh      = low_thresh
        self.match_thresh    = match_thresh
        self.second_thresh   = second_thresh
        self.color_threshold = color_threshold
        self.max_lost        = max_lost

        self.tracked_tracks: list[STrack] = []   # 活跃轨迹
        self.lost_tracks:    list[STrack] = []   # 暂时丢失

    # ------------------------------------------------------------------
    def update(self, detections: list, frame: np.ndarray, scores: list | None = None):
        """
        detections : list of (x1,y1,x2,y2)
        scores     : list of float（可选，默认全部 1.0）
        返回: list of dict {box, track_id, status}
        """
        H, W = frame.shape[:2]
        if scores is None:
            scores = [1.0] * len(detections)

        # 分为高/低置信两组
        high_dets, high_scores = [], []
        low_dets,  low_scores  = [], []
        for det, sc in zip(detections, scores):
            if sc >= self.high_thresh:
                high_dets.append(det); high_scores.append(sc)
            elif sc >= self.low_thresh:
                low_dets.append(det);  low_scores.append(sc)

        # ① Kalman 预测所有轨迹
        for t in self.tracked_tracks + self.lost_tracks:
            t.predict()

        # ================================================================
        # 第一阶段：高置信检测 ↔ 活跃轨迹
        # ================================================================
        matched1, unmatched_trk1, unmatched_det1 = self._match(
            self.tracked_tracks, high_dets, 1 - self.match_thresh
        )
        for ti, di in matched1:
            self.tracked_tracks[ti].update(high_dets[di], high_scores[di], frame, "detected")

        # ================================================================
        # 第二阶段：低置信检测 ↔ 第一阶段未匹配的活跃轨迹
        # ================================================================
        remain_trks = [self.tracked_tracks[i] for i in unmatched_trk1]
        matched2, unmatched_trk2, unmatched_det2 = self._match(
            remain_trks, low_dets, 1 - self.second_thresh
        )
        for ti, di in matched2:
            remain_trks[ti].update(low_dets[di], low_scores[di], frame, "detected")

        # 第一阶段未匹配 & 第二阶段也未匹配的轨迹 → 先走色彩兜底，否则转 Lost
        still_unmatched = [remain_trks[i] for i in unmatched_trk2]
        for t in still_unmatched:
            pred_box = t.predicted_box()
            pred_box = (max(0, pred_box[0]), max(0, pred_box[1]),
                        min(W, pred_box[2]), min(H, pred_box[3]))
            sim = _color_sim(t.hist, _hsv_hist(_safe_roi(frame, pred_box)))
            if sim >= self.color_threshold:
                t.update(pred_box, t.score, frame, "color")
            else:
                t.mark_lost()

        # ================================================================
        # 第三阶段：剩余高置信检测 ↔ Lost 轨迹池（遮挡重现场景）
        # ================================================================
        remain_high = [high_dets[i]   for i in unmatched_det1]
        remain_sc   = [high_scores[i] for i in unmatched_det1]
        matched3, unmatched_lost, unmatched_new = self._match(
            self.lost_tracks, remain_high, 1 - self.second_thresh
        )
        recovered = set()
        for ti, di in matched3:
            self.lost_tracks[ti].update(remain_high[di], remain_sc[di], frame, "detected")
            self.tracked_tracks.append(self.lost_tracks[ti])
            recovered.add(ti)

        # ================================================================
        # 新建轨迹（高置信 & 未匹配 & 不在 Lost 中）
        # ================================================================
        for di in unmatched_new:
            self.tracked_tracks.append(STrack(remain_high[di], remain_sc[di], frame))

        # ================================================================
        # 整理：分离活跃 / Lost，超时删除
        # ================================================================
        new_tracked, new_lost = [], []

        # 把本轮 mark_lost 的轨迹移到 lost 池
        for t in self.tracked_tracks:
            if t.state == TrackState.Tracked:
                new_tracked.append(t)
            else:
                new_lost.append(t)

        # 原 lost 池去掉已恢复的，保留其余（lost_age 已在 mark_lost 递增）
        for i, t in enumerate(self.lost_tracks):
            if i not in recovered:
                if t.lost_age < self.max_lost:
                    # 色彩兜底尝试
                    pred_box = t.predicted_box()
                    pred_box = (max(0, pred_box[0]), max(0, pred_box[1]),
                                min(W, pred_box[2]), min(H, pred_box[3]))
                    sim = _color_sim(t.hist, _hsv_hist(_safe_roi(frame, pred_box)))
                    if sim >= self.color_threshold:
                        t.update(pred_box, t.score, frame, "color")
                        new_tracked.append(t)
                    else:
                        t.lost_age += 1
                        new_lost.append(t)
                # lost_age >= max_lost → 丢弃

        self.tracked_tracks = new_tracked
        self.lost_tracks    = new_lost

        # ================================================================
        # 输出
        # ================================================================
        results = []
        for t in self.tracked_tracks:
            box = t.predicted_box()
            box = (max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3]))
            results.append({
                "box":      box,
                "track_id": t.track_id,
                "status":   t.status,
            })
        return results

    # ------------------------------------------------------------------
    def _match(self, tracks: list, dets: list, cost_thresh: float):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        pred = np.array([t.predicted_box() for t in tracks], dtype=float)
        det  = np.array(dets, dtype=float)
        cost = 1.0 - iou_matrix(pred, det)    # [num_trk, num_det]
        return linear_assignment(cost, cost_thresh)
