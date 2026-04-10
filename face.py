# -*- coding: UTF-8 -*-
'''
@Project :AI-centre 
@Author  :风吹落叶
@Contack :Waitkey1@outlook.com
@Version :V1.0
@Date    :2026/04/07 0:57 
@Describe:
'''
"""
face_blur.py - 使用 YOLOv12-face 对视频中的人脸进行模糊处理
"""
import cv2
import argparse
from pathlib import Path
from ultralytics import YOLO


def blur_faces_in_video(
    input_path: str,
    output_path: str,
    model_path: str = "yolov12n-face.pt",
    conf_threshold: float = 0.25,
    blur_kernel: int = 99,
    imgsz: int = 1280,
):
    # 加载模型
    model = YOLO(model_path)

    # 打开视频
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频: {input_path}")

    # 获取视频信息
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 创建输出
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"输入: {input_path}")
    print(f"分辨率: {width}x{height}, FPS: {fps}, 总帧数: {total_frames}")
    print(f"模型: {model_path}, 置信度阈值: {conf_threshold}")
    print(f"开始处理...")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLOv12-face 检测
        results = model.predict(
            frame,
            conf=conf_threshold,
            imgsz=imgsz,
            verbose=False,
            max_det=1000,
        )

        # 对每个检测到的人脸做高斯模糊
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    # 边界保护
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(width, x2)
                    y2 = min(height, y2)

                    # 提取人脸区域并模糊
                    face_region = frame[y1:y2, x1:x2]
                    if face_region.size > 0:
                        # 确保 kernel 是奇数
                        k = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
                        blurred = cv2.GaussianBlur(face_region, (k, k), 30)
                        frame[y1:y2, x1:x2] = blurred

        out.write(frame)
        frame_idx += 1

        if frame_idx % 100 == 0:
            print(f"  进度: {frame_idx}/{total_frames} ({frame_idx*100//total_frames}%)")

    cap.release()
    out.release()
    print(f"完成! 输出: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv12-face 视频人脸模糊")
    parser.add_argument("input", help="输入视频路径")
    parser.add_argument("-o", "--output", help="输出视频路径", default=None)
    parser.add_argument("-m", "--model", default="yolov12n-face.onnx", help="模型路径")
    parser.add_argument("-c", "--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("-b", "--blur", type=int, default=99, help="模糊核大小")
    parser.add_argument("--imgsz", type=int, default=1280, help="推理图片尺寸")
    args = parser.parse_args()

    if args.output is None:
        p = Path(args.input)
        args.output = str(p.parent / f"{p.stem}_blurred{p.suffix}")

    blur_faces_in_video(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        conf_threshold=args.conf,
        blur_kernel=args.blur,
        imgsz=args.imgsz,
    )