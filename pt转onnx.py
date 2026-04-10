# -*- coding: UTF-8 -*-
'''
@Project :AI-centre
@Author  :风吹落叶
@Contack :Waitkey1@outlook.com
@Version :V2.0
@Date    :2026/04/07
@Describe: PT → ONNX 转换工具，imgsz 自动从模型读取，--imgsz 仅作覆盖用
'''
"""
使用方法:
    python pt转onnx.py --model best.pt                  # imgsz 自动读取
    python pt转onnx.py --model best.pt --imgsz 1280     # 手动覆盖
    python pt转onnx.py --model best.pt --half --simplify
    python pt转onnx.py --model best.pt --dynamic
"""

import argparse
from pathlib import Path


# ================================================================
# 自动读取 PT 模型的 imgsz
# ================================================================

def _detect_imgsz_from_pt(model_path: str) -> int | None:
    """
    尝试从 ultralytics YOLO 模型读取训练时的 imgsz。
    读取失败返回 None（调用方再决定用默认值）。
    """
    try:
        from ultralytics import YOLO
        m = YOLO(str(model_path))

        # ultralytics ≥8.x：模型 args 里有 imgsz
        args = getattr(m, "overrides", {}) or {}
        if "imgsz" in args:
            v = args["imgsz"]
            sz = v[0] if isinstance(v, (list, tuple)) else int(v)
            print(f"[auto] 从模型 overrides 读取 imgsz = {sz}")
            return sz

        # 备用：从 model.model.args 读取
        inner_args = getattr(getattr(m, "model", None), "args", None)
        if inner_args and "imgsz" in inner_args:
            v  = inner_args["imgsz"]
            sz = v[0] if isinstance(v, (list, tuple)) else int(v)
            print(f"[auto] 从 model.args 读取 imgsz = {sz}")
            return sz

    except Exception as e:
        print(f"[auto] 读取 imgsz 失败: {e}")

    return None


# ================================================================
# YOLOv8 / ultralytics 导出
# ================================================================

def _export_yolov8(model_path: Path, imgsz: int, half: bool,
                   simplify: bool, opset: int, dynamic: bool) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    print(f"[YOLOv8] 导出 ONNX，imgsz={imgsz}  half={half}  simplify={simplify}  dynamic={dynamic}")
    model.export(
        format="onnx",
        imgsz=imgsz,
        half=half,
        simplify=simplify,
        opset=opset,
        dynamic=dynamic,
    )
    return model_path.with_suffix(".onnx")


# ================================================================
# YOLOv5 / torch.onnx 导出
# ================================================================

def _export_yolov5(model_path: Path, imgsz: int, half: bool,
                   simplify: bool, opset: int, dynamic: bool) -> Path:
    import torch

    model = torch.hub.load(
        "ultralytics/yolov5", "custom",
        path=str(model_path), force_reload=False
    )
    model.eval()
    if half:
        model.half()

    dtype       = torch.float16 if half else torch.float32
    dummy_input = torch.zeros(1, 3, imgsz, imgsz, dtype=dtype).to(next(model.parameters()).device)
    onnx_path   = model_path.with_suffix(".onnx")

    dynamic_axes = None
    if dynamic:
        dynamic_axes = {
            "images": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch"},
        }

    print(f"[YOLOv5] 导出 ONNX，imgsz={imgsz}  opset={opset}  dynamic={dynamic}")
    torch.onnx.export(
        model.model,
        dummy_input,
        str(onnx_path),
        opset_version=opset,
        input_names=["images"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
    )
    return onnx_path


# ================================================================
# onnxsim 简化（可选后处理）
# ================================================================

def _simplify_onnx(onnx_path: Path, imgsz: int):
    try:
        import onnx
        import onnxsim

        print("正在使用 onnxsim 简化模型 ...")
        m_onnx, check = onnxsim.simplify(
            onnx.load(str(onnx_path)),
            input_shapes={"images": [1, 3, imgsz, imgsz]},
        )
        assert check, "onnxsim 验证失败"
        onnx.save(m_onnx, str(onnx_path))
        print("简化完成")
    except ImportError:
        print("未安装 onnxsim，跳过简化 (pip install onnxsim)")
    except Exception as e:
        print(f"简化失败（非致命）: {e}")


# ================================================================
# 主逻辑
# ================================================================

def export_onnx(model_path: str, imgsz_override: int | None,
                half: bool, simplify: bool, opset: int, dynamic: bool):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    # ---- 决定 imgsz ----
    if imgsz_override is not None:
        imgsz = imgsz_override
        print(f"[imgsz] 使用命令行指定值: {imgsz}")
    else:
        imgsz = _detect_imgsz_from_pt(str(model_path))
        if imgsz is None:
            imgsz = 640
            print(f"[imgsz] 自动读取失败，使用默认值: {imgsz}")

    # ---- 尝试 YOLOv8 ----
    try:
        onnx_path = _export_yolov8(model_path, imgsz, half, simplify, opset, dynamic)
        print(f"导出成功: {onnx_path}")
        return
    except Exception as e:
        print(f"YOLOv8 导出失败 ({e})，尝试 YOLOv5 方式 ...")

    # ---- 回退 YOLOv5 ----
    onnx_path = _export_yolov5(model_path, imgsz, half, simplify, opset, dynamic)

    if simplify:
        _simplify_onnx(onnx_path, imgsz)

    print(f"导出成功: {onnx_path}")


def main():
    parser = argparse.ArgumentParser(description="YOLOv5/v8 PT → ONNX 转换工具（imgsz 自动读取）")
    parser.add_argument("--model",   type=str, required=True,
                        help="输入 .pt 模型路径")
    parser.add_argument("--imgsz",   type=int, default=None,
                        help="输入尺寸（不填则自动从模型读取）")
    parser.add_argument("--half",    action="store_true", help="FP16 半精度")
    parser.add_argument("--simplify",action="store_true", help="onnxsim 简化")
    parser.add_argument("--opset",   type=int, default=17,  help="ONNX opset（默认 17）")
    parser.add_argument("--dynamic", action="store_true",   help="动态 batch/尺寸")
    args = parser.parse_args()

    export_onnx(args.model, args.imgsz, args.half, args.simplify, args.opset, args.dynamic)


if __name__ == "__main__":
    main()
