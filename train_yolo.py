"""阶段二：训练 YOLO 实例分割模型（单类 skewer）。

默认开启全角度旋转与翻转增广：ultralytics 默认 degrees=0（不旋转），
训练出的模型换个摆放角度就容易漏检；degrees=180 + fliplr/flipud 可修复。
"""

import argparse
import os
import shutil
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description="训练签子实例分割模型")
    parser.add_argument("--data", default=os.path.join(BASE_DIR, "dataset", "data.yaml"))
    parser.add_argument("--model", default="yolo11s-seg.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default="skewer")
    parser.add_argument("--degrees", type=float, default=180.0,
                        help="随机旋转角度范围（±度），0-180，默认 180=全角度")
    parser.add_argument("--fliplr", type=float, default=0.5, help="水平翻转概率 0-1")
    parser.add_argument("--flipud", type=float, default=0.5, help="垂直翻转概率 0-1")
    parser.add_argument("--scale", type=float, default=0.5, help="随机缩放幅度")
    parser.add_argument("--translate", type=float, default=0.1, help="随机平移幅度")
    parser.add_argument("--mosaic", type=float, default=1.0, help="马赛克增广概率 0-1")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except Exception:
        print("未安装 ultralytics：请先运行 install_yolo.bat", file=sys.stderr)
        return 1
    try:
        import torch
        device = 0 if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            print("警告：未检测到 CUDA，将用 CPU 训练，速度很慢。")
    except Exception:
        device = "cpu"

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=os.path.join(BASE_DIR, "runs"),
        name=args.name,
        exist_ok=True,
        degrees=args.degrees,
        fliplr=args.fliplr,
        flipud=args.flipud,
        scale=args.scale,
        translate=args.translate,
        mosaic=args.mosaic,
    )

    save_dir = str(getattr(model.trainer, "save_dir", ""))
    best = os.path.join(save_dir, "weights", "best.pt")
    if not os.path.exists(best):
        print("训练结束，但未找到 best.pt，请检查 runs 目录。")
        return 1
    target_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(target_dir, exist_ok=True)
    target = os.path.join(target_dir, "skewer_seg.pt")
    shutil.copy2(best, target)
    print(f"训练完成，best 权重已复制到：{target}")
    print("打开 main.py，散落计数 → 子方法选 YOLO分割 即可使用。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
