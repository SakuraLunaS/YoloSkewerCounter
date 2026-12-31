"""GPU 环境自检。未安装 PyTorch 时优雅降级为 CPU，不影响计数功能。"""

import platform


def collect_env_info():
    """返回多行环境信息文本，供对话框显示与复制。"""
    lines = [f"Python 版本: {platform.python_version()} ({platform.architecture()[0]})"]
    try:
        import torch
    except Exception:
        lines.append("未安装 PyTorch，当前为 CPU 模式")
        return "\n".join(lines)

    lines.append(f"torch 版本: {torch.__version__}")
    lines.append(f"torch.version.cuda: {torch.version.cuda}")
    try:
        available = torch.cuda.is_available()
    except Exception as exc:
        lines.append(f"cuda.is_available() 查询失败: {exc}")
        return "\n".join(lines)

    lines.append(f"cuda.is_available(): {available}")
    if available:
        try:
            idx = torch.cuda.current_device()
            name = torch.cuda.get_device_name(idx)
            major, minor = torch.cuda.get_device_capability(idx)
            memory_gb = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
            lines.append(f"设备名称: {name}")
            lines.append(f"compute capability: sm_{major}{minor}")
            lines.append(f"显存: {memory_gb:.1f} GB")
        except Exception as exc:
            lines.append(f"读取设备信息失败: {exc}")
    else:
        lines.append("CUDA 不可用：请确认显卡驱动与 cu128 版 PyTorch 已正确安装")
    try:
        import ultralytics
        lines.append(f"ultralytics 版本: {getattr(ultralytics, '__version__', '未知')}")
    except Exception:
        lines.append("ultralytics 未安装（YOLO 分割不可用，传统方法不受影响）")
    return "\n".join(lines)


def get_backend_name():
    """状态栏用的后端名称；导入 torch 可能较慢，调用方应放到后台线程。"""
    try:
        import torch
    except Exception:
        return "CPU"
    try:
        if torch.cuda.is_available():
            return f"CUDA: {torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    return "CPU"


if __name__ == "__main__":
    print(collect_env_info())
