from __future__ import annotations
from dataclasses import dataclass
from typing import Any
@dataclass
class InferenceResult:
    label: str
    score: float
    extra: dict[str, Any]
def run_inference(feature: str, file_bytes: bytes, filename: str) -> InferenceResult:
    # TODO: 替换为你的模型推理逻辑
    # - feature: "feature1" / "feature2" / "feature3"
    # - file_bytes: 上传文件的原始字节
    # - filename: 原始文件名（可用于判断图片/视频/后缀）
    size_kb = round(len(file_bytes) / 1024, 2)
    return InferenceResult(
        label=f"{feature}:demo_result",
        score=0.99,
        extra={"filename": filename, "size_kb": size_kb},
    )