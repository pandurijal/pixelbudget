"""Optional ONNX export of small models (one per strategy and budget, seed 0)."""
from __future__ import annotations

from pathlib import Path

import torch

from .models import MLP, MaskedMLP


def export_onnx(models: dict[tuple[str, float], tuple[MLP, torch.Tensor]], out_dir: Path) -> int:
    """Write one .onnx per (strategy, budget); the mask is baked in. Returns total size in bytes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for (strategy, budget), (mlp, mask) in sorted(models.items()):
        wrapped = MaskedMLP(mlp, mask).eval()
        path = out_dir / f"{strategy}_{budget:g}.onnx"
        torch.onnx.export(
            wrapped, torch.zeros(1, mask.numel()), str(path),
            input_names=["pixels"], output_names=["logits"],
            dynamic_axes={"pixels": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17, dynamo=False,
        )
        total += path.stat().st_size
    return total
