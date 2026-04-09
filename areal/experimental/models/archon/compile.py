import functools
from typing import Protocol

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh

from areal.utils import logging


@functools.cache
def _get_logger() -> logging.Logger:
    """Get rank-aware logger for this module."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    return logging.getLogger(f"[Archon Compile Rank {rank}]")


class Compilable(Protocol):
    """Protocol for models that can be compiled with apply_compile."""

    layers: nn.ModuleDict


def setup_async_tp(tp_mesh: DeviceMesh) -> None:
    """Enable intra-layer async TP via torch.compile micro-pipelining.

    Sets up symmetric memory for the TP group and enables the Inductor
    pass that decomposes all-gather + matmul into chunked pipelined ops.

    Requires NVSwitch for optimal performance (intra-node only).
    Must be called BEFORE apply_compile.

    Args:
        tp_mesh: The TP DeviceMesh.
    """
    import torch._inductor.config as inductor_config
    from torch.distributed._symmetric_memory import enable_symm_mem_for_group

    tp_group = tp_mesh.get_group()
    enable_symm_mem_for_group(tp_group.group_name)
    inductor_config._micro_pipeline_tp = True

    _get_logger().info("Enabled async TP micro-pipelining for torch.compile")


def apply_compile(model: Compilable) -> None:
    """Apply torch.compile to each TransformerBlock.

    Compiling per-block is more efficient than whole model due to:
    1. Repeated structure allows compilation reuse
    2. Avoids graph breaks from embedding/output layers

    Must be called AFTER TP and AC, BEFORE FSDP.

    Args:
        model: The model to compile. Must have a `layers` attribute (ModuleDict).
    """
    for name, block in model.layers.items():
        model.layers[name] = torch.compile(
            block,
            backend="inductor",
            fullgraph=True,
        )

    _get_logger().info(
        f"Compiled {len(model.layers)} TransformerBlocks with torch.compile"
    )
