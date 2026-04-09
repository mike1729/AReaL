"""Benchmark and correctness test for async TP in Archon Engine.

Runs both baseline and async TP back-to-back in a single launch, then
compares numerics and reports timing.

Usage:
    # Correctness check with small model (fast):
    torchrun --nproc_per_node=2 tests/experimental/archon/torchrun/bench_async_tp.py \
        --tp_size=2

    # Performance benchmark with larger model:
    torchrun --nproc_per_node=2 tests/experimental/archon/torchrun/bench_async_tp.py \
        --tp_size=2 --model_path=Qwen/Qwen3-8B --seq_len=1024 --iters=30

    # Skip correctness, only benchmark one mode:
    torchrun --nproc_per_node=4 tests/experimental/archon/torchrun/bench_async_tp.py \
        --tp_size=4 --model_path=Qwen/Qwen3-8B --only=async
"""

import argparse
import os
import time
from typing import Any

import torch
import torch.distributed as dist

from tests.utils import get_model_path

from areal.api import FinetuneSpec, ParallelStrategy
from areal.api.cli_args import (
    ArchonEngineConfig,
    MicroBatchSpec,
    TrainEngineConfig,
)
from areal.experimental.engine.archon_engine import ArchonEngine
from areal.infra.platforms import current_platform
from areal.utils.data import tensor_container_to

DEFAULT_MODEL = get_model_path(
    "/storage/openpsi/models/Qwen__Qwen3-0.6B/",
    "Qwen/Qwen3-0.6B",
)


def setup_distributed():
    if dist.is_initialized():
        return
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://{os.environ.get('MASTER_ADDR', 'localhost')}"
        f":{os.environ.get('MASTER_PORT', '29500')}",
        world_size=int(os.environ.get("WORLD_SIZE", "1")),
        rank=int(os.environ.get("RANK", "0")),
    )
    current_platform.set_device(int(os.environ.get("RANK", "0")))


def log(rank: int, msg: str):
    if rank == 0:
        print(msg)


def mock_input(device: torch.device, batch_size: int, seq_len: int) -> dict[str, Any]:
    input_ids = torch.randint(100, 50000, (batch_size, seq_len), device=device)
    attn_mask = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
    return {"input_ids": input_ids, "attention_mask": attn_mask}


def make_engine(model_path: str, tp_size: int, enable_async_tp: bool) -> ArchonEngine:
    archon_config = ArchonEngineConfig(
        enable_compile=True,
        enable_async_tp=enable_async_tp,
    )
    config = TrainEngineConfig(
        backend=f"archon:t{tp_size}",
        experiment_name="bench_async_tp",
        trial_name="test",
        path=model_path,
        mb_spec=MicroBatchSpec(n_mbs=1),
        optimizer=None,
        archon=archon_config,
    )

    engine = ArchonEngine(config)
    world_size = dist.get_world_size()
    dp_size = world_size // tp_size
    engine.create_process_group(
        parallel_strategy=ParallelStrategy(
            data_parallel_size=dp_size,
            tensor_parallel_size=tp_size,
        )
    )
    engine.initialize(
        addr=None,
        ft_spec=FinetuneSpec(
            total_train_epochs=1, dataset_size=128, train_batch_size=8
        ),
    )
    return engine


def run_forward(engine: ArchonEngine, data: dict) -> torch.Tensor:
    engine.eval()
    return engine.forward_batch(
        input_=data,
        aggregate_fn=lambda xs: torch.cat(xs, dim=0),
    )


def benchmark(engine: ArchonEngine, data: dict, warmup: int, iters: int) -> list[float]:
    rank = dist.get_rank()
    engine.eval()

    for _ in range(warmup):
        run_forward(engine, data)
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        run_forward(engine, data)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    times_ms = [t * 1000 for t in times]
    avg = sum(times_ms) / len(times_ms)
    std = (sum((t - avg) ** 2 for t in times_ms) / len(times_ms)) ** 0.5

    if rank == 0:
        print(
            f"  Avg: {avg:.2f} ms | Std: {std:.2f} ms | "
            f"Min: {min(times_ms):.2f} ms | Max: {max(times_ms):.2f} ms"
        )

    return times_ms


def check_correctness(
    engine_baseline: ArchonEngine,
    engine_async: ArchonEngine,
    data: dict,
    rank: int,
):
    log(rank, "\n--- Correctness Check ---")
    out_baseline = run_forward(engine_baseline, data)
    out_async = run_forward(engine_async, data)

    if out_baseline.shape != out_async.shape:
        log(rank, f"FAIL: shape mismatch {out_baseline.shape} vs {out_async.shape}")
        return

    diff = torch.abs(out_baseline - out_async)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    # torch.compile can change numerics slightly due to op fusion
    atol = 1e-2
    if max_diff < atol:
        log(rank, f"PASS: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")
    else:
        log(
            rank,
            f"WARN: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f} "
            f"(atol={atol}). Compile-induced numerical differences are expected "
            f"but verify they are small.",
        )


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark and correctness test for async TP"
    )
    parser.add_argument("--tp_size", type=int, default=2)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--only",
        type=str,
        choices=["baseline", "async", "both"],
        default="both",
        help="Run only baseline, only async, or both (default: both)",
    )
    args = parser.parse_args()

    setup_distributed()
    rank = dist.get_rank()
    model_path = args.model_path or DEFAULT_MODEL

    log(
        rank,
        f"Config: tp={args.tp_size}, model={model_path}, "
        f"batch={args.batch_size}, seq_len={args.seq_len}, "
        f"warmup={args.warmup}, iters={args.iters}, mode={args.only}",
    )

    # Broadcast identical input
    if rank == 0:
        data = mock_input(torch.device("cuda:0"), args.batch_size, args.seq_len)
        data_list = [data]
    else:
        data_list = [None]
    dist.broadcast_object_list(data_list, src=0)
    data = tensor_container_to(data_list[0], torch.device(f"cuda:{rank}"))

    run_baseline = args.only in ("baseline", "both")
    run_async = args.only in ("async", "both")

    baseline_times = None
    async_times = None

    # --- Baseline ---
    if run_baseline:
        log(rank, f"\n{'=' * 60}")
        log(rank, f"  BASELINE (tp={args.tp_size}, async_tp=False)")
        log(rank, f"{'=' * 60}")
        engine_baseline = make_engine(model_path, args.tp_size, enable_async_tp=False)
        baseline_times = benchmark(engine_baseline, data, args.warmup, args.iters)
    else:
        engine_baseline = None

    # --- Async TP ---
    if run_async:
        log(rank, f"\n{'=' * 60}")
        log(rank, f"  ASYNC TP (tp={args.tp_size}, async_tp=True)")
        log(rank, f"{'=' * 60}")
        engine_async = make_engine(model_path, args.tp_size, enable_async_tp=True)
        async_times = benchmark(engine_async, data, args.warmup, args.iters)
    else:
        engine_async = None

    # --- Correctness ---
    if engine_baseline is not None and engine_async is not None:
        check_correctness(engine_baseline, engine_async, data, rank)

    # --- Summary ---
    if baseline_times is not None and async_times is not None:
        baseline_avg = sum(baseline_times) / len(baseline_times)
        async_avg = sum(async_times) / len(async_times)
        speedup = (baseline_avg - async_avg) / baseline_avg * 100

        log(rank, f"\n{'=' * 60}")
        log(rank, "  SUMMARY")
        log(rank, f"{'=' * 60}")
        log(rank, f"  Baseline:  {baseline_avg:.2f} ms")
        log(rank, f"  Async TP:  {async_avg:.2f} ms")
        log(rank, f"  Speedup:   {speedup:+.1f}%")
        log(rank, f"{'=' * 60}")

    # Cleanup
    if engine_baseline is not None:
        engine_baseline.destroy()
    if engine_async is not None:
        engine_async.destroy()

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
