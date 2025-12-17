################################################################################
#
# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
################################################################################
"""
Fine-grained profiler for MegaTritonKernel with different scheduling strategies.

This script profiles the mega-kernel execution with detailed breakdown of:
- Schedule overhead (task dispatch, work queue management)
- Communication time (allreduce, barrier synchronization)
- Synchronization time (scoreboard wait dependencies)
- Compute time (GEMM, attention, activation)

Supports comparison of different scheduling strategies:
- round_robin: Round-robin task assignment to SMs
- zig_zag: Zig-zag pattern for better load balancing
- dynamic: Runtime dynamic scheduling

Usage:
    torchrun --nproc_per_node=8 profile_qwen3.py --model Qwen/Qwen3-32B --scheduler round_robin
    torchrun --nproc_per_node=8 profile_qwen3.py --model Qwen/Qwen3-32B --compare_all
"""
import argparse
import os
import torch
import triton
from functools import partial
from triton_dist.kernels.allreduce import get_allreduce_methods
from triton_dist.mega_triton_kernel import ModelBuilder
from triton_dist.mega_triton_kernel.models import DenseModel
from triton_dist.profiler_utils import perf_func
from triton_dist.models import ModelConfig
from triton_dist.tools.profiler import parse_to_tracks
from triton_dist.utils import (
    initialize_distributed,
    finalize_distributed,
    nvshmem_barrier_all_on_stream,
    dist_print,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-grained profiler for MegaTritonKernel")
    parser.add_argument("--model", default="Qwen/Qwen3-32B", type=str, help="HuggingFace model name")
    parser.add_argument("--dtype", default="bfloat16", type=str, help="data type")
    parser.add_argument("--seq_len", default=128, type=int, help="sequence length")
    parser.add_argument("--warmup", default=10, type=int, help="warmup iterations")
    parser.add_argument("--iters", default=20, type=int, help="perf iterations")
    parser.add_argument("--scheduler", type=str, default="round_robin",
                        choices=["round_robin", "zig_zag", "dynamic"],
                        help="Scheduling strategy for MegaTritonKernel")
    parser.add_argument("--compare_all", action="store_true",
                        help="Compare all scheduling strategies")
    parser.add_argument("--mega_allreduce_method", type=str, default="auto",
                        choices=["auto", "one_shot_multimem", "two_shot_multimem", "two_shot", "one_shot"],
                        help="Allreduce method for MegaTritonKernel")
    parser.add_argument("--dump_trace", action="store_true",
                        help="Dump Perfetto trace files")
    parser.add_argument("--profile_dir", type=str, default="./prof",
                        help="Directory to save profiling traces")

    return parser.parse_args()


DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


class ProfilerAnalyzer:
    """Analyzer for fine-grained profiling of mega-kernel execution."""

    # Task type categories for grouping
    COMPUTE_TASKS = ["gemm", "linear", "mlp_fc1", "mlp_fc2", "qkv_proj", "o_proj",
                     "attn_split", "attn_combine", "flash_attn", "qkv_pack_flash_attn"]
    ACTIVATION_TASKS = ["silu_mul_up", "rms_norm", "add"]
    COMM_TASKS = ["allreduce", "allreduce_two_shot", "barrier_all_intra_node"]
    SYNC_TASKS = ["scoreboard_wait_deps"]
    SCHEDULE_TASKS = ["task_fetch", "scoreboard_release"]
    NORM_ROPE_TASKS = ["qk_norm_rope_update_kvcache", "qkv_pack_qk_norm_rope_split_v"]

    def __init__(self, profile_buf, task_types_to_str, num_sms, rank=0):
        self.profile_buf = profile_buf
        self.task_types_to_str = task_types_to_str
        self.str_to_task_types = {v: k for k, v in task_types_to_str.items()}
        self.num_sms = num_sms
        self.rank = rank

    def analyze(self):
        """Analyze profiling data and return detailed metrics."""
        block_idx_to_tracks = parse_to_tracks(self.profile_buf)

        metrics = {
            "compute_time_ns": 0,
            "activation_time_ns": 0,
            "comm_time_ns": 0,
            "sync_time_ns": 0,
            "schedule_time_ns": 0,
            "norm_rope_time_ns": 0,
            "other_time_ns": 0,
            "total_time_ns": 0,
            "e2e_time_ns": 0,
            "sm_activity": 0.0,
            "task_breakdown": {},
        }

        total_active_time = 0
        max_block_time = 0

        for sm_id in range(self.num_sms):
            if sm_id not in block_idx_to_tracks:
                continue

            tracks_list = block_idx_to_tracks[sm_id]
            block_time = 0

            for track in tracks_list:
                task_name = self.task_types_to_str.get(track.task_type, f"unknown_{track.task_type}")
                duration = track.duration

                # Track per-task breakdown
                if task_name not in metrics["task_breakdown"]:
                    metrics["task_breakdown"][task_name] = 0
                metrics["task_breakdown"][task_name] += duration

                # Categorize time
                if task_name in self.SYNC_TASKS:
                    metrics["sync_time_ns"] += duration
                elif task_name in self.SCHEDULE_TASKS:
                    metrics["schedule_time_ns"] += duration
                elif task_name in self.COMM_TASKS:
                    metrics["comm_time_ns"] += duration
                    total_active_time += duration
                elif any(task_name.startswith(t) or t in task_name for t in self.COMPUTE_TASKS):
                    metrics["compute_time_ns"] += duration
                    total_active_time += duration
                elif any(task_name.startswith(t) or t in task_name for t in self.ACTIVATION_TASKS):
                    metrics["activation_time_ns"] += duration
                    total_active_time += duration
                elif any(task_name.startswith(t) or t in task_name for t in self.NORM_ROPE_TASKS):
                    metrics["norm_rope_time_ns"] += duration
                    total_active_time += duration
                else:
                    metrics["other_time_ns"] += duration
                    total_active_time += duration

                block_time += duration

            max_block_time = max(max_block_time, block_time)

        metrics["e2e_time_ns"] = max_block_time
        metrics["total_time_ns"] = total_active_time + metrics["sync_time_ns"]
        if max_block_time > 0:
            metrics["sm_activity"] = total_active_time / (max_block_time * self.num_sms)

        return metrics

    def print_report(self, metrics, scheduler_name):
        """Print a formatted profiling report."""
        e2e_ms = metrics["e2e_time_ns"] / 1e6
        compute_ms = metrics["compute_time_ns"] / 1e6 / self.num_sms
        activation_ms = metrics["activation_time_ns"] / 1e6 / self.num_sms
        comm_ms = metrics["comm_time_ns"] / 1e6 / self.num_sms
        sync_ms = metrics["sync_time_ns"] / 1e6 / self.num_sms
        schedule_ms = metrics["schedule_time_ns"] / 1e6 / self.num_sms
        norm_rope_ms = metrics["norm_rope_time_ns"] / 1e6 / self.num_sms
        other_ms = metrics["other_time_ns"] / 1e6 / self.num_sms

        print(f"\n{'='*70}")
        print(f"Profiling Report - Scheduler: {scheduler_name} (Rank {self.rank})")
        print(f"{'='*70}")
        print(f"End-to-End Time:      {e2e_ms:>10.3f} ms")
        print(f"SM Activity:          {metrics['sm_activity']*100:>10.2f} %")
        print(f"\nAverage Time per SM (ms):")
        print(f"  Compute (GEMM):     {compute_ms:>10.3f} ms")
        print(f"  Activation:         {activation_ms:>10.3f} ms")
        print(f"  Norm/RoPE:          {norm_rope_ms:>10.3f} ms")
        print(f"  Communication:      {comm_ms:>10.3f} ms")
        print(f"  Schedule (fetch):   {schedule_ms:>10.3f} ms")
        print(f"  Synchronization:    {sync_ms:>10.3f} ms")
        print(f"  Other:              {other_ms:>10.3f} ms")

        # Calculate overhead breakdown
        total_overhead_ms = sync_ms + schedule_ms
        if total_overhead_ms > 0:
            print(f"\nOverhead Breakdown:")
            print(f"  Scoreboard Wait:    {sync_ms:>10.3f} ms ({sync_ms/total_overhead_ms*100:.1f}%)")
            print(f"  Task Fetch:         {schedule_ms:>10.3f} ms ({schedule_ms/total_overhead_ms*100:.1f}%)")

        print(f"\nDetailed Task Breakdown (total across all SMs, ms):")
        sorted_tasks = sorted(metrics["task_breakdown"].items(), key=lambda x: -x[1])
        for task_name, time_ns in sorted_tasks[:15]:  # Top 15 tasks
            print(f"  {task_name:30s}: {time_ns/1e6:>10.3f} ms")
        print(f"{'='*70}\n")


def run_profiled_benchmark(args, scheduler, rank, world_size, local_world_size, dtype, model_config):
    """Run a single profiled benchmark with the specified scheduler."""
    batch_size = 1
    seq_len = args.seq_len

    enable_runtime_scheduler = (scheduler == "dynamic")
    scheduling_strategy = "round_robin" if scheduler == "dynamic" else scheduler

    builder = ModelBuilder(
        rank=rank, world_size=world_size, local_world_size=local_world_size,
        allreduce_method=args.mega_allreduce_method,
        enable_profiling=True,
        enable_runtime_scheduler=enable_runtime_scheduler,
        scheduling_strategy=scheduling_strategy,
    )

    model = DenseModel(batch_size, model_config, builder, build_lm_head=True)
    model.kv_cache.inc_offset(seq_len)

    input_ids = torch.randint(0, 1000, (batch_size, 1), dtype=torch.long, device="cuda")

    # Warmup
    for _ in range(args.warmup):
        model.mega_forwrad(input_ids)
        nvshmem_barrier_all_on_stream(torch.cuda.current_stream())
    torch.cuda.synchronize()

    # Profiled run
    _, perf_time = perf_func(partial(model.mega_forwrad, input_ids), iters=args.iters, warmup_iters=0)
    nvshmem_barrier_all_on_stream(torch.cuda.current_stream())
    torch.cuda.synchronize()

    # Analyze profiling data
    analyzer = ProfilerAnalyzer(
        builder.profile_buf,
        builder.task_types_to_str,
        builder.device_prop.NUM_SMS,
        rank
    )
    metrics = analyzer.analyze()

    if rank == 0:
        analyzer.print_report(metrics, scheduler)
        print(f"Average Latency ({scheduler}): {perf_time:.3f} ms")

    # Dump trace if requested
    if args.dump_trace:
        os.environ["MEGA_KERNEL_PRODILER_DIR"] = args.profile_dir
        builder.dump_trace(trace_file_prefix=f"MEGA_KERNEL_{scheduler.upper()}")

    builder.finalize()
    torch.cuda.synchronize()

    return metrics, perf_time


def compare_schedulers(args, rank, world_size, local_world_size, dtype, model_config):
    """Compare all scheduling strategies."""
    schedulers = ["round_robin", "zig_zag", "dynamic"]
    results = {}

    for scheduler in schedulers:
        dist_print(f"\n{'#'*60}", need_sync=True, allowed_ranks=[0])
        dist_print(f"Testing scheduler: {scheduler}", need_sync=True, allowed_ranks=[0])
        dist_print(f"{'#'*60}", need_sync=True, allowed_ranks=[0])

        torch.distributed.barrier()

        metrics, perf_time = run_profiled_benchmark(
            args, scheduler, rank, world_size, local_world_size, dtype, model_config
        )
        results[scheduler] = {"metrics": metrics, "perf_time": perf_time, "num_sms": torch.cuda.get_device_properties("cuda").multi_processor_count}

        torch.distributed.barrier()

    # Print comparison summary
    if rank == 0:
        print(f"\n{'='*100}")
        print("SCHEDULING STRATEGY COMPARISON SUMMARY")
        print(f"{'='*100}")
        print(f"{'Scheduler':<15} {'Latency':<12} {'SM Act.':<10} {'Sync':<12} {'Schedule':<12} {'Comm':<12} {'Speedup':<10}")
        print(f"{'':15} {'(ms)':<12} {'(%)':<10} {'(ms/SM)':<12} {'(ms/SM)':<12} {'(ms/SM)':<12} {'':10}")
        print(f"{'-'*100}")

        baseline_time = results["round_robin"]["perf_time"]
        for scheduler, data in results.items():
            latency = data["perf_time"]
            sm_act = data["metrics"]["sm_activity"] * 100
            num_sms = data["num_sms"]
            sync_ms = data["metrics"]["sync_time_ns"] / 1e6 / num_sms
            schedule_ms = data["metrics"]["schedule_time_ns"] / 1e6 / num_sms
            comm_ms = data["metrics"]["comm_time_ns"] / 1e6 / num_sms
            speedup = baseline_time / latency if latency > 0 else 0

            print(f"{scheduler:<15} {latency:<12.3f} {sm_act:<10.2f} {sync_ms:<12.3f} {schedule_ms:<12.3f} {comm_ms:<12.3f} {speedup:.2f}x")

        print(f"{'='*100}\n")

    return results


if __name__ == "__main__":
    args = parse_args()
    TP_GROUP = initialize_distributed(seed=0)
    RANK = int(os.environ.get("RANK", 0))
    WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
    LOCAL_WORLD_SIZE = int(os.environ.get("LOCAL_WORLD_SIZE", 1))

    assert args.dtype == "bfloat16"

    def alloc_fn(size, alignment, stream):
        return torch.empty(size, device="cuda", dtype=torch.int8)

    triton.set_allocator(alloc_fn)

    dtype = DTYPE_MAP[args.dtype]
    model_config = ModelConfig(
        model_name=args.model, max_length=args.seq_len + 4, dtype=dtype,
        rank=RANK, world_size=WORLD_SIZE, local_only=False
    )

    if args.compare_all:
        compare_schedulers(args, RANK, WORLD_SIZE, LOCAL_WORLD_SIZE, dtype, model_config)
    else:
        run_profiled_benchmark(args, args.scheduler, RANK, WORLD_SIZE, LOCAL_WORLD_SIZE, dtype, model_config)

    torch.distributed.barrier()
    finalize_distributed()
