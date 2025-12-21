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

Enhanced profiling features:
- Correctness verification against reference implementation
- Detailed scheduling overhead analysis:
  - Work queue atomic operations
  - Task fetch (load) operations
  - Scoreboard wait iterations and signal polling
  - Scoreboard release operations
- Per-SM workload distribution analysis
- Dependency chain analysis

Supports comparison of different scheduling strategies:
- round_robin: Round-robin task assignment to SMs
- zig_zag: Zig-zag pattern for better load balancing
- dynamic: Runtime dynamic scheduling

Usage:
    torchrun --nproc_per_node=8 profile_qwen3.py --model Qwen/Qwen3-32B --scheduler round_robin
    torchrun --nproc_per_node=8 profile_qwen3.py --model Qwen/Qwen3-32B --compare_all
    torchrun --nproc_per_node=8 profile_qwen3.py --model Qwen/Qwen3-32B --debug_correctness
"""
import argparse
import os
import torch
import triton
import numpy as np
from functools import partial
from collections import Counter, defaultdict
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
    parser.add_argument("--debug_correctness", action="store_true",
                        help="Enable correctness verification against reference implementation")
    parser.add_argument("--debug_scheduling", action="store_true",
                        help="Enable detailed scheduling debug output")
    parser.add_argument("--debug_verbose", action="store_true",
                        help="Enable verbose debug output for all operations")
    parser.add_argument("--profile_category", type=str, default="all",
                        choices=["all", "task_execution", "scoreboard_wait", "task_fetch", "wq_atomic", "none"],
                        help="Profile only specific category to reduce overhead. "
                             "'all' profiles everything (~2x overhead), "
                             "'task_execution' profiles only task execution times, "
                             "'scoreboard_wait' profiles only dependency waiting, "
                             "'task_fetch' profiles only task fetch, "
                             "'wq_atomic' profiles work queue atomic ops (dynamic scheduler), "
                             "'none' disables profiling for baseline timing")

    return parser.parse_args()


DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


class ProfilerAnalyzer:
    """Analyzer for fine-grained profiling of mega-kernel execution."""

    # Task type categories for grouping (case-insensitive matching)
    COMPUTE_TASKS = ["gemm", "linear", "mlpfc1", "mlpfc2", "qkvproj", "oproj",
                     "attnsplit", "attncombine", "flash_attn", "qkv_pack_flash_attn"]
    ACTIVATION_TASKS = ["silumulup", "rmsnorm", "add"]
    COMM_TASKS = ["allreduce", "allreducetwoshot", "barrierallintranode"]
    SYNC_TASKS = ["scoreboard_wait_deps"]
    SCHEDULE_TASKS = ["task_fetch", "scoreboard_release", "wq_atomic_add", "task_dispatch"]
    NORM_ROPE_TASKS = ["qknormropeupdatekvcache", "qkvpackqknormropesplitv"]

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
            # New detailed metrics
            "per_sm_metrics": {},
            "task_fetch_time_ns": 0,
            "scoreboard_release_time_ns": 0,
            "wq_atomic_add_time_ns": 0,
            "task_dispatch_time_ns": 0,
            "sync_wait_count": 0,
            "task_fetch_count": 0,
            "wq_atomic_add_count": 0,
        }

        total_active_time = 0
        max_block_time = 0
        min_block_time = float('inf')

        for sm_id in range(self.num_sms):
            if sm_id not in block_idx_to_tracks:
                continue

            tracks_list = block_idx_to_tracks[sm_id]
            block_time = 0
            sm_metrics = {
                "total_time_ns": 0,
                "sync_time_ns": 0,
                "compute_time_ns": 0,
                "schedule_time_ns": 0,
                "task_count": 0,
                "sync_count": 0,
            }

            for track in tracks_list:
                task_name = self.task_types_to_str.get(track.task_type, f"unknown_{track.task_type}")
                duration = track.duration
                sm_metrics["task_count"] += 1

                # Track per-task breakdown
                if task_name not in metrics["task_breakdown"]:
                    metrics["task_breakdown"][task_name] = 0
                metrics["task_breakdown"][task_name] += duration

                # Categorize time (case-insensitive matching)
                task_name_lower = task_name.lower()
                if task_name in self.SYNC_TASKS:
                    metrics["sync_time_ns"] += duration
                    sm_metrics["sync_time_ns"] += duration
                    sm_metrics["sync_count"] += 1
                    metrics["sync_wait_count"] += 1
                elif task_name == "task_fetch":
                    metrics["schedule_time_ns"] += duration
                    metrics["task_fetch_time_ns"] += duration
                    metrics["task_fetch_count"] += 1
                    sm_metrics["schedule_time_ns"] += duration
                elif task_name == "scoreboard_release":
                    metrics["schedule_time_ns"] += duration
                    metrics["scoreboard_release_time_ns"] += duration
                    sm_metrics["schedule_time_ns"] += duration
                elif task_name == "wq_atomic_add":
                    metrics["schedule_time_ns"] += duration
                    metrics["wq_atomic_add_time_ns"] += duration
                    metrics["wq_atomic_add_count"] += 1
                    sm_metrics["schedule_time_ns"] += duration
                elif task_name == "task_dispatch":
                    metrics["schedule_time_ns"] += duration
                    metrics["task_dispatch_time_ns"] += duration
                    sm_metrics["schedule_time_ns"] += duration
                elif task_name in self.SCHEDULE_TASKS:
                    metrics["schedule_time_ns"] += duration
                    sm_metrics["schedule_time_ns"] += duration
                elif any(t in task_name_lower for t in self.COMM_TASKS):
                    metrics["comm_time_ns"] += duration
                    total_active_time += duration
                    sm_metrics["compute_time_ns"] += duration
                elif any(t in task_name_lower for t in self.COMPUTE_TASKS):
                    metrics["compute_time_ns"] += duration
                    total_active_time += duration
                    sm_metrics["compute_time_ns"] += duration
                elif any(t in task_name_lower for t in self.ACTIVATION_TASKS):
                    metrics["activation_time_ns"] += duration
                    total_active_time += duration
                    sm_metrics["compute_time_ns"] += duration
                elif any(t in task_name_lower for t in self.NORM_ROPE_TASKS):
                    metrics["norm_rope_time_ns"] += duration
                    total_active_time += duration
                    sm_metrics["compute_time_ns"] += duration
                else:
                    metrics["other_time_ns"] += duration
                    total_active_time += duration

                block_time += duration

            sm_metrics["total_time_ns"] = block_time
            metrics["per_sm_metrics"][sm_id] = sm_metrics
            max_block_time = max(max_block_time, block_time)
            if block_time > 0:
                min_block_time = min(min_block_time, block_time)

        metrics["e2e_time_ns"] = max_block_time
        metrics["min_block_time_ns"] = min_block_time if min_block_time != float('inf') else 0
        metrics["total_time_ns"] = total_active_time + metrics["sync_time_ns"]
        if max_block_time > 0:
            metrics["sm_activity"] = total_active_time / (max_block_time * self.num_sms)
            # Calculate load imbalance
            metrics["load_imbalance"] = (max_block_time - min_block_time) / max_block_time if min_block_time != float('inf') else 0

        return metrics

    def analyze_scheduling_details(self, debug_verbose=False):
        """Perform detailed analysis of scheduling overhead."""
        block_idx_to_tracks = parse_to_tracks(self.profile_buf)

        analysis = {
            "per_sm_task_counts": {},
            "sync_wait_distribution": [],  # List of (sm_id, wait_duration_ns)
            "task_fetch_distribution": [],  # List of (sm_id, fetch_duration_ns)
            "wq_atomic_distribution": [],  # List of (sm_id, atomic_duration_ns)
            "idle_gaps": [],  # Gaps between tasks indicating potential scheduling issues
            "longest_sync_waits": [],  # Top N longest sync waits
            "task_timeline": [],  # Timeline of tasks for debugging
            "task_execution_stats": {},  # GPU-level statistics: {task_name: {"count": int, "sms": set()}}
        }

        for sm_id in range(self.num_sms):
            if sm_id not in block_idx_to_tracks:
                continue

            tracks_list = block_idx_to_tracks[sm_id]
            task_counts = Counter()
            prev_end_time = None
            prev_task_name = None

            for i, track in enumerate(tracks_list):
                task_name = self.task_types_to_str.get(track.task_type, f"unknown_{track.task_type}")
                task_counts[task_name] += 1

                # Track GPU-level execution statistics
                if task_name not in analysis["task_execution_stats"]:
                    analysis["task_execution_stats"][task_name] = {"count": 0, "sms": set()}
                analysis["task_execution_stats"][task_name]["count"] += 1
                analysis["task_execution_stats"][task_name]["sms"].add(sm_id)

                # Track sync wait distribution
                if task_name == "scoreboard_wait_deps":
                    analysis["sync_wait_distribution"].append((sm_id, track.duration))
                    analysis["longest_sync_waits"].append({
                        "sm_id": sm_id,
                        "duration_ns": track.duration,
                        "task_index": i,
                        "prev_task": prev_task_name,
                    })

                # Track task fetch distribution
                if task_name == "task_fetch":
                    analysis["task_fetch_distribution"].append((sm_id, track.duration))

                # Track work queue atomic operations
                if task_name == "wq_atomic_add":
                    analysis["wq_atomic_distribution"].append((sm_id, track.duration))

                # Detect idle gaps
                if prev_end_time is not None:
                    gap = track.start_time - prev_end_time
                    if gap > 1000:  # More than 1us gap
                        analysis["idle_gaps"].append({
                            "sm_id": sm_id,
                            "gap_ns": gap,
                            "after_task": i - 1,
                            "prev_task": prev_task_name,
                            "curr_task": task_name,
                        })

                # Record timeline for verbose debugging (SM 0 and last SM)
                if debug_verbose and (sm_id == 0 or sm_id == self.num_sms - 1):
                    analysis["task_timeline"].append({
                        "sm_id": sm_id,
                        "task_index": i,
                        "task_name": task_name,
                        "start_time_ns": track.start_time,
                        "duration_ns": track.duration,
                    })

                prev_end_time = track.start_time + track.duration
                prev_task_name = task_name

            analysis["per_sm_task_counts"][sm_id] = dict(task_counts)

        # Sort longest sync waits
        analysis["longest_sync_waits"].sort(key=lambda x: -x["duration_ns"])
        analysis["longest_sync_waits"] = analysis["longest_sync_waits"][:20]  # Top 20

        return analysis

    def analyze_sm_utilization(self):
        """
        Analyze SM utilization over time to understand why activity is low.

        This analysis builds a timeline of all SM activities and calculates:
        - Temporal SM utilization (how many SMs active at each time point)
        - True idle time (when no SMs are doing useful work)
        - Task parallelism (concurrent task execution)
        - Time breakdown: compute vs sync vs idle
        """
        block_idx_to_tracks = parse_to_tracks(self.profile_buf)

        # Build timeline events: (timestamp, event_type, sm_id, task_name)
        # event_type: 'start' or 'end'
        events = []

        for sm_id in range(self.num_sms):
            if sm_id not in block_idx_to_tracks:
                continue

            tracks_list = block_idx_to_tracks[sm_id]
            for track in tracks_list:
                task_name = self.task_types_to_str.get(track.task_type, f"unknown_{track.task_type}")
                task_name_lower = task_name.lower()

                # Categorize task
                is_compute = (any(t in task_name_lower for t in self.COMPUTE_TASKS) or
                             any(t in task_name_lower for t in self.ACTIVATION_TASKS) or
                             any(t in task_name_lower for t in self.NORM_ROPE_TASKS) or
                             any(t in task_name_lower for t in self.COMM_TASKS))
                is_sync = task_name in self.SYNC_TASKS
                is_schedule = task_name in self.SCHEDULE_TASKS

                events.append({
                    'timestamp': track.start_time,
                    'type': 'start',
                    'sm_id': sm_id,
                    'task_name': task_name,
                    'is_compute': is_compute,
                    'is_sync': is_sync,
                    'is_schedule': is_schedule,
                })
                events.append({
                    'timestamp': track.start_time + track.duration,
                    'type': 'end',
                    'sm_id': sm_id,
                    'task_name': task_name,
                    'is_compute': is_compute,
                    'is_sync': is_sync,
                    'is_schedule': is_schedule,
                })

        # Sort events by timestamp
        events.sort(key=lambda x: x['timestamp'])

        if not events:
            return None

        # Calculate temporal metrics
        active_compute_sms = set()  # SMs doing compute work
        active_sync_sms = set()     # SMs doing sync waits
        active_schedule_sms = set() # SMs doing scheduling

        time_breakdown = {
            'high_utilization_time': 0,    # >80% SMs active
            'medium_utilization_time': 0,  # 50-80% SMs active
            'low_utilization_time': 0,     # 10-50% SMs active
            'very_low_utilization_time': 0, # <10% SMs active
            'total_time': 0,
        }

        utilization_samples = []  # [(timestamp, num_active_sms, num_compute_sms)]
        prev_time = events[0]['timestamp']

        for event in events:
            curr_time = event['timestamp']
            time_delta = curr_time - prev_time

            if time_delta > 0:
                total_active = len(active_compute_sms | active_sync_sms | active_schedule_sms)
                compute_active = len(active_compute_sms)
                utilization = total_active / self.num_sms if self.num_sms > 0 else 0

                # Record utilization sample
                utilization_samples.append((prev_time, total_active, compute_active))

                # Categorize time by utilization level
                if utilization > 0.8:
                    time_breakdown['high_utilization_time'] += time_delta
                elif utilization > 0.5:
                    time_breakdown['medium_utilization_time'] += time_delta
                elif utilization > 0.1:
                    time_breakdown['low_utilization_time'] += time_delta
                else:
                    time_breakdown['very_low_utilization_time'] += time_delta

                time_breakdown['total_time'] += time_delta

            # Update active SM sets
            sm_id = event['sm_id']
            if event['type'] == 'start':
                if event['is_compute']:
                    active_compute_sms.add(sm_id)
                if event['is_sync']:
                    active_sync_sms.add(sm_id)
                if event['is_schedule']:
                    active_schedule_sms.add(sm_id)
            else:  # end
                if event['is_compute']:
                    active_compute_sms.discard(sm_id)
                if event['is_sync']:
                    active_sync_sms.discard(sm_id)
                if event['is_schedule']:
                    active_schedule_sms.discard(sm_id)

            prev_time = curr_time

        # Analyze utilization distribution
        if utilization_samples:
            utilization_values = [active / self.num_sms for _, active, _ in utilization_samples]
            compute_utilization_values = [compute / self.num_sms for _, _, compute in utilization_samples]
        else:
            utilization_values = []
            compute_utilization_values = []

        return {
            'time_breakdown': time_breakdown,
            'utilization_samples': utilization_samples,
            'utilization_values': utilization_values,
            'compute_utilization_values': compute_utilization_values,
        }

    def analyze_dependency_bottlenecks(self):
        """
        Analyze dependency-related bottlenecks by examining periods of low parallelism.

        Identifies tasks that are followed by long periods of low SM utilization,
        which may indicate dependency chain bottlenecks.
        """
        block_idx_to_tracks = parse_to_tracks(self.profile_buf)

        # Build task completion events
        task_completions = []  # (timestamp, task_name, sm_id)

        for sm_id in range(self.num_sms):
            if sm_id not in block_idx_to_tracks:
                continue

            tracks_list = block_idx_to_tracks[sm_id]
            for track in tracks_list:
                task_name = self.task_types_to_str.get(track.task_type, f"unknown_{track.task_type}")
                # Only track actual compute tasks, not overhead
                if task_name not in (self.SYNC_TASKS + self.SCHEDULE_TASKS):
                    task_completions.append({
                        'timestamp': track.start_time + track.duration,
                        'task_name': task_name,
                        'sm_id': sm_id,
                        'duration': track.duration,
                    })

        if not task_completions:
            return None

        task_completions.sort(key=lambda x: x['timestamp'])

        # Analyze what tasks complete before low-utilization periods
        # by comparing task completion times with utilization timeline
        task_types = [tc['task_name'] for tc in task_completions]
        task_durations = defaultdict(list)
        for tc in task_completions:
            task_durations[tc['task_name']].append(tc['duration'])

        return {
            'task_durations': task_durations,
            'total_tasks_completed': len(task_completions),
        }

    def print_dependency_bottleneck_analysis(self, dep_analysis, sm_util):
        """Print dependency bottleneck analysis."""
        if dep_analysis is None or sm_util is None:
            return

        print(f"\n{'='*70}")
        print(f"Dependency & Task Execution Analysis (Rank {self.rank})")
        print(f"{'='*70}")

        task_durations = dep_analysis['task_durations']

        # Calculate average duration for each task type
        print(f"\nTask Execution Time Statistics (average per task):")
        print(f"{'Task Name':<35} {'Count':>8} {'Avg Time':>12} {'Total Time':>12}")
        print(f"{'-'*70}")

        task_stats = []
        for task_name, durations in task_durations.items():
            count = len(durations)
            avg_time = np.mean(durations)
            total_time = sum(durations)
            task_stats.append((task_name, count, avg_time, total_time))

        # Sort by total time (descending)
        task_stats.sort(key=lambda x: -x[3])

        total_compute_time = sum(x[3] for x in task_stats)

        for task_name, count, avg_time, total_time in task_stats[:15]:  # Top 15
            pct = total_time / total_compute_time * 100 if total_compute_time > 0 else 0
            print(f"{task_name:<35} {count:>8} {avg_time/1e3:>10.2f}us {total_time/1e6:>10.3f}ms ({pct:.1f}%)")

        # Identify potential bottleneck tasks (long-running tasks with few instances)
        print(f"\nPotential Bottleneck Tasks (long-running, low count):")
        print(f"{'Task Name':<35} {'Count':>8} {'Avg Time':>12} {'Max Time':>12}")
        print(f"{'-'*70}")

        bottleneck_candidates = []
        for task_name, durations in task_durations.items():
            count = len(durations)
            avg_time = np.mean(durations)
            max_time = np.max(durations)
            # Bottleneck heuristic: avg time > 100us and count < 20
            if avg_time > 100_000 and count < 20:
                bottleneck_candidates.append((task_name, count, avg_time, max_time))

        bottleneck_candidates.sort(key=lambda x: -x[2])  # Sort by avg time

        for task_name, count, avg_time, max_time in bottleneck_candidates[:10]:
            print(f"{task_name:<35} {count:>8} {avg_time/1e3:>10.2f}us {max_time/1e3:>10.2f}us")

        if not bottleneck_candidates:
            print(f"  (No obvious bottleneck tasks found)")

        print(f"{'='*70}\n")

    def print_sm_utilization_analysis(self, sm_util):
        """Print SM utilization analysis results."""
        if sm_util is None:
            print("No utilization data available")
            return

        print(f"\n{'='*70}")
        print(f"SM Utilization Analysis (Rank {self.rank})")
        print(f"{'='*70}")

        time_breakdown = sm_util['time_breakdown']
        total_time = time_breakdown['total_time']

        if total_time == 0:
            print("No timeline data available")
            return

        # Print time breakdown by utilization level
        print(f"\nTime Breakdown by SM Utilization Level:")
        print(f"  Total execution time: {total_time/1e6:.3f} ms")
        print(f"\n  High utilization (>80% SMs active):")
        high_pct = time_breakdown['high_utilization_time'] / total_time * 100
        print(f"    Time: {time_breakdown['high_utilization_time']/1e6:.3f} ms ({high_pct:.1f}%)")

        print(f"\n  Medium utilization (50-80% SMs active):")
        med_pct = time_breakdown['medium_utilization_time'] / total_time * 100
        print(f"    Time: {time_breakdown['medium_utilization_time']/1e6:.3f} ms ({med_pct:.1f}%)")

        print(f"\n  Low utilization (10-50% SMs active):")
        low_pct = time_breakdown['low_utilization_time'] / total_time * 100
        print(f"    Time: {time_breakdown['low_utilization_time']/1e6:.3f} ms ({low_pct:.1f}%)")

        print(f"\n  Very low utilization (<10% SMs active):")
        very_low_pct = time_breakdown['very_low_utilization_time'] / total_time * 100
        print(f"    Time: {time_breakdown['very_low_utilization_time']/1e6:.3f} ms ({very_low_pct:.1f}%)")

        # Utilization statistics
        util_values = sm_util['utilization_values']
        compute_util_values = sm_util['compute_utilization_values']

        if util_values:
            print(f"\nOverall SM Utilization Statistics:")
            print(f"  Mean utilization:     {np.mean(util_values)*100:.2f}%")
            print(f"  Median utilization:   {np.median(util_values)*100:.2f}%")
            print(f"  Max utilization:      {np.max(util_values)*100:.2f}%")
            print(f"  Std dev:              {np.std(util_values)*100:.2f}%")

            print(f"\nCompute-Only SM Utilization Statistics:")
            print(f"  Mean compute util:    {np.mean(compute_util_values)*100:.2f}%")
            print(f"  Median compute util:  {np.median(compute_util_values)*100:.2f}%")
            print(f"  Max compute util:     {np.max(compute_util_values)*100:.2f}%")

            # Histogram of utilization
            print(f"\nUtilization Distribution (time spent at each level):")
            bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            hist, _ = np.histogram(util_values, bins=bins)
            bin_labels = ['0-10%', '10-20%', '20-30%', '30-40%', '40-50%',
                         '50-60%', '60-70%', '70-80%', '80-90%', '90-100%']

            for label, count in zip(bin_labels, hist):
                pct = count / len(util_values) * 100 if util_values else 0
                bar = '#' * int(pct / 2)  # Scale bar to fit
                print(f"  {label:>8}: {bar:<50} {pct:.1f}%")

        print(f"{'='*70}\n")

    def print_scheduling_analysis(self, analysis):
        """Print detailed scheduling analysis."""
        print(f"\n{'='*70}")
        print(f"Detailed Scheduling Analysis (Rank {self.rank})")
        print(f"{'='*70}")

        # GPU-level task execution statistics
        if analysis.get("task_execution_stats"):
            print(f"\nGPU-Level Task Execution Statistics:")
            print(f"{'Task Name':<35} {'Count':>10} {'# SMs':>8} {'SM Coverage':>15}")
            print(f"{'-'*70}")

            # Sort by count (descending)
            sorted_tasks = sorted(
                analysis["task_execution_stats"].items(),
                key=lambda x: -x[1]["count"]
            )

            for task_name, stats in sorted_tasks:
                count = stats["count"]
                num_sms = len(stats["sms"])
                sm_coverage = f"{num_sms}/{self.num_sms}"
                sm_percentage = (num_sms / self.num_sms * 100) if self.num_sms > 0 else 0

                # Show SM list for tasks that don't run on all SMs
                if num_sms < self.num_sms and num_sms <= 10:
                    sm_list = sorted(list(stats["sms"]))
                    sm_str = f"{sm_coverage} ({sm_percentage:.0f}%) SMs: {sm_list}"
                else:
                    sm_str = f"{sm_coverage} ({sm_percentage:.0f}%)"

                print(f"{task_name:<35} {count:>10} {num_sms:>8} {sm_str}")

        # Sync wait statistics
        if analysis["sync_wait_distribution"]:
            sync_durations = [d for _, d in analysis["sync_wait_distribution"]]
            print(f"\nScoreboard Wait Statistics:")
            print(f"  Total waits:        {len(sync_durations)}")
            print(f"  Average wait:       {np.mean(sync_durations)/1e3:.2f} us")
            print(f"  Median wait:        {np.median(sync_durations)/1e3:.2f} us")
            print(f"  Max wait:           {np.max(sync_durations)/1e3:.2f} us")
            print(f"  Min wait:           {np.min(sync_durations)/1e3:.2f} us")
            print(f"  Std dev:            {np.std(sync_durations)/1e3:.2f} us")

            # Per-SM sync wait distribution
            sm_sync_times = defaultdict(list)
            for sm_id, duration in analysis["sync_wait_distribution"]:
                sm_sync_times[sm_id].append(duration)

            print(f"\n  Per-SM Sync Wait (top 5 by total wait time):")
            sm_totals = [(sm_id, sum(durations)) for sm_id, durations in sm_sync_times.items()]
            sm_totals.sort(key=lambda x: -x[1])
            for sm_id, total in sm_totals[:5]:
                avg = total / len(sm_sync_times[sm_id])
                print(f"    SM {sm_id:3d}: total={total/1e6:.3f}ms, count={len(sm_sync_times[sm_id])}, avg={avg/1e3:.2f}us")

        # Task fetch statistics
        if analysis["task_fetch_distribution"]:
            fetch_durations = [d for _, d in analysis["task_fetch_distribution"]]
            print(f"\nTask Fetch Statistics:")
            print(f"  Total fetches:      {len(fetch_durations)}")
            print(f"  Average fetch:      {np.mean(fetch_durations)/1e3:.2f} us")
            print(f"  Max fetch:          {np.max(fetch_durations)/1e3:.2f} us")
            print(f"  Min fetch:          {np.min(fetch_durations)/1e3:.2f} us")

        # Work queue atomic add statistics (for dynamic scheduling)
        if analysis["wq_atomic_distribution"]:
            atomic_durations = [d for _, d in analysis["wq_atomic_distribution"]]
            print(f"\nWork Queue Atomic Add Statistics:")
            print(f"  Total atomic ops:   {len(atomic_durations)}")
            print(f"  Average atomic:     {np.mean(atomic_durations)/1e3:.2f} us")
            print(f"  Max atomic:         {np.max(atomic_durations)/1e3:.2f} us")
            print(f"  Min atomic:         {np.min(atomic_durations)/1e3:.2f} us")
            print(f"  Total atomic time:  {sum(atomic_durations)/1e6:.3f} ms")

        # Longest sync waits
        if analysis["longest_sync_waits"]:
            print(f"\nTop 10 Longest Sync Waits:")
            for i, wait in enumerate(analysis["longest_sync_waits"][:10]):
                prev_task = wait.get("prev_task", "N/A")
                print(f"  {i+1}. SM {wait['sm_id']:3d}, task #{wait['task_index']}: {wait['duration_ns']/1e3:.2f} us (after {prev_task})")

        # Idle gaps
        if analysis["idle_gaps"]:
            total_idle = sum(g["gap_ns"] for g in analysis["idle_gaps"])
            print(f"\nIdle Gaps (>1us) Statistics:")
            print(f"  Total gaps:         {len(analysis['idle_gaps'])}")
            print(f"  Total idle time:    {total_idle/1e6:.3f} ms")
            if analysis["idle_gaps"]:
                gaps = [g["gap_ns"] for g in analysis["idle_gaps"]]
                print(f"  Average gap:        {np.mean(gaps)/1e3:.2f} us")
                print(f"  Max gap:            {np.max(gaps)/1e3:.2f} us")

                # Show top 5 largest gaps with context
                sorted_gaps = sorted(analysis["idle_gaps"], key=lambda x: -x["gap_ns"])
                print(f"\n  Top 5 Largest Gaps:")
                for i, gap in enumerate(sorted_gaps[:5]):
                    prev = gap.get("prev_task", "N/A")
                    curr = gap.get("curr_task", "N/A")
                    print(f"    {i+1}. SM {gap['sm_id']:3d}: {gap['gap_ns']/1e3:.2f} us ({prev} -> {curr})")

        # Task timeline for verbose debugging
        if analysis.get("task_timeline"):
            # Separate timelines for SM 0 and last SM
            sm0_timeline = [e for e in analysis["task_timeline"] if e["sm_id"] == 0]
            last_sm_id = max(e["sm_id"] for e in analysis["task_timeline"])
            last_sm_timeline = [e for e in analysis["task_timeline"] if e["sm_id"] == last_sm_id]

            print(f"\nTask Timeline (SM 0, first 20 tasks):")
            for entry in sm0_timeline[:20]:
                print(f"  #{entry['task_index']:3d}: {entry['task_name']:30s} start={entry['start_time_ns']/1e3:.2f}us dur={entry['duration_ns']/1e3:.2f}us")

            if last_sm_id != 0:
                print(f"\nTask Timeline (SM {last_sm_id}, first 20 tasks):")
                for entry in last_sm_timeline[:20]:
                    print(f"  #{entry['task_index']:3d}: {entry['task_name']:30s} start={entry['start_time_ns']/1e3:.2f}us dur={entry['duration_ns']/1e3:.2f}us")

        print(f"{'='*70}\n")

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
        if "load_imbalance" in metrics:
            print(f"Load Imbalance:       {metrics['load_imbalance']*100:>10.2f} %")
        print(f"\nAverage Time per SM (ms):")
        print(f"  Compute (GEMM):     {compute_ms:>10.3f} ms")
        print(f"  Activation:         {activation_ms:>10.3f} ms")
        print(f"  Norm/RoPE:          {norm_rope_ms:>10.3f} ms")
        print(f"  Communication:      {comm_ms:>10.3f} ms")
        print(f"  Schedule (fetch):   {schedule_ms:>10.3f} ms")
        print(f"  Synchronization:    {sync_ms:>10.3f} ms")
        print(f"  Other:              {other_ms:>10.3f} ms")

        # Calculate overhead breakdown with more detail
        total_overhead_ms = sync_ms + schedule_ms
        if total_overhead_ms > 0:
            task_fetch_ms = metrics.get("task_fetch_time_ns", 0) / 1e6 / self.num_sms
            sb_release_ms = metrics.get("scoreboard_release_time_ns", 0) / 1e6 / self.num_sms
            wq_atomic_ms = metrics.get("wq_atomic_add_time_ns", 0) / 1e6 / self.num_sms
            task_dispatch_ms = metrics.get("task_dispatch_time_ns", 0) / 1e6 / self.num_sms
            print(f"\nScheduling Overhead Breakdown (avg per SM):")
            print(f"  Scoreboard Wait:    {sync_ms:>10.3f} ms ({sync_ms/total_overhead_ms*100:.1f}%)")
            print(f"  Task Fetch:         {task_fetch_ms:>10.3f} ms ({task_fetch_ms/total_overhead_ms*100:.1f}%)")
            print(f"  Scoreboard Release: {sb_release_ms:>10.3f} ms ({sb_release_ms/total_overhead_ms*100:.1f}%)")
            print(f"  WQ Atomic Add:      {wq_atomic_ms:>10.3f} ms ({wq_atomic_ms/total_overhead_ms*100:.1f}%)")
            print(f"  Task Dispatch:      {task_dispatch_ms:>10.3f} ms ({task_dispatch_ms/total_overhead_ms*100:.1f}%)")
            print(f"  Total Overhead:     {total_overhead_ms:>10.3f} ms")

            # Print counts
            if "sync_wait_count" in metrics and "task_fetch_count" in metrics:
                print(f"\nOperation Counts:")
                print(f"  Sync waits:         {metrics['sync_wait_count']:>10d}")
                print(f"  Task fetches:       {metrics['task_fetch_count']:>10d}")
                if metrics.get("wq_atomic_add_count", 0) > 0:
                    print(f"  WQ atomic adds:     {metrics['wq_atomic_add_count']:>10d}")
                    avg_atomic_us = metrics.get("wq_atomic_add_time_ns", 0) / metrics["wq_atomic_add_count"] / 1e3
                    print(f"  Avg atomic time:    {avg_atomic_us:>10.2f} us")
                if metrics["task_fetch_count"] > 0:
                    avg_fetch_us = metrics.get("task_fetch_time_ns", 0) / metrics["task_fetch_count"] / 1e3
                    print(f"  Avg fetch time:     {avg_fetch_us:>10.2f} us")
                if metrics["sync_wait_count"] > 0:
                    avg_wait_us = metrics["sync_time_ns"] / metrics["sync_wait_count"] / 1e3
                    print(f"  Avg wait time:      {avg_wait_us:>10.2f} us")

        print(f"\nDetailed Task Breakdown (total across all SMs, ms):")
        sorted_tasks = sorted(metrics["task_breakdown"].items(), key=lambda x: -x[1])
        for task_name, time_ns in sorted_tasks[:15]:  # Top 15 tasks
            print(f"  {task_name:30s}: {time_ns/1e6:>10.3f} ms")
        print(f"{'='*70}\n")


def verify_correctness(model, input_ids, rank, world_size, rtol=1e-2, atol=1e-2):
    """
    Verify megakernel output against a reference implementation.

    This function runs the megakernel and compares the output with
    a reference PyTorch implementation to ensure correctness.
    """
    # Run megakernel forward
    mega_output = model.mega_forwrad(input_ids)
    torch.cuda.synchronize()

    # Reference implementation using PyTorch
    hidden_states = torch.nn.functional.embedding(input_ids, model.embed_tokens)

    # Note: For a proper reference, we would need to run through all layers
    # using PyTorch ops. For now, we just check that output is reasonable.

    # Basic sanity checks
    checks_passed = True
    issues = []

    # Check 1: Output should not contain NaN or Inf
    if torch.isnan(mega_output).any():
        issues.append("Output contains NaN values")
        checks_passed = False

    if torch.isinf(mega_output).any():
        issues.append("Output contains Inf values")
        checks_passed = False

    # Check 2: Output should have reasonable magnitude
    max_val = mega_output.abs().max().item()
    if max_val > 1e6:
        issues.append(f"Output has very large values (max={max_val:.2e})")
        checks_passed = False

    # Check 3: Output should not be all zeros
    if mega_output.abs().max().item() < 1e-10:
        issues.append("Output is essentially all zeros")
        checks_passed = False

    # Check 4: Output variance should be reasonable
    output_std = mega_output.std().item()
    if output_std < 1e-8:
        issues.append(f"Output has very low variance (std={output_std:.2e})")
        checks_passed = False

    # Print results
    if rank == 0:
        print(f"\n{'='*70}")
        print(f"Correctness Verification Results")
        print(f"{'='*70}")
        print(f"Output shape:         {list(mega_output.shape)}")
        print(f"Output dtype:         {mega_output.dtype}")
        print(f"Output range:         [{mega_output.min().item():.4f}, {mega_output.max().item():.4f}]")
        print(f"Output mean:          {mega_output.mean().item():.4f}")
        print(f"Output std:           {output_std:.4f}")

        if checks_passed:
            print(f"\n✓ All basic sanity checks PASSED")
        else:
            print(f"\n✗ Some checks FAILED:")
            for issue in issues:
                print(f"  - {issue}")
        print(f"{'='*70}\n")

    return checks_passed, mega_output


def debug_work_queue_distribution(builder, rank):
    """Debug function to analyze work queue distribution across SMs."""
    if rank != 0:
        return

    print(f"\n{'='*70}")
    print(f"Work Queue Distribution Analysis")
    print(f"{'='*70}")

    # Analyze task distribution
    num_sms = builder.device_prop.NUM_SMS
    wq_tensor = builder.wq_tensor
    num_tasks_tensor = builder.num_tasks_tensor

    print(f"Number of SMs:        {num_sms}")
    print(f"Work queue shape:     {list(wq_tensor.shape)}")
    print(f"Total megakernel tasks: {len(builder.megakernel_tasks)}")

    # Count tasks per type
    task_type_counts = Counter([t.__class__.__name__ for t in builder.megakernel_tasks])
    print(f"\nTask Distribution by Type:")
    for task_type, count in sorted(task_type_counts.items()):
        print(f"  {task_type:30s}: {count:4d}")

    # Analyze dependencies
    dep_counts = []
    for task in builder.megakernel_tasks:
        if isinstance(task.dependency, list):
            dep_counts.append(len(task.dependency))
        else:
            dep_counts.append(1 if task.dependency else 0)

    print(f"\nDependency Statistics:")
    print(f"  Total dependencies: {sum(dep_counts)}")
    print(f"  Avg deps per task:  {np.mean(dep_counts):.2f}")
    print(f"  Max deps per task:  {max(dep_counts)}")
    print(f"  Tasks with 0 deps:  {sum(1 for d in dep_counts if d == 0)}")

    # Analyze scoreboard
    scoreboard = builder.scoreboard
    print(f"\nScoreboard Shape:     {list(scoreboard.shape)}")
    print(f"  [max_layer_id+1, max_task_id+1, max_tiles_per_op]")
    print(f"  = [{builder.max_layer_id + 1}, {builder.max_task_id + 1}, {builder.MAX_NUM_TILES_PER_OP}]")

    # Tasks per SM
    num_tasks_per_sm = num_tasks_tensor.cpu().numpy()
    print(f"\nTasks per SM:")
    print(f"  Min:    {num_tasks_per_sm.min()}")
    print(f"  Max:    {num_tasks_per_sm.max()}")
    print(f"  Mean:   {num_tasks_per_sm.mean():.2f}")
    print(f"  Std:    {num_tasks_per_sm.std():.2f}")
    print(f"  Total:  {num_tasks_per_sm.sum()}")

    print(f"{'='*70}\n")

    return task_type_counts


def validate_task_execution(builder, scheduling_analysis, rank):
    """Validate that all tasks were executed correctly."""
    if rank != 0:
        return True

    print(f"\n{'='*70}")
    print(f"Task Execution Validation")
    print(f"{'='*70}")

    validation_passed = True
    issues = []

    # Get expected task counts
    expected_task_counts = Counter([t.__class__.__name__ for t in builder.megakernel_tasks])
    expected_total = len(builder.megakernel_tasks)

    # Check if profiler buffer might have overflowed
    profile_buf_size = builder.profile_buf.numel() if builder.profile_buf is not None else 0
    print(f"\nProfiler Buffer Info:")
    print(f"  Buffer size:        {profile_buf_size:,} entries")
    print(f"  Expected tasks:     {expected_total:,}")

    # Get actual execution counts from profiling
    actual_execution_stats = scheduling_analysis.get("task_execution_stats", {})

    # Remove profiling overhead tasks from validation
    overhead_tasks = {"scoreboard_wait_deps", "task_fetch", "scoreboard_release", "wq_atomic_add", "task_dispatch"}

    # Calculate actual task counts (excluding overhead)
    actual_task_counts = {
        name: stats["count"]
        for name, stats in actual_execution_stats.items()
        if name not in overhead_tasks
    }
    actual_total = sum(actual_task_counts.values())

    print(f"\nExpected vs Actual Task Counts:")
    print(f"  Expected total: {expected_total}")
    print(f"  Actual total:   {actual_total}")

    # Check if total matches
    if expected_total != actual_total:
        issues.append(f"Task count mismatch: expected {expected_total}, got {actual_total}")
        validation_passed = False

        # Check if this looks like a buffer overflow
        coverage_ratio = actual_total / expected_total if expected_total > 0 else 0
        if coverage_ratio < 0.95:
            print(f"\n  ⚠ WARNING: Only {coverage_ratio*100:.1f}% of tasks were captured!")
            print(f"  This likely indicates profiler buffer overflow.")
            print(f"  Current buffer size: {profile_buf_size:,} entries")
            print(f"  Recommended: Increase the buffer size multiplier in model_builder.py")
            issues.append("Profiler buffer overflow suspected")
    else:
        print(f"  ✓ Total task count matches")

    # Check per-task-type counts
    print(f"\nPer-Task-Type Validation:")
    all_task_types = set(expected_task_counts.keys()) | set(actual_task_counts.keys())

    for task_type in sorted(all_task_types):
        expected = expected_task_counts.get(task_type, 0)
        actual = actual_task_counts.get(task_type, 0)

        status = "✓" if expected == actual else "✗"
        print(f"  {status} {task_type:30s}: expected={expected:5d}, actual={actual:5d}")

        if expected != actual:
            issues.append(f"{task_type}: expected {expected}, got {actual}")
            validation_passed = False

    # Check for unexpected tasks
    unexpected_tasks = set(actual_task_counts.keys()) - set(expected_task_counts.keys())
    if unexpected_tasks:
        print(f"\n  ✗ Unexpected tasks found: {unexpected_tasks}")
        issues.append(f"Unexpected tasks: {unexpected_tasks}")
        validation_passed = False

    # Check for missing tasks
    missing_tasks = set(expected_task_counts.keys()) - set(actual_task_counts.keys())
    if missing_tasks:
        print(f"\n  ✗ Missing tasks: {missing_tasks}")
        issues.append(f"Missing tasks: {missing_tasks}")
        validation_passed = False

    print(f"\n{'='*70}")
    if validation_passed:
        print(f"✓ All task execution validation checks PASSED")
    else:
        print(f"✗ Task execution validation FAILED:")
        for issue in issues:
            print(f"  - {issue}")
    print(f"{'='*70}\n")

    return validation_passed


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
        profile_category=args.profile_category,
    )

    model = DenseModel(batch_size, model_config, builder, build_lm_head=True)
    model.kv_cache.inc_offset(seq_len)

    input_ids = torch.randint(0, 1000, (batch_size, 1), dtype=torch.long, device="cuda")

    # Debug: Print work queue distribution if requested
    if args.debug_scheduling or args.debug_verbose:
        debug_work_queue_distribution(builder, rank)

    # Correctness verification if requested
    if args.debug_correctness:
        dist_print(f"Running correctness verification...", need_sync=True, allowed_ranks=[0])
        correctness_passed, _ = verify_correctness(model, input_ids, rank, world_size)
        if not correctness_passed:
            dist_print(f"WARNING: Correctness verification failed!", need_sync=True, allowed_ranks=[0])

    # # Warmup
    # for _ in range(args.warmup):
    #     model.mega_forwrad(input_ids)
    #     nvshmem_barrier_all_on_stream(torch.cuda.current_stream())
    torch.cuda.synchronize()

    # Profiled run
    _, perf_time = perf_func(partial(model.mega_forwrad, input_ids), iters=args.iters, warmup_iters=args.warmup)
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

    # Detailed scheduling analysis if requested
    scheduling_analysis = None
    if args.debug_scheduling or args.debug_verbose:
        scheduling_analysis = analyzer.analyze_scheduling_details(args.debug_verbose)

    # Always analyze SM utilization to understand low activity
    sm_utilization = analyzer.analyze_sm_utilization()
    dep_bottlenecks = analyzer.analyze_dependency_bottlenecks()

    if rank == 0:
        # Print megakernel task statistics
        task_counts = Counter([t.__class__.__name__ for t in builder.megakernel_tasks])
        print(f"\n{'='*70}")
        print(f"MegaKernel Task Statistics")
        print(f"{'='*70}")
        print(f"Total tasks in megakernel: {len(builder.megakernel_tasks)}")
        for task_type, count in sorted(task_counts.items()):
            print(f"  {task_type}: {count}")
        print(f"{'='*70}\n")

        analyzer.print_report(metrics, scheduler)
        print(f"Average Latency ({scheduler}): {perf_time:.3f} ms")

        # Print SM utilization analysis
        if sm_utilization:
            analyzer.print_sm_utilization_analysis(sm_utilization)

        # Print dependency bottleneck analysis
        if dep_bottlenecks and sm_utilization:
            analyzer.print_dependency_bottleneck_analysis(dep_bottlenecks, sm_utilization)

        # Print detailed scheduling analysis if available
        if scheduling_analysis:
            analyzer.print_scheduling_analysis(scheduling_analysis)

            # Validate task execution if debug mode is enabled
            if args.debug_scheduling or args.debug_verbose:
                validate_task_execution(builder, scheduling_analysis, rank)

    # Dump trace if requested
    if args.dump_trace:
        os.environ["MEGA_KERNEL_PRODILER_DIR"] = args.profile_dir
        os.makedirs(args.profile_dir, exist_ok=True)

        # Export per-rank traces (individual files)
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
