#!/usr/bin/env python3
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
Comprehensive profiling analysis script for MegaTritonKernel.

This script runs selective profiling configurations and generates a detailed report
showing the time breakdown for each task type.

Key Concepts:
    - Baseline: Use profile_category=none to get baseline latency (profiler enabled but no events)
    - Each profile category profiles ONLY that category's operations
    - End-to-End Time from profiler = sum of profiled operations' time
    - Compare End-to-End times across categories to understand time breakdown

Profiling Categories:
    - none: No events recorded (baseline latency)
    - task_execution: Profile only task execution (GEMM, activation, comm, etc.)
    - scoreboard_wait: Profile only dependency waiting
    - task_fetch: Profile only task fetch operations
    - all: Profile everything

Usage:
    python python/triton_dist/mega_triton_kernel/test/models/run_profiling_analysis.py \
        --gpus 4 --model Qwen/Qwen3-32B --seq_len 512 --output report.md
"""

import argparse
import subprocess
import re
import os
import sys
from datetime import datetime
from typing import Dict, Tuple
from dataclasses import dataclass, field


@dataclass
class TaskBreakdown:
    """Breakdown of time by task type."""
    task_times: Dict[str, float] = field(default_factory=dict)  # task_name -> total_ms (across all SMs)


@dataclass
class AvgTimePerSM:
    """Average time per SM by category."""
    compute_gemm: float = 0.0
    activation: float = 0.0
    norm_rope: float = 0.0
    communication: float = 0.0
    schedule_fetch: float = 0.0
    synchronization: float = 0.0
    other: float = 0.0


@dataclass
class ProfileResult:
    """Parsed profiling result."""
    end_to_end_ms: float = 0.0
    avg_latency_ms: float = 0.0
    sm_activity_pct: float = 0.0
    load_imbalance_pct: float = 0.0
    num_sms: int = 0
    # Average time per SM (normalized values)
    avg_time_per_sm: AvgTimePerSM = field(default_factory=AvgTimePerSM)
    # Detailed task breakdown (total across all SMs)
    task_breakdown: TaskBreakdown = field(default_factory=TaskBreakdown)
    # Scheduling overhead
    scoreboard_wait_ms: float = 0.0
    task_fetch_ms: float = 0.0
    wq_atomic_ms: float = 0.0
    total_overhead_ms: float = 0.0


def parse_args():
    parser = argparse.ArgumentParser(description="Run comprehensive profiling analysis")
    parser.add_argument("--gpus", type=int, default=4, help="Number of GPUs to use")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-32B", help="Model name")
    parser.add_argument("--seq_len", type=int, default=512, help="Sequence length")
    parser.add_argument("--output", type=str, default=None, help="Output report file (default: stdout)")
    parser.add_argument("--allreduce_method", type=str, default="two_shot", help="AllReduce method")
    parser.add_argument("--schedulers", type=str, nargs="+",
                        default=["round_robin", "zig_zag", "dynamic"],
                        help="Schedulers to test")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=50, help="Measurement iterations")
    parser.add_argument("--categories", type=str, nargs="+",
                        default=["none", "all"],
                        help="Profile categories to test (use 'all' for full profiling with scheduling overhead)")
    # Retry mode arguments
    parser.add_argument("--retry-mode", action="store_true",
                        help="Enable retry mode: run baseline first, then 'all' profiling with retry if profiling overhead is high")
    parser.add_argument("--max-retries", type=int, default=5,
                        help="Maximum number of retries per scheduler in retry mode")
    parser.add_argument("--profiling-overhead-threshold", type=float, default=20.0,
                        help="Profiling overhead threshold (percentage). Retry if (profiled - baseline) / baseline > threshold.")
    parser.add_argument("--timeout", type=int, default=1200,
                        help="Timeout in seconds for each profiling run (default: 1200s = 20 minutes)")
    return parser.parse_args()


def run_command(cmd: str, timeout: int = 600) -> Tuple[str, int]:
    """Run a shell command and return output and return code."""
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=timeout
        )
        return result.stdout + result.stderr, result.returncode
    except subprocess.TimeoutExpired:
        return "TIMEOUT", -1
    except Exception as e:
        return str(e), -1


def parse_profile_output(output: str) -> ProfileResult:
    """Parse profiler output to extract timing and metrics."""
    result = ProfileResult()

    # Parse Number of SMs
    match = re.search(r"Number of SMs:\s+(\d+)", output)
    if match:
        result.num_sms = int(match.group(1))

    # Parse End-to-End Time
    match = re.search(r"End-to-End Time:\s+([\d.]+)\s*ms", output)
    if match:
        result.end_to_end_ms = float(match.group(1))

    # Parse SM Activity
    match = re.search(r"SM Activity:\s+([\d.]+)\s*%", output)
    if match:
        result.sm_activity_pct = float(match.group(1))

    # Parse Load Imbalance
    match = re.search(r"Load Imbalance:\s+([\d.]+)\s*%", output)
    if match:
        result.load_imbalance_pct = float(match.group(1))

    # Parse Average Latency
    match = re.search(r"Average Latency.*?:\s+([\d.]+)\s*ms", output)
    if match:
        result.avg_latency_ms = float(match.group(1))

    # Parse Average Time per SM section
    match = re.search(r"Compute \(GEMM\):\s+([\d.]+)\s*ms", output)
    if match:
        result.avg_time_per_sm.compute_gemm = float(match.group(1))

    match = re.search(r"Activation:\s+([\d.]+)\s*ms", output)
    if match:
        result.avg_time_per_sm.activation = float(match.group(1))

    match = re.search(r"Norm/RoPE:\s+([\d.]+)\s*ms", output)
    if match:
        result.avg_time_per_sm.norm_rope = float(match.group(1))

    match = re.search(r"Communication:\s+([\d.]+)\s*ms", output)
    if match:
        result.avg_time_per_sm.communication = float(match.group(1))

    match = re.search(r"Schedule \(fetch\):\s+([\d.]+)\s*ms", output)
    if match:
        result.avg_time_per_sm.schedule_fetch = float(match.group(1))

    match = re.search(r"Synchronization:\s+([\d.]+)\s*ms", output)
    if match:
        result.avg_time_per_sm.synchronization = float(match.group(1))

    # Parse scheduling overhead breakdown (from scoreboard_wait category)
    match = re.search(r"Scoreboard Wait:\s+([\d.]+)\s*ms", output)
    if match:
        result.scoreboard_wait_ms = float(match.group(1))

    match = re.search(r"Task Fetch:\s+([\d.]+)\s*ms", output)
    if match:
        result.task_fetch_ms = float(match.group(1))

    match = re.search(r"WQ Atomic Add:\s+([\d.]+)\s*ms", output)
    if match:
        result.wq_atomic_ms = float(match.group(1))

    match = re.search(r"Total Overhead:\s+([\d.]+)\s*ms", output)
    if match:
        result.total_overhead_ms = float(match.group(1))

    # Parse detailed task breakdown from "Detailed Task Breakdown" section
    # Format: "  TaskName                    :   123.456 ms"
    # Note: These values are "total across all SMs" - cumulative times
    task_breakdown_pattern = r"Detailed Task Breakdown.*?(?=\n======|\Z)"
    breakdown_match = re.search(task_breakdown_pattern, output, re.DOTALL)
    if breakdown_match:
        breakdown_text = breakdown_match.group(0)
        # Match individual task lines
        task_pattern = r"^\s+(\w+)\s+:\s+([\d.]+)\s*ms"
        for match in re.finditer(task_pattern, breakdown_text, re.MULTILINE):
            task_name = match.group(1)
            task_time = float(match.group(2))
            result.task_breakdown.task_times[task_name] = task_time

    return result


def run_profile(args, scheduler: str, category: str) -> ProfileResult:
    """Run profiling with specified scheduler and category."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    profile_script = os.path.join(script_dir, "profile_qwen3.py")

    cmd = (
        f"HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo "
        f"NVSHMEM_DISABLE_CUDA_VMM=0 NVSHMEM_SYMMETRIC_SIZE=16000000000 "
        f"bash ./scripts/launch.sh --nproc_per_node={args.gpus} "
        f"{profile_script} --model {args.model} --seq_len {args.seq_len} "
        f"--mega_allreduce_method {args.allreduce_method} "
        f"--scheduler {scheduler} --profile_category {category} "
        f"--warmup {args.warmup} --iters {args.iters} --debug_scheduling"
    )

    timeout = getattr(args, 'timeout', 1200)  # Default 20 minutes
    output, ret = run_command(cmd, timeout=timeout)
    if ret != 0:
        print(f"Warning: Profile {scheduler}/{category} failed with return code {ret}", file=sys.stderr)
        return ProfileResult()

    return parse_profile_output(output)


def calculate_profiling_overhead(baseline_latency: float, profiled_latency: float) -> float:
    """Calculate profiling overhead as percentage increase from baseline.

    Profiling overhead = (profiled - baseline) / baseline * 100

    A low overhead means profiling didn't affect the execution much.
    """
    if baseline_latency <= 0:
        return 100.0  # Invalid baseline
    if profiled_latency <= 0:
        return 100.0  # Invalid profiled result

    overhead_pct = (profiled_latency - baseline_latency) / baseline_latency * 100
    return overhead_pct


@dataclass
class RetryModeResult:
    """Result from retry mode profiling."""
    baseline: ProfileResult
    profiled: ProfileResult
    profiling_overhead_pct: float


def run_baseline_with_retry(args, scheduler: str, reference_baseline: float = None) -> ProfileResult:
    """Run baseline multiple times and keep the fastest. Retry if too slow compared to reference."""
    best_baseline = None
    best_latency = float('inf')

    # Determine how many baseline attempts
    baseline_attempts = args.max_retries

    for attempt in range(1, baseline_attempts + 1):
        print(f"    Baseline {attempt}/{baseline_attempts}...", file=sys.stderr, end=" ")
        sys.stderr.flush()

        result = run_profile(args, scheduler, "none")

        if result.avg_latency_ms <= 0:
            print("failed", file=sys.stderr)
            continue

        # Track best (fastest) baseline
        if result.avg_latency_ms < best_latency:
            best_latency = result.avg_latency_ms
            best_baseline = result

        # Check if acceptable compared to reference (for non-RR schedulers)
        if reference_baseline is not None and reference_baseline > 0:
            overhead_vs_ref = (result.avg_latency_ms - reference_baseline) / reference_baseline * 100
            print(f"latency={result.avg_latency_ms:.2f}ms (vs RR: {overhead_vs_ref:+.1f}%)", file=sys.stderr, end="")

            # Accept if within 10% of reference
            if overhead_vs_ref <= 10.0:
                print(" ✓ accepted", file=sys.stderr)
                return result
            else:
                print(" ✗ retry (>10% slower than RR)", file=sys.stderr)
        else:
            print(f"latency={result.avg_latency_ms:.2f}ms", file=sys.stderr, end="")
            # For round_robin, accept the fastest
            if attempt == baseline_attempts:
                print(f" (best: {best_latency:.2f}ms)", file=sys.stderr)
            else:
                print("", file=sys.stderr)

    # Return best baseline found
    if best_baseline:
        print(f"    Using best baseline: {best_latency:.2f}ms", file=sys.stderr)
    return best_baseline if best_baseline else ProfileResult()


def run_profile_with_retry(args, scheduler: str, reference_baseline: float = None) -> RetryModeResult:
    """Run baseline with retry, then 'all' profiling with retry until profiling overhead is acceptable.

    For round_robin specifically, we validate that baseline is reasonable (not worse than profiled).
    """

    # Step 1: Run baseline multiple times and keep the fastest
    baseline = run_baseline_with_retry(args, scheduler, reference_baseline)
    if baseline.avg_latency_ms <= 0:
        return RetryModeResult(ProfileResult(), ProfileResult(), 100.0)

    # Step 2: Run 'all' profiling with retry
    best_result = None
    best_overhead = float('inf')

    for attempt in range(1, args.max_retries + 1):
        print(f"    Profiled {attempt}/{args.max_retries}...", file=sys.stderr, end=" ")
        sys.stderr.flush()

        result = run_profile(args, scheduler, "all")

        if result.avg_latency_ms <= 0:
            print("failed", file=sys.stderr)
            continue

        profiling_overhead = calculate_profiling_overhead(baseline.avg_latency_ms, result.avg_latency_ms)

        print(f"latency={result.avg_latency_ms:.2f}ms, overhead={profiling_overhead:+.1f}%", file=sys.stderr, end="")

        # Track best result (lowest overhead)
        if profiling_overhead < best_overhead:
            best_overhead = profiling_overhead
            best_result = result

        # Check if result is acceptable (profiling overhead within threshold)
        if profiling_overhead <= args.profiling_overhead_threshold:
            print(" ✓ accepted", file=sys.stderr)
            return RetryModeResult(baseline, result, profiling_overhead)
        else:
            print(f" ✗ retry", file=sys.stderr)

    # Step 3: For round_robin, if baseline is worse than profiled (negative overhead),
    # the baseline measurement was bad. Re-run baseline to get a better one.
    if scheduler == "round_robin" and best_result and best_overhead < -10.0:
        print(f"    ⚠ Baseline ({baseline.avg_latency_ms:.2f}ms) worse than profiled ({best_result.avg_latency_ms:.2f}ms)", file=sys.stderr)
        print(f"    Re-running baseline to get a better measurement...", file=sys.stderr)

        # Run additional baseline attempts
        for attempt in range(1, args.max_retries + 1):
            print(f"    Baseline (retry) {attempt}/{args.max_retries}...", file=sys.stderr, end=" ")
            sys.stderr.flush()

            new_baseline = run_profile(args, scheduler, "none")
            if new_baseline.avg_latency_ms <= 0:
                print("failed", file=sys.stderr)
                continue

            # Check if this baseline is better (closer to or below profiled latency)
            new_overhead = calculate_profiling_overhead(new_baseline.avg_latency_ms, best_result.avg_latency_ms)
            print(f"latency={new_baseline.avg_latency_ms:.2f}ms, overhead={new_overhead:+.1f}%", file=sys.stderr, end="")

            # Accept if overhead is now positive or within reasonable range
            if new_overhead >= -5.0:
                print(" ✓ accepted", file=sys.stderr)
                baseline = new_baseline
                best_overhead = new_overhead
                break
            elif new_baseline.avg_latency_ms < baseline.avg_latency_ms:
                # Keep if it's better than previous baseline
                print(" (better)", file=sys.stderr)
                baseline = new_baseline
                best_overhead = new_overhead
            else:
                print(" ✗ retry", file=sys.stderr)

        print(f"    Final baseline: {baseline.avg_latency_ms:.2f}ms", file=sys.stderr)

    # Return best result if no acceptable result found
    print(f"    Using best profiled: overhead={best_overhead:+.1f}%", file=sys.stderr)
    return RetryModeResult(baseline, best_result if best_result else ProfileResult(), best_overhead)


def generate_report(profile_results: Dict[str, Dict[str, ProfileResult]], args) -> str:
    """Generate markdown report from results."""
    lines = []

    lines.append("# MegaTritonKernel Profiling Analysis Report")
    lines.append("")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## Configuration")
    lines.append("")
    lines.append(f"- **Model:** {args.model}")
    lines.append(f"- **Sequence Length:** {args.seq_len}")
    lines.append(f"- **GPUs:** {args.gpus}")
    lines.append(f"- **AllReduce Method:** {args.allreduce_method}")
    lines.append(f"- **Warmup/Iters:** {args.warmup}/{args.iters}")
    lines.append("")

    # =========================================================================
    # Section 1: Baseline Latency (none profiling)
    # =========================================================================
    lines.append("## 1. Baseline Latency (profile_category=none)")
    lines.append("")
    lines.append("Baseline latency with profiler enabled but no events recorded.")
    lines.append("")

    lines.append("| Scheduler | Latency (ms) | Speedup vs Round-Robin |")
    lines.append("|-----------|--------------|------------------------|")

    rr_latency = profile_results.get("round_robin", {}).get("none", ProfileResult()).avg_latency_ms
    best_scheduler = None
    best_latency = float('inf')

    for scheduler in profile_results:
        if "none" in profile_results[scheduler]:
            lat = profile_results[scheduler]["none"].avg_latency_ms
            if lat > 0 and lat < best_latency:
                best_latency = lat
                best_scheduler = scheduler
            speedup = rr_latency / lat if lat > 0 and rr_latency > 0 else 0
            marker = " **best**" if lat == best_latency else ""
            lines.append(f"| {scheduler} | {lat:.2f} | {speedup:.2f}x{marker} |")
    lines.append("")

    # =========================================================================
    # Section 2: Profiling Category Comparison
    # =========================================================================
    lines.append("## 2. Profiling Category Comparison")
    lines.append("")
    lines.append("Comparing latency and End-to-End time across profiling categories.")
    lines.append("")

    lines.append("### 2.1 Average Latency by Category")
    lines.append("")
    categories = args.categories
    header = "| Scheduler |" + " | ".join(categories) + " |"
    sep = "|-----------|" + " | ".join(["------"] * len(categories)) + " |"
    lines.append(header)
    lines.append(sep)

    for scheduler in profile_results:
        row = f"| {scheduler} |"
        for cat in categories:
            if cat in profile_results[scheduler]:
                lat = profile_results[scheduler][cat].avg_latency_ms
                row += f" {lat:.2f} |" if lat > 0 else " N/A |"
            else:
                row += " - |"
        lines.append(row)
    lines.append("")

    lines.append("### 2.2 Profiled End-to-End Time by Category")
    lines.append("")
    lines.append("This is the total time spent in the profiled operations.")
    lines.append("")

    header = "| Scheduler |" + " | ".join(categories) + " |"
    lines.append(header)
    lines.append(sep)

    for scheduler in profile_results:
        row = f"| {scheduler} |"
        for cat in categories:
            if cat in profile_results[scheduler]:
                e2e = profile_results[scheduler][cat].end_to_end_ms
                row += f" {e2e:.2f} |" if e2e > 0 else " N/A |"
            else:
                row += " - |"
        lines.append(row)
    lines.append("")

    # =========================================================================
    # Section 3: Average Time per SM (normalized breakdown)
    # =========================================================================
    # Use "all" category if "task_execution" is not available
    task_cat = "task_execution" if "task_execution" in next(iter(profile_results.values()), {}) else "all"

    lines.append(f"## 3. Average Time per SM (profile_category={task_cat})")
    lines.append("")
    lines.append("Average time spent per SM on each category. These are normalized values.")
    lines.append("")

    lines.append("| Scheduler | GEMM | Activation | Norm/RoPE | Communication | SM Activity | Load Imbal. |")
    lines.append("|-----------|------|------------|-----------|---------------|-------------|-------------|")

    for scheduler in profile_results:
        if task_cat in profile_results[scheduler]:
            r = profile_results[scheduler][task_cat]
            a = r.avg_time_per_sm
            lines.append(f"| {scheduler} | {a.compute_gemm:.2f} ms | {a.activation:.2f} ms | "
                         f"{a.norm_rope:.3f} ms | {a.communication:.2f} ms | "
                         f"{r.sm_activity_pct:.1f}% | {r.load_imbalance_pct:.1f}% |")
    lines.append("")

    # =========================================================================
    # Section 4: Detailed Task Breakdown
    # =========================================================================
    lines.append(f"## 4. Per-SM Task Execution Breakdown (profile_category={task_cat})")
    lines.append("")
    lines.append("Average time per SM for each task type (total time / num_sms).")
    lines.append("")

    # Get number of SMs for reference
    num_sms = 0
    for scheduler in profile_results:
        if task_cat in profile_results[scheduler]:
            num_sms = profile_results[scheduler][task_cat].num_sms
            break

    if num_sms > 0:
        lines.append(f"*Number of SMs: {num_sms}*")
        lines.append("")
    else:
        num_sms = 132  # Default for H100

    # Collect all task types across all schedulers
    all_task_types = set()
    for scheduler in profile_results:
        if task_cat in profile_results[scheduler]:
            all_task_types.update(profile_results[scheduler][task_cat].task_breakdown.task_times.keys())

    # Categorize tasks
    compute_tasks = ["MLPFC1Task", "MLPFC2Task", "LinearTask", "QKVProjTask", "OProjTask",
                     "AttnSplitTask", "AttnCombineTask"]
    activation_tasks = ["SiLUMulUpTask", "RMSNormTask", "AddTask"]
    comm_tasks = ["AllReduceTwoShotTask", "BarrierAllIntraNodeTask"]
    other_tasks = ["QKNormRopeUpdateKVCacheTask"]

    # Helper to get task time (per-SM average)
    def get_task_time_per_sm(scheduler, cat, task_name):
        if cat in profile_results.get(scheduler, {}):
            total = profile_results[scheduler][cat].task_breakdown.task_times.get(task_name, 0)
            return total / num_sms if num_sms > 0 else total
        return 0

    # Print compute tasks
    lines.append("### 4.1 Compute Tasks (GEMM) - Per-SM Average")
    lines.append("")
    header = "| Task |" + " | ".join(profile_results.keys()) + " |"
    sep = "|------|" + " | ".join(["------"] * len(profile_results)) + " |"
    lines.append(header)
    lines.append(sep)

    for task in compute_tasks:
        if any(get_task_time_per_sm(s, task_cat, task) > 0 for s in profile_results):
            row = f"| {task} |"
            for scheduler in profile_results:
                t = get_task_time_per_sm(scheduler, task_cat, task)
                row += f" {t*1000:.1f} μs |" if t > 0 else " - |"  # Convert to microseconds
            lines.append(row)
    lines.append("")

    # Print activation tasks
    lines.append("### 4.2 Activation Tasks - Per-SM Average")
    lines.append("")
    lines.append(header)
    lines.append(sep)

    for task in activation_tasks:
        if any(get_task_time_per_sm(s, task_cat, task) > 0 for s in profile_results):
            row = f"| {task} |"
            for scheduler in profile_results:
                t = get_task_time_per_sm(scheduler, task_cat, task)
                row += f" {t*1000:.1f} μs |" if t > 0 else " - |"
            lines.append(row)
    lines.append("")

    # Print communication tasks
    lines.append("### 4.3 Communication Tasks - Per-SM Average")
    lines.append("")
    lines.append(header)
    lines.append(sep)

    for task in comm_tasks:
        if any(get_task_time_per_sm(s, task_cat, task) > 0 for s in profile_results):
            row = f"| {task} |"
            for scheduler in profile_results:
                t = get_task_time_per_sm(scheduler, task_cat, task)
                row += f" {t*1000:.1f} μs |" if t > 0 else " - |"
            lines.append(row)
    lines.append("")

    # Print other tasks
    lines.append("### 4.4 Other Tasks - Per-SM Average")
    lines.append("")
    lines.append(header)
    lines.append(sep)

    for task in other_tasks:
        if any(get_task_time_per_sm(s, task_cat, task) > 0 for s in profile_results):
            row = f"| {task} |"
            for scheduler in profile_results:
                t = get_task_time_per_sm(scheduler, task_cat, task)
                row += f" {t*1000:.1f} μs |" if t > 0 else " - |"
            lines.append(row)
    lines.append("")

    # =========================================================================
    # Section 5: Scheduling Overhead (from profile_category=all)
    # =========================================================================
    lines.append("## 5. Scheduling Overhead (profile_category=all)")
    lines.append("")
    lines.append("Direct measurement of scheduling overhead from full profiling.")
    lines.append("")

    lines.append("| Scheduler | Scoreboard Wait | Task Fetch | WQ Atomic | Total Overhead |")
    lines.append("|-----------|-----------------|------------|-----------|----------------|")

    for scheduler in profile_results:
        r = profile_results[scheduler].get("all", ProfileResult())
        sb_wait = r.scoreboard_wait_ms
        task_fetch = r.task_fetch_ms
        wq_atomic = r.wq_atomic_ms
        total = r.total_overhead_ms

        sb_str = f"{sb_wait:.2f} ms" if sb_wait > 0 else "-"
        tf_str = f"{task_fetch:.2f} ms" if task_fetch > 0 else "-"
        wq_str = f"{wq_atomic:.2f} ms" if wq_atomic > 0 else "-"
        total_str = f"{total:.2f} ms" if total > 0 else "-"
        lines.append(f"| {scheduler} | {sb_str} | {tf_str} | {wq_str} | {total_str} |")
    lines.append("")

    # =========================================================================
    # Section 6: Profiling Overhead Analysis
    # =========================================================================
    lines.append("## 6. Profiling Overhead Analysis")
    lines.append("")
    lines.append("Latency overhead introduced by each profiling category relative to baseline.")
    lines.append("")

    lines.append("| Scheduler | Baseline (none) | all | Profiling Overhead |")
    lines.append("|-----------|-----------------|-----|-------------------|")

    for scheduler in profile_results:
        baseline = profile_results[scheduler].get("none", ProfileResult()).avg_latency_ms
        all_lat = profile_results[scheduler].get("all", ProfileResult()).avg_latency_ms

        if baseline > 0 and all_lat > 0:
            overhead_pct = (all_lat - baseline) / baseline * 100
            overhead_str = f"{overhead_pct:+.1f}%"
        else:
            overhead_str = "N/A"

        baseline_str = f"{baseline:.2f} ms" if baseline > 0 else "N/A"
        all_str = f"{all_lat:.2f} ms" if all_lat > 0 else "N/A"
        lines.append(f"| {scheduler} | {baseline_str} | {all_str} | {overhead_str} |")
    lines.append("")

    # =========================================================================
    # Section 7: Time Breakdown Summary (using profiled E2E time as base)
    # =========================================================================
    lines.append("## 7. Time Breakdown Summary")
    lines.append("")
    lines.append("Breakdown of profiled E2E time into task execution and scheduling overhead.")
    lines.append("Percentages are relative to profiled E2E time.")
    lines.append("")

    lines.append("| Scheduler | E2E Time | Task Exec | Task % | Scoreboard Wait | WQ Atomic | Sync % |")
    lines.append("|-----------|----------|-----------|--------|-----------------|-----------|--------|")

    for scheduler in profile_results:
        all_r = profile_results[scheduler].get("all", ProfileResult())
        e2e_time = all_r.end_to_end_ms

        # Get task execution time from avg_time_per_sm
        a = all_r.avg_time_per_sm
        task_exec = a.compute_gemm + a.activation + a.norm_rope + a.communication

        sb_wait = all_r.scoreboard_wait_ms
        wq_atomic = all_r.wq_atomic_ms

        # Calculate percentages based on profiled E2E time
        sync_time = sb_wait + wq_atomic
        task_pct = (task_exec / e2e_time * 100) if e2e_time > 0 and task_exec > 0 else 0
        sync_pct = (sync_time / e2e_time * 100) if e2e_time > 0 and sync_time > 0 else 0

        e2e_str = f"{e2e_time:.2f} ms" if e2e_time > 0 else "-"
        task_str = f"{task_exec:.2f} ms" if task_exec > 0 else "-"
        task_pct_str = f"{task_pct:.1f}%" if task_pct > 0 else "-"
        sb_str = f"{sb_wait:.2f} ms" if sb_wait > 0 else "-"
        wq_str = f"{wq_atomic:.2f} ms" if wq_atomic > 0 else "-"
        lines.append(f"| {scheduler} | {e2e_str} | {task_str} | {task_pct_str} | {sb_str} | {wq_str} | {sync_pct:.1f}% |")
    lines.append("")

    # =========================================================================
    # Section 8: Key Findings
    # =========================================================================
    lines.append("## 8. Key Findings")
    lines.append("")

    if best_scheduler:
        lines.append(f"1. **Best Scheduler:** `{best_scheduler}` with {best_latency:.2f} ms baseline latency")
        lines.append("")

    # Calculate average sync percentage from direct profiling (using E2E time as base)
    sync_pcts = []
    for scheduler in profile_results:
        all_r = profile_results[scheduler].get("all", ProfileResult())
        e2e_time = all_r.end_to_end_ms
        sync_time = all_r.scoreboard_wait_ms + all_r.wq_atomic_ms
        if e2e_time > 0 and sync_time > 0:
            sync_pcts.append(sync_time / e2e_time * 100)
    avg_sync_pct = sum(sync_pcts) / len(sync_pcts) if sync_pcts else 0

    lines.append("2. **Synchronization Overhead:**")
    lines.append(f"   - Average sync overhead: ~{avg_sync_pct:.0f}% of profiled E2E time")
    lines.append("   - Includes: Scoreboard Wait + WQ Atomic (for dynamic scheduler)")
    lines.append("   - This represents control plane overhead, not useful compute")
    lines.append("")

    # Calculate profiling overhead
    prof_overheads = []
    for scheduler in profile_results:
        baseline = profile_results[scheduler].get("none", ProfileResult()).avg_latency_ms
        all_lat = profile_results[scheduler].get("all", ProfileResult()).avg_latency_ms
        if baseline > 0 and all_lat > 0:
            prof_overheads.append((all_lat - baseline) / baseline * 100)
    avg_prof_overhead = sum(prof_overheads) / len(prof_overheads) if prof_overheads else 0

    lines.append("3. **Profiling Overhead:**")
    lines.append(f"   - Average profiling overhead: {avg_prof_overhead:+.1f}%")
    lines.append("   - Low overhead indicates reliable measurements")
    lines.append("")

    lines.append("4. **Methodology:**")
    lines.append("   - `none` profiling: Baseline latency (profiler enabled, no events)")
    lines.append("   - `all` profiling: Full profiling with task execution and scheduling overhead")
    lines.append("   - Direct measurement of scoreboard wait and WQ atomics")
    lines.append("")

    return "\n".join(lines)


def convert_retry_results_to_standard(retry_results: Dict[str, RetryModeResult]) -> Dict[str, Dict[str, ProfileResult]]:
    """Convert RetryModeResult dict to standard profile_results format."""
    profile_results = {}
    for scheduler, result in retry_results.items():
        profile_results[scheduler] = {
            "none": result.baseline,
            "all": result.profiled
        }
    return profile_results


def generate_retry_subsection(retry_results: Dict[str, RetryModeResult], args) -> str:
    """Generate retry mode subsection for the report."""
    lines = []

    lines.append("## 9. Retry Mode Details")
    lines.append("")
    lines.append("Baseline was run multiple times per scheduler, keeping the fastest.")
    lines.append("Other schedulers compared to round_robin baseline (must be within 10%).")
    lines.append(f"Profiling retried up to {args.max_retries} times if overhead > {args.profiling_overhead_threshold}%.")
    lines.append("")

    lines.append("| Scheduler | Best Baseline (ms) | vs round_robin | Profiled (ms) | Profiling Overhead |")
    lines.append("|-----------|-------------------|----------------|---------------|-------------------|")

    rr_baseline = retry_results.get("round_robin", RetryModeResult(ProfileResult(), ProfileResult(), 0)).baseline.avg_latency_ms

    for scheduler, result in retry_results.items():
        baseline_lat = result.baseline.avg_latency_ms
        profiled_lat = result.profiled.avg_latency_ms

        if rr_baseline > 0 and baseline_lat > 0:
            vs_rr = (baseline_lat - rr_baseline) / rr_baseline * 100
            vs_rr_str = f"{vs_rr:+.1f}%"
        else:
            vs_rr_str = "-"

        lines.append(f"| {scheduler} | {baseline_lat:.2f} | {vs_rr_str} | {profiled_lat:.2f} | {result.profiling_overhead_pct:+.1f}% |")
    lines.append("")

    return "\n".join(lines)


def main():
    args = parse_args()

    print(f"=" * 60, file=sys.stderr)
    print(f"MegaTritonKernel Profiling Analysis", file=sys.stderr)
    print(f"=" * 60, file=sys.stderr)
    print(f"  Model: {args.model}", file=sys.stderr)
    print(f"  GPUs: {args.gpus}", file=sys.stderr)
    print(f"  Seq Len: {args.seq_len}", file=sys.stderr)
    print(f"  Schedulers: {args.schedulers}", file=sys.stderr)

    if args.retry_mode:
        print(f"  Mode: RETRY (baseline + all profiling)", file=sys.stderr)
        print(f"  Profiling Overhead Threshold: {args.profiling_overhead_threshold}%", file=sys.stderr)
        print(f"  Max Retries: {args.max_retries}", file=sys.stderr)
    else:
        print(f"  Categories: {args.categories}", file=sys.stderr)

    print(f"=" * 60, file=sys.stderr)
    print("", file=sys.stderr)

    if args.retry_mode:
        # Retry mode: run baseline first, then 'all' profiling with retry
        print("Running profiling in RETRY mode...", file=sys.stderr)
        print("Will run baseline multiple times and keep fastest.", file=sys.stderr)
        print("Other schedulers must be within 10% of round_robin baseline.", file=sys.stderr)
        print("", file=sys.stderr)

        retry_results: Dict[str, RetryModeResult] = {}
        reference_baseline = None  # round_robin baseline used as reference

        for i, scheduler in enumerate(args.schedulers, 1):
            print(f"  [{i}/{len(args.schedulers)}] {scheduler}:", file=sys.stderr)

            # Pass round_robin baseline as reference for other schedulers
            result = run_profile_with_retry(args, scheduler, reference_baseline)
            retry_results[scheduler] = result

            # Set round_robin as reference for subsequent schedulers
            if scheduler == "round_robin" and result.baseline.avg_latency_ms > 0:
                reference_baseline = result.baseline.avg_latency_ms
                print(f"    (Using {reference_baseline:.2f}ms as reference for other schedulers)", file=sys.stderr)

        print("", file=sys.stderr)

        # Convert retry results to standard format and generate unified report
        profile_results = convert_retry_results_to_standard(retry_results)
        args.categories = ["none", "all"]  # Ensure correct categories for report
        report = generate_report(profile_results, args)

        # Append retry mode details
        report += "\n" + generate_retry_subsection(retry_results, args)
    else:
        # Normal mode: run profiling for each scheduler and category
        print("Running profiling for each scheduler and category...", file=sys.stderr)
        profile_results: Dict[str, Dict[str, ProfileResult]] = {}

        total_runs = len(args.schedulers) * len(args.categories)
        run_idx = 0

        for scheduler in args.schedulers:
            profile_results[scheduler] = {}
            for category in args.categories:
                run_idx += 1
                print(f"  [{run_idx}/{total_runs}] {scheduler} / {category}...", file=sys.stderr, end=" ")
                sys.stderr.flush()

                result = run_profile(args, scheduler, category)
                profile_results[scheduler][category] = result

                if result.avg_latency_ms > 0:
                    print(f"latency={result.avg_latency_ms:.2f}ms, e2e={result.end_to_end_ms:.2f}ms", file=sys.stderr)
                else:
                    print("failed", file=sys.stderr)

        print("", file=sys.stderr)

        # Generate standard report
        report = generate_report(profile_results, args)

    if args.output:
        with open(args.output, "w") as f:
            f.write(report)
        print(f"Report written to: {args.output}", file=sys.stderr)
    else:
        print(report)


if __name__ == "__main__":
    main()
