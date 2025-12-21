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
                        default=["none", "task_execution"],
                        help="Profile categories to test (scoreboard_wait calculated by subtraction)")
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

    output, ret = run_command(cmd, timeout=600)
    if ret != 0:
        print(f"Warning: Profile {scheduler}/{category} failed with return code {ret}", file=sys.stderr)
        return ProfileResult()

    return parse_profile_output(output)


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
    lines.append("## 3. Average Time per SM (profile_category=task_execution)")
    lines.append("")
    lines.append("Average time spent per SM on each category. These are normalized values.")
    lines.append("")

    lines.append("| Scheduler | GEMM | Activation | Norm/RoPE | Communication | SM Activity | Load Imbal. |")
    lines.append("|-----------|------|------------|-----------|---------------|-------------|-------------|")

    for scheduler in profile_results:
        if "task_execution" in profile_results[scheduler]:
            r = profile_results[scheduler]["task_execution"]
            a = r.avg_time_per_sm
            lines.append(f"| {scheduler} | {a.compute_gemm:.2f} ms | {a.activation:.2f} ms | "
                         f"{a.norm_rope:.3f} ms | {a.communication:.2f} ms | "
                         f"{r.sm_activity_pct:.1f}% | {r.load_imbalance_pct:.1f}% |")
    lines.append("")

    # =========================================================================
    # Section 4: Detailed Task Breakdown (from task_execution profiling)
    # =========================================================================
    lines.append("## 4. Per-SM Task Execution Breakdown (profile_category=task_execution)")
    lines.append("")
    lines.append("Average time per SM for each task type (total time / num_sms).")
    lines.append("")

    # Get number of SMs for reference
    num_sms = 0
    for scheduler in profile_results:
        if "task_execution" in profile_results[scheduler]:
            num_sms = profile_results[scheduler]["task_execution"].num_sms
            break

    if num_sms > 0:
        lines.append(f"*Number of SMs: {num_sms}*")
        lines.append("")
    else:
        num_sms = 132  # Default for H100

    # Collect all task types across all schedulers
    all_task_types = set()
    for scheduler in profile_results:
        if "task_execution" in profile_results[scheduler]:
            all_task_types.update(profile_results[scheduler]["task_execution"].task_breakdown.task_times.keys())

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
        if any(get_task_time_per_sm(s, "task_execution", task) > 0 for s in profile_results):
            row = f"| {task} |"
            for scheduler in profile_results:
                t = get_task_time_per_sm(scheduler, "task_execution", task)
                row += f" {t*1000:.1f} μs |" if t > 0 else " - |"  # Convert to microseconds
            lines.append(row)
    lines.append("")

    # Print activation tasks
    lines.append("### 4.2 Activation Tasks - Per-SM Average")
    lines.append("")
    lines.append(header)
    lines.append(sep)

    for task in activation_tasks:
        if any(get_task_time_per_sm(s, "task_execution", task) > 0 for s in profile_results):
            row = f"| {task} |"
            for scheduler in profile_results:
                t = get_task_time_per_sm(scheduler, "task_execution", task)
                row += f" {t*1000:.1f} μs |" if t > 0 else " - |"
            lines.append(row)
    lines.append("")

    # Print communication tasks
    lines.append("### 4.3 Communication Tasks - Per-SM Average")
    lines.append("")
    lines.append(header)
    lines.append(sep)

    for task in comm_tasks:
        if any(get_task_time_per_sm(s, "task_execution", task) > 0 for s in profile_results):
            row = f"| {task} |"
            for scheduler in profile_results:
                t = get_task_time_per_sm(scheduler, "task_execution", task)
                row += f" {t*1000:.1f} μs |" if t > 0 else " - |"
            lines.append(row)
    lines.append("")

    # Print other tasks
    lines.append("### 4.4 Other Tasks - Per-SM Average")
    lines.append("")
    lines.append(header)
    lines.append(sep)

    for task in other_tasks:
        if any(get_task_time_per_sm(s, "task_execution", task) > 0 for s in profile_results):
            row = f"| {task} |"
            for scheduler in profile_results:
                t = get_task_time_per_sm(scheduler, "task_execution", task)
                row += f" {t*1000:.1f} μs |" if t > 0 else " - |"
            lines.append(row)
    lines.append("")

    # =========================================================================
    # Section 5: Estimated Scoreboard Wait (by subtraction)
    # =========================================================================
    lines.append("## 5. Estimated Scheduling Overhead (by subtraction)")
    lines.append("")
    lines.append("Scoreboard wait time estimated as: `Baseline - Task Execution Time`.")
    lines.append("This avoids the high overhead of directly profiling scoreboard_wait.")
    lines.append("")

    lines.append("| Scheduler | Baseline (none) | Task Exec E2E | Est. Scoreboard Wait | SB Wait % |")
    lines.append("|-----------|-----------------|---------------|----------------------|-----------|")

    for scheduler in profile_results:
        baseline = profile_results[scheduler].get("none", ProfileResult()).avg_latency_ms
        task_e2e = profile_results[scheduler].get("task_execution", ProfileResult()).end_to_end_ms
        # Estimated scoreboard wait = baseline - task execution time
        est_sb_wait = baseline - task_e2e if baseline > task_e2e else 0
        sb_pct = (est_sb_wait / baseline * 100) if baseline > 0 else 0
        lines.append(f"| {scheduler} | {baseline:.2f} ms | {task_e2e:.2f} ms | {est_sb_wait:.2f} ms | {sb_pct:.1f}% |")
    lines.append("")

    # =========================================================================
    # Section 6: Direct vs Estimated Scoreboard Wait Comparison
    # =========================================================================
    lines.append("## 6. Direct vs Estimated Scoreboard Wait Comparison")
    lines.append("")
    lines.append("Comparing direct profiling of scoreboard_wait vs estimation by subtraction.")
    lines.append("")

    lines.append("| Scheduler | Direct SB E2E | Est. SB (subtraction) | Difference |")
    lines.append("|-----------|---------------|----------------------|------------|")

    for scheduler in profile_results:
        baseline = profile_results[scheduler].get("none", ProfileResult()).avg_latency_ms
        task_e2e = profile_results[scheduler].get("task_execution", ProfileResult()).end_to_end_ms
        direct_sb = profile_results[scheduler].get("scoreboard_wait", ProfileResult()).end_to_end_ms
        est_sb = baseline - task_e2e if baseline > task_e2e else 0
        diff = direct_sb - est_sb if direct_sb > 0 else 0
        direct_str = f"{direct_sb:.2f} ms" if direct_sb > 0 else "N/A"
        diff_str = f"{diff:+.2f} ms" if direct_sb > 0 else "N/A"
        lines.append(f"| {scheduler} | {direct_str} | {est_sb:.2f} ms | {diff_str} |")
    lines.append("")

    # =========================================================================
    # Section 7: Profiling Overhead by Category
    # =========================================================================
    lines.append("## 7. Profiling Overhead by Category")
    lines.append("")
    lines.append("Latency overhead introduced by each profiling category relative to baseline.")
    lines.append("")

    lines.append("| Scheduler | none (baseline) | task_exec | sb_wait | all |")
    lines.append("|-----------|-----------------|-----------|---------|-----|")

    for scheduler in profile_results:
        baseline = profile_results[scheduler].get("none", ProfileResult()).avg_latency_ms
        task_lat = profile_results[scheduler].get("task_execution", ProfileResult()).avg_latency_ms
        sb_lat = profile_results[scheduler].get("scoreboard_wait", ProfileResult()).avg_latency_ms
        all_lat = profile_results[scheduler].get("all", ProfileResult()).avg_latency_ms

        task_str = f"{task_lat:.2f}" if task_lat > 0 else "N/A"
        sb_str = f"{sb_lat:.2f}" if sb_lat > 0 else "N/A"
        all_str = f"{all_lat:.2f}" if all_lat > 0 else "N/A"
        lines.append(f"| {scheduler} | {baseline:.2f} ms | {task_str} ms | {sb_str} ms | {all_str} ms |")
    lines.append("")

    # =========================================================================
    # Section 8: Key Findings
    # =========================================================================
    lines.append("## 8. Key Findings")
    lines.append("")

    if best_scheduler:
        lines.append(f"1. **Best Scheduler:** `{best_scheduler}` with {best_latency:.2f} ms baseline latency")
        lines.append("")

    # Calculate average scoreboard wait percentage
    sb_pcts = []
    for scheduler in profile_results:
        baseline = profile_results[scheduler].get("none", ProfileResult()).avg_latency_ms
        task_e2e = profile_results[scheduler].get("task_execution", ProfileResult()).end_to_end_ms
        if baseline > 0 and task_e2e > 0:
            est_sb_wait = baseline - task_e2e if baseline > task_e2e else 0
            sb_pcts.append(est_sb_wait / baseline * 100)
    avg_sb_pct = sum(sb_pcts) / len(sb_pcts) if sb_pcts else 0

    lines.append("2. **Synchronization Overhead:**")
    lines.append(f"   - Estimated scoreboard wait: ~{avg_sb_pct:.0f}% of total time")
    lines.append("   - Calculated as: `Baseline - Task Execution Time`")
    lines.append("   - This represents dependency waiting, not useful compute")
    lines.append("")

    lines.append("3. **Methodology:**")
    lines.append("   - `none` profiling: Baseline latency (profiler enabled, no events)")
    lines.append("   - `task_execution` profiling: Only task execution is profiled")
    lines.append("   - Scoreboard wait calculated by subtraction to avoid high profiling overhead")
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
    print(f"  Categories: {args.categories}", file=sys.stderr)
    print(f"=" * 60, file=sys.stderr)
    print("", file=sys.stderr)

    # Run profiling for each scheduler and category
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

    # Generate report
    report = generate_report(profile_results, args)

    if args.output:
        with open(args.output, "w") as f:
            f.write(report)
        print(f"Report written to: {args.output}", file=sys.stderr)
    else:
        print(report)


if __name__ == "__main__":
    main()
