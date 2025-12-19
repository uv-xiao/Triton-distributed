# MegaTritonKernel

MegaTritonKernel is a fused kernel framework that combines multiple transformer operations into a single persistent kernel, reducing kernel launch overhead and enabling better scheduling of GPU resources.

## Features

- **Task-based Scheduling**: Supports multiple scheduling strategies (round_robin, zig_zag, dynamic)
- **Fine-grained Profiling**: Detailed breakdown of compute, communication, and synchronization overhead
- **Flexible AllReduce**: Supports both multicast (NVLS) and non-multicast (two_shot) allreduce methods

## Profiling

The profiling framework provides detailed analysis of kernel execution, including:

- **Compute Time**: GEMM, attention operations
- **Activation Time**: SiLU, RMSNorm, elementwise operations
- **Communication Time**: AllReduce, barrier synchronization
- **Schedule Time**: Task fetching from work queue
- **Synchronization Time**: Scoreboard dependency waiting

### Prerequisites

For Perfetto trace export (optional), install `tg4perfetto`:
```bash
pip install tg4perfetto
```

Profiling runs without this dependency, but trace files won't be generated when using `--dump_trace`.

### Running the Profiler

#### Single Scheduler Profiling

Profile with a specific scheduling strategy:

```bash
# Round-robin scheduler
HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo NVSHMEM_DISABLE_CUDA_VMM=0 \
NVSHMEM_SYMMETRIC_SIZE=16000000000 \
bash ./scripts/launch.sh --nproc_per_node=8 \
python/triton_dist/mega_triton_kernel/test/models/profile_qwen3.py \
--model Qwen/Qwen3-32B --seq_len 512 --scheduler round_robin \
--mega_allreduce_method two_shot

# Zig-zag scheduler
HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo NVSHMEM_DISABLE_CUDA_VMM=0 \
NVSHMEM_SYMMETRIC_SIZE=16000000000 \
bash ./scripts/launch.sh --nproc_per_node=8 \
python/triton_dist/mega_triton_kernel/test/models/profile_qwen3.py \
--model Qwen/Qwen3-32B --seq_len 512 --scheduler zig_zag \
--mega_allreduce_method two_shot

# Dynamic (runtime) scheduler
HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo NVSHMEM_DISABLE_CUDA_VMM=0 \
NVSHMEM_SYMMETRIC_SIZE=16000000000 \
bash ./scripts/launch.sh --nproc_per_node=8 \
python/triton_dist/mega_triton_kernel/test/models/profile_qwen3.py \
--model Qwen/Qwen3-32B --seq_len 512 --scheduler dynamic \
--mega_allreduce_method two_shot
```

**Environment Variables:**
- `HF_HUB_OFFLINE=1`: Use cached HuggingFace models (offline mode)
- `NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo`: Network interface for NVSHMEM bootstrap (use `lo` for single-node, `eth0` or appropriate interface for multi-node)
- `NVSHMEM_DISABLE_CUDA_VMM=0`: Enable CUDA Virtual Memory Management
- `NVSHMEM_SYMMETRIC_SIZE=16000000000`: NVSHMEM symmetric heap size (16GB, required for Qwen3-32B with seq_len=512)

#### Compare All Schedulers

Run a comparison of all scheduling strategies:

```bash
HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo NVSHMEM_DISABLE_CUDA_VMM=0 \
NVSHMEM_SYMMETRIC_SIZE=16000000000 \
bash ./scripts/launch.sh --nproc_per_node=8 \
python/triton_dist/mega_triton_kernel/test/models/profile_qwen3.py \
--model Qwen/Qwen3-32B --seq_len 512 --compare_all \
--mega_allreduce_method two_shot
```

This will run profiling for all three schedulers (round_robin, zig_zag, dynamic) and output a comparison table.

#### Dump Perfetto Traces

Generate trace files for visualization in Perfetto UI:

```bash
HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo NVSHMEM_DISABLE_CUDA_VMM=0 \
NVSHMEM_SYMMETRIC_SIZE=16000000000 \
bash ./scripts/launch.sh --nproc_per_node=8 \
python/triton_dist/mega_triton_kernel/test/models/profile_qwen3.py \
--model Qwen/Qwen3-32B --seq_len 512 --scheduler round_robin \
--mega_allreduce_method two_shot --dump_trace --profile_dir ./prof
```

Trace files will be saved to:
- **Per-rank traces**: `./prof/MEGA_KERNEL_ROUND_ROBIN_RANK_0.perfetto-trace`, `RANK_1.perfetto-trace`, etc.

All traces can be viewed at [ui.perfetto.dev](https://ui.perfetto.dev/).

**Note**: Requires `tg4perfetto` to be installed. If not available, profiling will still run but traces won't be exported.

#### Debugging and Correctness Verification

Verify that the megakernel produces correct output:

```bash
HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo NVSHMEM_DISABLE_CUDA_VMM=0 \
NVSHMEM_SYMMETRIC_SIZE=16000000000 \
bash ./scripts/launch.sh --nproc_per_node=8 \
python/triton_dist/mega_triton_kernel/test/models/profile_qwen3.py \
--model Qwen/Qwen3-32B --seq_len 512 --scheduler round_robin \
--mega_allreduce_method two_shot --debug_correctness
```

This checks for:
- NaN or Inf values in output
- Unreasonably large values (>1e6)
- All-zero outputs
- Very low output variance

#### Detailed Scheduling Analysis

Get in-depth analysis of scheduling overhead:

```bash
HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo NVSHMEM_DISABLE_CUDA_VMM=0 \
NVSHMEM_SYMMETRIC_SIZE=16000000000 \
bash ./scripts/launch.sh --nproc_per_node=8 \
python/triton_dist/mega_triton_kernel/test/models/profile_qwen3.py \
--model Qwen/Qwen3-32B --seq_len 512 --scheduler round_robin \
--mega_allreduce_method two_shot --debug_scheduling
```

This provides:
- **GPU-Level Task Execution Statistics**: Shows how many times each task type was executed and which SMs ran them
- **Task Execution Validation**: Verifies that all scheduled tasks were executed correctly
- **Scoreboard Wait Statistics**: Average, median, max, min, and std dev of dependency wait times
- **Per-SM Sync Wait Distribution**: Which SMs are waiting the longest
- **Task Fetch Statistics**: Time spent loading tasks from work queue
- **Work Queue Atomic Statistics**: Time spent on atomic operations (for dynamic scheduler)
- **Idle Gap Analysis**: Gaps between tasks indicating scheduling inefficiencies
- **Top Longest Sync Waits**: Identifies the most problematic dependency waits

#### Verbose Debugging

For complete debugging output including task timeline:

```bash
HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo NVSHMEM_DISABLE_CUDA_VMM=0 \
NVSHMEM_SYMMETRIC_SIZE=16000000000 \
bash ./scripts/launch.sh --nproc_per_node=8 \
python/triton_dist/mega_triton_kernel/test/models/profile_qwen3.py \
--model Qwen/Qwen3-32B --seq_len 512 --scheduler round_robin \
--mega_allreduce_method two_shot --debug_verbose
```

This adds:
- **Work Queue Distribution**: Task distribution analysis across SMs
- **Dependency Statistics**: Analysis of task dependencies
- **Task Timeline**: Execution timeline for SM 0 and the last SM (first 20 tasks each) to help identify load imbalance

### Profiler Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `Qwen/Qwen3-32B` | HuggingFace model name |
| `--seq_len` | `128` | Sequence length |
| `--scheduler` | `round_robin` | Scheduling strategy: `round_robin`, `zig_zag`, `dynamic` |
| `--compare_all` | `False` | Compare all scheduling strategies |
| `--mega_allreduce_method` | `auto` | AllReduce method: `auto`, `two_shot`, `one_shot`, `one_shot_multimem`, `two_shot_multimem` |
| `--dump_trace` | `False` | Dump Perfetto trace files |
| `--profile_dir` | `./prof` | Directory to save profiling traces |
| `--warmup` | `10` | Warmup iterations |
| `--iters` | `20` | Performance measurement iterations |
| `--debug_correctness` | `False` | Verify megakernel output for correctness (NaN, Inf, magnitude checks) |
| `--debug_scheduling` | `False` | Enable detailed scheduling overhead analysis |
| `--debug_verbose` | `False` | Enable verbose debug output including task timeline |

### Profiler Output

The profiler outputs a detailed report including task statistics and performance breakdown:

```
======================================================================
MegaKernel Task Statistics
======================================================================
Total tasks in megakernel: 23460
  AddTask: 1280
  AllReduceTwoShotTask: 640
  AttnCombineTask: 512
  AttnSplitTask: 2048
  LinearTask: 1187
  MLPFC1Task: 6400
  MLPFC2Task: 5120
  OProjTask: 2560
  QKNormRopeUpdateKVCacheTask: 576
  QKVProjTask: 1280
  RMSNormTask: 129
  SiLUMulUpTask: 1600
======================================================================

======================================================================
Profiling Report - Scheduler: round_robin (Rank 0)
======================================================================
End-to-End Time:           8.754 ms
SM Activity:              16.58 %

Average Time per SM (ms):
  Compute (GEMM):          1.328 ms
  Activation:              0.021 ms
  Norm/RoPE:               0.007 ms
  Communication:           0.096 ms
  Schedule (fetch):        0.047 ms
  Synchronization:         7.244 ms
  Other:                   0.000 ms

Scheduling Overhead Breakdown (avg per SM):
  Scoreboard Wait:         7.244 ms (99.4%)
  Task Fetch:              0.042 ms (0.5%)
  Scoreboard Release:      0.003 ms (0.0%)
  WQ Atomic Add:           0.000 ms (0.0%)
  Task Dispatch:           0.000 ms (0.0%)
  Total Overhead:          7.291 ms

Operation Counts:
  Sync waits:              23460
  Task fetches:            23460
  Avg fetch time:           0.24 us
  Avg wait time:           40.66 us

Detailed Task Breakdown (total across all SMs, ms):
  scoreboard_wait_deps          :    956.165 ms
  MLPFC1Task                    :     94.942 ms
  MLPFC2Task                    :     46.226 ms
  OProjTask                     :     14.078 ms
  ...
======================================================================

Average Latency (round_robin): 12.828 ms
```

**Key Metrics:**
- **SM Activity**: Percentage of SM time spent on useful work vs waiting. Low values (~17%) indicate high synchronization overhead.
  - Formula: `SM Activity = total_active_time / (max_block_time * num_sms)`
  - This measures GPU utilization - what fraction of total GPU capacity is used for useful work
- **Synchronization Time**: Time spent waiting on task dependencies (scoreboard_wait_deps). Dominates in round_robin scheduler.
- **Compute Time**: Actual GEMM/matrix multiplication time. Memory-bound for decode workloads.
- **Task Counts**: For Qwen3-32B (64 layers), expect ~23,000 total tasks with 100+ tiles per MLP layer.
- **Load Imbalance**: Difference between fastest and slowest SM execution times. Higher values indicate poor load balancing.

### SM Utilization Analysis

The profiler automatically analyzes **temporal SM utilization** to understand why SM activity is low. This analysis breaks down execution time by how many SMs are active at each moment:

```
======================================================================
SM Utilization Analysis (Rank 0)
======================================================================

Time Breakdown by SM Utilization Level:
  Total execution time: 8.754 ms

  High utilization (>80% SMs active):
    Time: 0.234 ms (2.7%)

  Medium utilization (50-80% SMs active):
    Time: 1.456 ms (16.6%)

  Low utilization (10-50% SMs active):
    Time: 3.123 ms (35.7%)

  Very low utilization (<10% SMs active):
    Time: 3.941 ms (45.0%)

Overall SM Utilization Statistics:
  Mean utilization:     23.45%
  Median utilization:   18.32%
  Max utilization:      95.23%
  Std dev:              21.34%

Compute-Only SM Utilization Statistics:
  Mean compute util:    19.39%
  Median compute util:  14.25%
  Max compute util:     87.12%

Utilization Distribution (time spent at each level):
  0-10%  : ################################                  45.2%
  10-20% : ##############                                    28.1%
  20-30% : ######                                            12.3%
  30-40% : ###                                                6.8%
  40-50% : ##                                                 4.2%
  50-60% : #                                                  2.1%
  60-70% :                                                    0.8%
  70-80% :                                                    0.3%
  80-90% :                                                    0.1%
  90-100%:                                                    0.1%
======================================================================
```

**What This Analysis Shows:**
- **Time Breakdown**: How much time is spent at different parallelism levels
  - If most time is in "Very low utilization", you have poor task parallelism
  - If most time is in "High utilization", your scheduler is working well
- **Mean vs Median Utilization**:
  - Large gap indicates skewed distribution (some periods very busy, most periods idle)
  - Values close together indicate consistent utilization
- **Utilization Distribution Histogram**: Visual representation of where time is spent
  - Top-heavy (most time at 0-20%): Poor parallelism, dependency bottlenecks
  - Bottom-heavy (most time at 80-100%): Good parallelism, well-scheduled

**Common Issues Identified:**
- **45% time at <10% utilization**: Indicates excessive serialization or dependency chains
- **Low mean utilization (23%)**: Suggests workload has insufficient parallelism or poor scheduling
- **High std dev**: Indicates bursty execution with periods of high/low activity

### Dependency & Task Execution Analysis

The profiler also identifies potential bottleneck tasks:

```
======================================================================
Dependency & Task Execution Analysis (Rank 0)
======================================================================

Task Execution Time Statistics (average per task):
Task Name                           Count  Avg Time  Total Time
----------------------------------------------------------------------
MLPFC1Task                           6400    14.83us     94.942ms (45.2%)
MLPFC2Task                           5120     9.03us     46.226ms (22.0%)
OProjTask                            2560     5.50us     14.078ms (6.7%)
QKVProjTask                          1280     4.21us      5.389ms (2.6%)
...

Potential Bottleneck Tasks (long-running, low count):
Task Name                           Count  Avg Time     Max Time
----------------------------------------------------------------------
AllReduceTwoShotTask                    8   1245.67us   1567.89us
RMSNormTask                           129    156.23us    234.56us
(No obvious bottleneck tasks found)
======================================================================
```

**How to Use This:**
- **Task Execution Time Statistics**: Shows which tasks consume the most time
  - Use this to identify optimization targets (tasks with high total time)
  - Compare count vs total time to find tasks that should be parallelized
- **Potential Bottleneck Tasks**: Long-running tasks with few instances that may serialize execution
  - These tasks may create synchronization points where all other SMs wait
  - Consider splitting these tasks or overlapping them with other work

### Detailed Scheduling Analysis Output

When using `--debug_scheduling`, additional analysis is provided:

```
======================================================================
Detailed Scheduling Analysis (Rank 0)
======================================================================

GPU-Level Task Execution Statistics:
Task Name                           Count    # SMs     SM Coverage
----------------------------------------------------------------------
MLPFC1Task                           8192      132 132/132 (100%)
OProjTask                            2048      132 132/132 (100%)
QKVProjTask                          2048      132 132/132 (100%)
RMSNormTask                          4096      132 132/132 (100%)
AddTask                              4096      132 132/132 (100%)
...

Scoreboard Wait Statistics:
  Total waits:        23460
  Average wait:       40.66 us
  Median wait:        12.34 us
  Max wait:          856.23 us
  Min wait:            0.12 us
  Std dev:            67.89 us

  Per-SM Sync Wait (top 5 by total wait time):
    SM  42: total=12.345ms, count=178, avg=69.35us
    SM  87: total=11.234ms, count=178, avg=63.12us
    ...

Task Fetch Statistics:
  Total fetches:      23460
  Average fetch:        0.24 us
  Max fetch:            2.15 us
  Min fetch:            0.18 us

Top 10 Longest Sync Waits:
  1. SM  42, task #156: 856.23 us (after MLPFC1Task)
  2. SM  87, task #234: 743.12 us (after OProjTask)
  ...

Idle Gaps (>1us) Statistics:
  Total gaps:         1234
  Total idle time:    0.567 ms
  Average gap:        0.46 us
  Max gap:           15.23 us

  Top 5 Largest Gaps:
    1. SM  23: 15.23 us (RMSNormTask -> scoreboard_wait_deps)
    2. SM  56: 12.45 us (AddTask -> scoreboard_wait_deps)
    ...
======================================================================

======================================================================
Task Execution Validation
======================================================================

Expected vs Actual Task Counts:
  Expected total: 23460
  Actual total:   23460
  ✓ Total task count matches

Per-Task-Type Validation:
  ✓ AddTask                     : expected= 4096, actual= 4096
  ✓ MLPFC1Task                  : expected= 8192, actual= 8192
  ✓ OProjTask                   : expected= 2048, actual= 2048
  ✓ QKVProjTask                 : expected= 2048, actual= 2048
  ✓ RMSNormTask                 : expected= 4096, actual= 4096
  ...

======================================================================
✓ All task execution validation checks PASSED
======================================================================
```

This analysis helps identify:
- **Task Distribution**: Which tasks run on which SMs and how evenly work is distributed
- **Execution Correctness**: Whether all scheduled tasks were executed (useful for debugging scheduling bugs)
- **Synchronization Overhead**: Which SMs have the highest synchronization overhead
- **Dependency Bottlenecks**: Which task transitions cause the longest waits
- **Idle Time**: Where idle gaps occur in the execution pipeline

### Troubleshooting

#### Out of NVSHMEM Symmetric Heap Memory

**Error**: `RuntimeError: Buffer size (X bytes) exceeds available space (0 bytes) in symmetric heap`

**Solution**: Increase the symmetric heap size by setting the `NVSHMEM_SYMMETRIC_SIZE` environment variable:
```bash
HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo NVSHMEM_DISABLE_CUDA_VMM=0 \
NVSHMEM_SYMMETRIC_SIZE=32000000000 \
bash ./scripts/launch.sh --nproc_per_node=8 \
python/triton_dist/mega_triton_kernel/test/models/profile_qwen3.py \
--model Qwen/Qwen3-32B --seq_len 512 --scheduler round_robin \
--mega_allreduce_method two_shot
```

The default in `launch.sh` is 1GB. For Qwen3-32B with seq_len=512, use 16GB (16000000000). For larger models or longer sequences, you may need 32GB or more.

#### Missing tg4perfetto for Trace Export

**Error**: `ModuleNotFoundError: No module named 'tg4perfetto'`

**Solution**: Install the dependency:
```bash
pip install tg4perfetto
```

Or omit the `--dump_trace` flag to run profiling without trace export. The profiling report will still be generated.

#### Profiler Buffer Overflow

**Symptom**: Task execution validation shows significantly fewer tasks captured than expected (e.g., 68% coverage):
```
Expected vs Actual Task Counts:
  Expected total: 23460
  Actual total:   15972

  ⚠ WARNING: Only 68.1% of tasks were captured!
  This likely indicates profiler buffer overflow.
```

**Root Cause**: The profiler buffer is not large enough to capture all profiling events. Each task generates multiple profiling entries (task_fetch, scoreboard_wait_deps, actual execution, scoreboard_release, etc.).

**Solution**: The buffer size has been increased in recent versions (12x multiplier). If you still see this issue:

1. Check the debug log for buffer size:
   ```
   max_num_profile_slots = 3,716,160 (num_tasks=23,460, num_sms=132)
   ```

2. If needed, manually increase the multiplier in `python/triton_dist/mega_triton_kernel/models/model_builder.py:608`:
   ```python
   # Increase from 12 to 16 or higher
   max_num_profile_slots = (self.wq_tensor.shape[0] + 4) * self.device_prop.NUM_SMS * 16
   ```

**Note**: Larger buffers use more GPU memory. For very large models with many tasks, you may need to balance buffer size with available memory.

## Benchmarking

For performance benchmarking without detailed profiling:

```bash
HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo NVSHMEM_DISABLE_CUDA_VMM=0 \
NVSHMEM_SYMMETRIC_SIZE=16000000000 \
bash ./scripts/launch.sh --nproc_per_node=4 \
python/triton_dist/mega_triton_kernel/test/models/bench_qwen3.py \
--model Qwen/Qwen3-32B --seq_len 512 \
--allreduce_method two_shot --mega_allreduce_method two_shot
```

The benchmarking script measures end-to-end latency without the overhead of intra-kernel profiling.

## Scheduling Strategies

| Strategy | Description | SM Activity | Use Case |
|----------|-------------|-------------|----------|
| `round_robin` | Tasks assigned to SMs in round-robin order. Simple and predictable. | ~17% (high sync overhead) | Baseline/debugging |
| `zig_zag` | Tasks assigned in zig-zag pattern for better load balancing. | ~25-35% (improved) | Better performance |
| `dynamic` | Runtime dynamic assignment using atomics. Best load balancing. | ~40-50% (best) | Production use |

**Note**: Low SM activity in `round_robin` (~17%) is expected due to task dependencies causing synchronization overhead. This is not a bug - it demonstrates why better scheduling strategies are needed.

## AllReduce Methods

| Method | Description | Requirements |
|--------|-------------|--------------|
| `auto` | Automatically selects based on hardware support | - |
| `two_shot` | Non-multicast allreduce using symmetric memory | No multicast required |
| `one_shot` | Same as two_shot for megakernel | No multicast required |
| `one_shot_multimem` | Multicast-based allreduce | Requires NVLS support |
| `two_shot_multimem` | Multicast two-shot allreduce | Requires NVLS support |

For systems without multicast support (e.g., H200 NVL), use `two_shot` or `one_shot`.
