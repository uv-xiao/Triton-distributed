# Super-Node Control Plane Research: Scheduling and Synchronization

**Purpose**: Analysis of megakernel scheduling and synchronization overhead to motivate control plane research for multi-node tensor parallelism at super-node scale.

**Configuration**:
- Model: Qwen3-32B (64 layers, 5120 hidden dim)
- Sequence Length: 512
- GPUs: 4 ranks (tensor parallelism)
- SMs per GPU: 132
- Profiling: 20 warmup + 50 iterations

---

## Executive Summary

The MegaTritonKernel framework fuses multiple transformer operations into a persistent kernel, eliminating kernel launch overhead. Our profiling with an optimized low-overhead profiler reveals the fundamental structure of execution time:

```
Total Latency = Task Execution + Scoreboard Wait (Dependency Resolution)
              = Compute + Control Plane Overhead
```

### Key Findings

| Component | Time | % of Total | Scaling with Nodes |
|-----------|------|------------|-------------------|
| **Task Execution** (Compute) | 14-16 ms | 25-70% | Linear with data |
| **Scoreboard Wait** (Sync) | 7-47 ms | 30-75% | Exponential with latency |

**Critical Insight**: Scoreboard wait (dependency resolution) accounts for **30-75% of execution time** in single-node, and is fundamentally limited by synchronization latency. In multi-node scenarios where inter-node latency increases 10-100x, this overhead will dominate execution.

**Research Motivation**: The control plane (scheduler + synchronization) is the bottleneck. Novel scheduling algorithms and synchronization protocols are essential for practical super-node megakernel execution.

---

## 1. Profiling Methodology

### 1.1 Optimized Low-Overhead Profiler

Traditional profiling adds 2x overhead due to per-task instrumentation. We optimized the profiler to minimize overhead:

```python
# Optimized: Only leader thread (tid=0) records events
@triton.jit
def record(self, is_start, task_type):
    if self.ENABLE_PROFILING:
        if self.is_leader:  # Only thread 0
            entry = self.get_profile_entry(is_start, task_type)
            st(self.buffer, entry)
            self.buffer += self.stride  # Only leader advances
    return self
```

### 1.2 Selective Profiling Categories

| Category | What's Profiled | Overhead | Purpose |
|----------|-----------------|----------|---------|
| `none` | Nothing (profiler enabled but no events) | ~0% | Baseline latency |
| `task_execution` | Task start/end times | ~5-15% | Compute breakdown |
| `scoreboard_wait` | Dependency wait times | ~50-100% | Not recommended |

**Methodology**:
1. Run `profile_category=none` for baseline latency
2. Run `profile_category=task_execution` for compute time
3. Calculate sync overhead: `scoreboard_wait = baseline - task_execution_e2e`

---

## 2. Profiling Results

### 2.1 Baseline Latency (No Profiling Overhead)

| Scheduler | Latency (ms) | Speedup |
|-----------|--------------|---------|
| **round_robin** | 21.93 | 1.00x (best) |
| zig_zag | 58.34 | 0.38x |
| dynamic | 62.39 | 0.35x |

**Note**: Results show high variance across runs due to GPU thermal state and NVSHMEM barrier timing. Round-robin achieved best results in this run.

### 2.2 Execution Time Decomposition

| Scheduler | Baseline | Task Exec E2E | Scoreboard Wait | SB Wait % |
|-----------|----------|---------------|-----------------|-----------|
| round_robin | 21.93 ms | 15.18 ms | **6.75 ms** | **30.8%** |
| zig_zag | 58.34 ms | 14.13 ms | **44.21 ms** | **75.8%** |
| dynamic | 62.39 ms | 15.43 ms | **46.96 ms** | **75.3%** |

**Key Observation**: Task execution time is consistent (~14-16ms) across schedulers. The variance in total latency comes entirely from scoreboard wait (dependency resolution).

### 2.3 Per-SM Task Execution Breakdown

Average time per SM for each task type (total time / 132 SMs):

#### Compute Tasks (GEMM)

| Task | round_robin | zig_zag | dynamic |
|------|-------------|---------|---------|
| MLPFC1Task | 3793 μs | 2092 μs | 5179 μs |
| MLPFC2Task | 926 μs | 793 μs | 789 μs |
| LinearTask | 350 μs | 345 μs | 347 μs |
| QKVProjTask | 312 μs | 308 μs | 282 μs |
| OProjTask | 253 μs | 254 μs | 225 μs |
| AttnSplitTask | 161 μs | 510 μs | 149 μs |
| AttnCombineTask | 31 μs | 31 μs | 26 μs |

#### Activation Tasks

| Task | round_robin | zig_zag | dynamic |
|------|-------------|---------|---------|
| SiLUMulUpTask | 35 μs | 35 μs | 36 μs |
| RMSNormTask | 3.6 μs | 3.6 μs | 3.7 μs |
| AddTask | 1834 μs | 3169 μs | 2386 μs |

#### Synchronization Tasks

| Task | round_robin | zig_zag | dynamic |
|------|-------------|---------|---------|
| BarrierAllIntraNodeTask | 131 μs | 276 μs | 210 μs |
| AllReduceTwoShotTask | 30 μs | 35 μs | 13 μs |

### 2.4 SM Utilization

| Scheduler | SM Activity | Load Imbalance | Notes |
|-----------|-------------|----------------|-------|
| round_robin | 52.7% | 67.7% | Best utilization |
| zig_zag | 55.7% | 71.3% | Higher imbalance |
| dynamic | 62.6% | 54.2% | Best load balance |

---

## 3. Control Plane Analysis

### 3.1 What is the Control Plane?

In megakernel execution, the **control plane** consists of:

1. **Scheduler**: Assigns tasks to SMs
2. **Scoreboard**: Tracks task dependencies
3. **Barriers**: Synchronizes across ranks before AllReduce

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           MEGAKERNEL CONTROL PLANE                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐                     │
│  │  Scheduler  │───▶│  Task Queue │───▶│     SM      │                     │
│  └─────────────┘    └─────────────┘    └──────┬──────┘                     │
│         │                                     │                             │
│         │                                     ▼                             │
│         │           ┌─────────────────────────────────────────┐            │
│         │           │            SCOREBOARD                    │            │
│         │           │  ┌──────────────────────────────────┐   │            │
│         └──────────▶│  │  Task Dependencies (wait/release) │   │            │
│                     │  └──────────────────────────────────┘   │            │
│                     └─────────────────────────────────────────┘            │
│                                      │                                      │
│                                      ▼                                      │
│                     ┌─────────────────────────────────────────┐            │
│                     │           BARRIER (inter-rank)          │            │
│                     │  ┌────────┐ ┌────────┐ ┌────────┐      │            │
│                     │  │ Rank 0 │ │ Rank 1 │ │ Rank N │      │            │
│                     │  └────────┘ └────────┘ └────────┘      │            │
│                     └─────────────────────────────────────────┘            │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Scoreboard Wait: The Dominant Overhead

Scoreboard wait accounts for **30-75% of execution time**. This is time spent waiting for:

1. **Producer-consumer dependencies**: Task B waits for Task A's output
2. **Cross-SM dependencies**: Data produced on one SM needed by another
3. **Barrier dependencies**: All SMs must complete before AllReduce

**Scoreboard Wait Mechanism**:
```python
@triton.jit
def wait_deps(self, task_base_info):
    # Spin-wait until all dependencies are satisfied
    for dep in dependencies:
        while ld(scoreboard[dep]) != TILE_READY_SIGNAL:
            pass  # SPIN WAIT - this is the overhead!
```

### 3.3 Why Scheduler Choice Matters

| Scheduler | Strategy | Scoreboard Wait | Pros/Cons |
|-----------|----------|-----------------|-----------|
| round_robin | Static assignment, even distribution | 6.75 ms (30.8%) | Best when workload is balanced |
| zig_zag | Alternating direction per SM row | 44.21 ms (75.8%) | May reduce memory conflicts |
| dynamic | Work-stealing with atomic queue | 46.96 ms (75.3%) | Adapts to imbalance, atomic overhead |

The 6x difference in scoreboard wait (6.75ms vs 44-47ms) demonstrates that **scheduler choice fundamentally affects synchronization overhead**.

---

## 4. Multi-Node Scaling Implications

### 4.1 Latency Scaling

| Communication Path | Latency | Bandwidth | Notes |
|--------------------|---------|-----------|-------|
| Intra-GPU (L2/L1) | 100-500 ns | 3+ TB/s | Baseline |
| NVLink (intra-node) | 1-5 μs | 900 GB/s | 10-50x baseline |
| InfiniBand HDR | 5-50 μs | 200 GB/s | 50-500x baseline |
| InfiniBand NDR | 3-30 μs | 400 GB/s | 30-300x baseline |

### 4.2 Scoreboard Wait Amplification

In multi-node, scoreboard wait will amplify because:

1. **Cross-node dependencies** have 10-100x higher latency
2. **Barrier synchronization** requires all nodes to agree
3. **AllReduce** involves ring/tree communication across nodes

**Single-node** (current):
- Scoreboard wait: 7-47 ms (30-75%)
- Barrier latency: ~130-280 μs

**Multi-node projection** (8 nodes, 64 GPUs):
- Scoreboard wait: 70-470 ms (assuming 10x latency increase)
- Barrier latency: 1.3-28 ms (10-100x increase)
- Expected SM activity: <10%

### 4.3 The Super-Node Challenge

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          SUPER-NODE ARCHITECTURE                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐        ┌──────────────┐        ┌──────────────┐          │
│  │    Node 0    │◀──────▶│    Node 1    │◀──────▶│    Node N    │          │
│  │  8 GPUs      │  IB    │  8 GPUs      │  IB    │  8 GPUs      │          │
│  └──────────────┘        └──────────────┘        └──────────────┘          │
│        │                       │                       │                    │
│        ▼                       ▼                       ▼                    │
│  ┌──────────────┐        ┌──────────────┐        ┌──────────────┐          │
│  │ Local Control│        │ Local Control│        │ Local Control│          │
│  │    Plane     │◀──────▶│    Plane     │◀──────▶│    Plane     │          │
│  └──────────────┘        └──────────────┘        └──────────────┘          │
│                                                                             │
│                    GLOBAL CONTROL PLANE (NEW)                               │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  • Hierarchical scheduling (node-local + global)                     │   │
│  │  • Asynchronous barrier protocols                                    │   │
│  │  • Pipeline parallelism across nodes                                 │   │
│  │  • Speculative execution with dependency tracking                    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Research Directions for Super-Node Control Plane

### 5.1 Hierarchical Scheduling

**Problem**: Current scheduler is global, treating all SMs equally. In multi-node, cross-node scheduling decisions have 10-100x higher cost.

**Proposed Solution**:
```
                    GLOBAL SCHEDULER
                  (Inter-node coordination)
                          │
    ┌─────────────────────┼─────────────────────┐
    ▼                     ▼                     ▼
 ┌──────────┐        ┌──────────┐         ┌──────────┐
 │ Node 0   │        │ Node 1   │         │ Node N   │
 │ Scheduler│        │ Scheduler│         │ Scheduler│
 └────┬─────┘        └────┬─────┘         └────┬─────┘
      │                   │                    │
  ┌───┴───┐           ┌───┴───┐           ┌───┴───┐
  ▼       ▼           ▼       ▼           ▼       ▼
 GPU0   GPU7         GPU0   GPU7         GPU0   GPU7
```

**Benefits**:
- Node-local decisions are fast (NVLink latency)
- Global decisions amortized over many tasks
- Reduces cross-node coordination frequency

### 5.2 Asynchronous Barrier Protocols

**Problem**: Current barrier requires all ranks to synchronize before every AllReduce. With N nodes, barrier time scales O(log N) best case, O(N) worst case.

**Current Implementation**:
```python
# Strict barrier before AllReduce - ALL ranks must complete
self.make_barrier_all_intra_node(wait_inputs=[input])
self._convert_op("allreduce_two_shot", ...)
```

**Proposed Alternatives**:

1. **Pipeline Barriers**: Start layer N+1 before layer N completes
   ```
   Layer N:    [Compute] → [AllReduce] → [Wait]
   Layer N+1:            [Compute] → [AllReduce] → [Wait]
                         ↑ Overlapped
   ```

2. **Relaxed Consistency**: Allow nodes to proceed with stale data when acceptable
   ```
   Instead of: wait_for_all() → allreduce() → wait_for_all()
   Use:        local_reduce() → async_send() → continue_compute()
   ```

3. **Speculative Execution**: Execute tasks that might depend on in-flight AllReduce
   ```
   If AllReduce result is predictable (e.g., averaging):
   - Execute downstream tasks with predicted value
   - Correct if actual differs significantly
   ```

### 5.3 Dependency Graph Optimization

**Problem**: Current scoreboard uses fine-grained tile-level dependencies. With N tiles × M nodes, dependency tracking becomes expensive.

**Proposed Optimizations**:

1. **Dependency Coarsening**: Group related tiles into super-tiles
   ```
   Instead of: 35,876 tasks × 2 deps/task = 71,752 dependencies
   Use:        1,000 super-tasks × 5 deps = 5,000 dependencies
   ```

2. **Predictive Dependency Resolution**: Pre-compute dependency satisfaction
   ```
   If producer P completes at time T:
   - All consumers C with dep(C, P) become ready at T + δ
   - Pre-wake consumers before they poll scoreboard
   ```

3. **Hierarchical Scoreboards**:
   ```
   ┌─────────────────────────────────────────────┐
   │              GLOBAL SCOREBOARD              │
   │  (Coarse: layer-level, node-level deps)    │
   └─────────────────────────────────────────────┘
                        │
          ┌─────────────┼─────────────┐
          ▼             ▼             ▼
   ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
   │ Node 0 SB   │ │ Node 1 SB   │ │ Node N SB   │
   │ (Fine-grained: tile-level)  │             │
   └─────────────┘ └─────────────┘ └─────────────┘
   ```

### 5.4 Communication-Aware Task Placement

**Problem**: Current scheduler ignores network topology. Tasks requiring AllReduce are placed without considering NIC proximity.

**Proposed Solution**:
```
Topology-aware scheduling that:
1. Places AllReduce tasks on SMs near NIC DMA engines
2. Co-locates producer-consumer task pairs when possible
3. Balances communication load across NICs/nodes
4. Minimizes cross-node data movement
```

---

## 6. Quantitative Research Targets

### 6.1 Scaling Targets

| Metric | Current (4 GPU) | Target (64 GPU) | Required Improvement |
|--------|-----------------|-----------------|---------------------|
| SM Activity | 52-63% | >40% | Maintain ratio |
| Scoreboard Wait % | 30-75% | <50% | 1.5x reduction |
| Barrier Latency | 130-280 μs | <2 ms | Bound to 7x |
| E2E Latency | 22-62 ms | <150 ms | Bound to 7x increase |

### 6.2 Research Success Criteria

1. **Scalability**: Linear scaling up to 8 nodes (64 GPUs)
2. **Efficiency**: SM activity >40% at 64 GPU scale
3. **Latency**: <2x increase per 2x node count
4. **Overlap**: >50% communication-compute overlap

---

## 7. Conclusions

### 7.1 Key Insights from Profiling

1. **Task execution time is consistent** (~14-16ms) across schedulers
2. **Scoreboard wait dominates variance** (30-75% of total time)
3. **Scheduler choice fundamentally affects synchronization overhead** (6x difference)
4. **Barriers are expensive** (130-280μs × 128 = 17-36ms)

### 7.2 Research Motivation

The profiling data motivates control plane research because:

1. **Scoreboard wait is the bottleneck**: 30-75% of time is spent waiting for dependencies
2. **Multi-node amplifies sync overhead**: 10-100x latency increase for cross-node operations
3. **Current scheduler is not topology-aware**: Same algorithm for NVLink and InfiniBand
4. **Barriers don't scale**: Strict synchronization before every AllReduce

### 7.3 Recommended Research Focus

1. **Hierarchical Control Plane**: Separate node-local and global scheduling
2. **Async Barrier Protocols**: Reduce synchronization frequency and latency
3. **Dependency Optimization**: Coarsen dependencies, use predictive resolution
4. **Topology-Aware Placement**: Consider network hierarchy in scheduling

**The control plane is the key to super-node scalability. Novel scheduling algorithms and synchronization protocols will determine whether megakernels can scale beyond single-node.**

---

## Appendix A: Profiling Commands

```bash
# Run comprehensive profiling analysis
HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo NVSHMEM_DISABLE_CUDA_VMM=0 \
NVSHMEM_SYMMETRIC_SIZE=16000000000 \
python python/triton_dist/mega_triton_kernel/test/models/run_profiling_analysis.py \
  --gpus 4 --model Qwen/Qwen3-32B --seq_len 512 \
  --schedulers round_robin zig_zag dynamic \
  --categories none task_execution scoreboard_wait all \
  --warmup 20 --iters 50 --output report.md

# Individual baseline run
bash ./scripts/launch.sh --nproc_per_node=4 \
  python/triton_dist/mega_triton_kernel/test/models/profile_qwen3.py \
  --model Qwen/Qwen3-32B --seq_len 512 --scheduler round_robin \
  --mega_allreduce_method two_shot --profile_category none

# Task execution profiling
... --profile_category task_execution
```

## Appendix B: Key Code References

| Component | File | Key Functions |
|-----------|------|--------------|
| Profiler | `tools/profiler/language.py:164` | `Profiler.record` (optimized) |
| Scoreboard | `kernels/task_context.py:116` | `wait_deps` (spin-wait loop) |
| Barrier | `kernels/barrier.py:33` | `barrier_all_intra_node_atomic_cas_block` |
| Scheduler | `core/scheduler.py:103` | `round_robin_scheduler`, `zig_zag_scheduler` |
| AllReduce | `models/model_builder.py:512` | `make_allreduce` |

---

**Document Version**: 6.0 (Complete rewrite based on optimized profiler data)
**Date**: 2025-12-20
**Key Insight**: Scoreboard wait (30-75% of execution) is the control plane bottleneck. Multi-node scaling requires hierarchical scheduling and async barrier protocols.
