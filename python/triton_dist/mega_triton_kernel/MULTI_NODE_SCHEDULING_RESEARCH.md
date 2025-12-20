# Multi-Node Scheduling Research Motivation

**Purpose**: Analysis of megakernel scheduling overhead and its implications for multi-node tensor parallelism.

**Configuration**:
- Model: Qwen3-32B (64 layers)
- Sequence Length: 512
- GPUs: 4 ranks (tensor parallelism)
- SMs per GPU: 132

---

## Executive Summary

The MegaTritonKernel framework fuses multiple transformer operations into a persistent kernel to reduce kernel launch overhead. However, our profiling reveals that **scheduling overhead dominates execution time** (82-93%), primarily due to:

1. **Scoreboard dependency waiting** (99.6-99.9% of scheduling overhead)
2. **Barrier synchronization at AllReduce boundaries** (128 barriers per forward pass)
3. **Atomic contention in dynamic scheduling** (0.4% overhead, but creates serialization)

These overheads, already significant within a single node, will **amplify dramatically in multi-node scenarios** where inter-node communication latency increases 10-100x.

---

## 1. Profiling Results Summary

### 1.1 Scheduler Comparison (4 GPUs, Qwen3-32B, seq_len=512)

| Metric | Round-Robin | Zig-Zag | Dynamic |
|--------|-------------|---------|---------|
| **End-to-End Time** | 76.587 ms | 23.378 ms | 55.264 ms |
| **SM Activity** | 6.84% | 17.52% | 10.71% |
| **Scoreboard Wait** | 71.206 ms | 19.222 ms | 49.116 ms |
| **Sync Overhead %** | 93.0% | 82.2% | 88.9% |
| **Avg Latency** | 63.646 ms | 30.643 ms | 56.797 ms |
| **Speedup vs RR** | 1.0x | **3.28x** | 1.39x |

**Key Finding**: Zig-zag scheduling achieves the best performance (3.28x faster than round-robin) due to reduced dependency chain lengths.

### 1.2 Detailed Overhead Breakdown

#### Round-Robin Scheduler
```
Scheduling Overhead Breakdown (avg per SM):
  Scoreboard Wait:        71.206 ms (99.8%)
  Task Fetch:              0.118 ms (0.2%)
  Total Overhead:         71.324 ms

Scoreboard Wait Statistics:
  Average wait:       261.99 us
  Median wait:         21.71 us
  Max wait:          6810.37 us
  Std dev:            826.33 us
```

#### Zig-Zag Scheduler
```
Scheduling Overhead Breakdown (avg per SM):
  Scoreboard Wait:        19.222 ms (99.9%)
  Task Fetch:              0.027 ms (0.1%)
  Total Overhead:         19.249 ms

Scoreboard Wait Statistics:
  Average wait:        70.72 us
  Median wait:         21.57 us
  Max wait:          2678.72 us
  Std dev:            269.31 us
```

#### Dynamic Scheduler
```
Scheduling Overhead Breakdown (avg per SM):
  Scoreboard Wait:        49.116 ms (99.6%)
  WQ Atomic Add:           0.203 ms (0.4%)
  Task Fetch:              0.019 ms (0.0%)
  Total Overhead:         49.338 ms

Scoreboard Wait Statistics:
  Average wait:       180.71 us
  Median wait:         16.93 us
  Max wait:          4630.21 us
  Std dev:            657.62 us
```

### 1.3 Barrier Task Analysis

| Scheduler | Barrier Count | Avg Barrier Time | Total Barrier Time | % of Compute |
|-----------|---------------|------------------|-------------------|--------------|
| Round-Robin | 128 | 502.50 μs | 64.320 ms | 9.3% |
| Zig-Zag | 128 | 100.36 μs | 12.846 ms | 2.4% |
| Dynamic | 128 | 323.16 μs | 41.365 ms | 5.3% |

**Observation**: Barrier tasks represent only 0.36% of total tasks (128/35876) but consume 2.4-9.3% of execution time.

---

## 2. Task Distribution Analysis

### 2.1 Task Breakdown (35,876 total tasks)

| Task Type | Count | Avg Time | Total Time | % of Compute |
|-----------|-------|----------|------------|--------------|
| MLPFC1Task | 12,800 | 21-27 μs | 273-349 ms | 41-50% |
| MLPFC2Task | 5,120 | 20-29 μs | 105-151 ms | 19-22% |
| QKVProjTask | 2,560 | 15-66 μs | 41-169 ms | 6-22% |
| OProjTask | 2,560 | 12-24 μs | 30-61 ms | 6-9% |
| AttnSplitTask | 4,096 | 4-6 μs | 16-23 ms | 3% |
| LinearTask | 1,187 | 38-40 μs | 46 ms | 6-9% |
| BarrierAllIntraNodeTask | 128 | 100-503 μs | 13-64 ms | 2-9% |
| SiLUMulUpTask | 3,200 | 1.4-1.6 μs | 4-5 ms | <1% |
| AllReduceTwoShotTask | 640 | 2.4-6.5 μs | 1.5-4 ms | <1% |
| Other | ~4,000 | various | ~15 ms | <3% |

### 2.2 Dependency Statistics

| Scheduler | Total Deps | Avg Deps/Task | Max Deps | Tasks with 0 Deps |
|-----------|------------|---------------|----------|-------------------|
| Round-Robin | 31,738 | 0.88 | 2 | 5,408 (15.1%) |
| Zig-Zag | 29,499 | 0.82 | 2 | 7,617 (21.2%) |
| Dynamic | 46,361 | 1.29 | 3 | 1 (0.0%) |

**Insight**: Zig-zag has more tasks with zero dependencies (21.2%), enabling more parallelism.

---

## 3. Synchronization Architecture

### 3.1 Layer Execution Flow

Each transformer layer follows this pattern:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        TRANSFORMER LAYER (64 layers total)                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  RMSNorm → QKV Proj → QK Norm/RoPE → Flash Attn → O Proj                   │
│                                                       │                     │
│                            ┌──────────────────────────┘                     │
│                            ▼                                                │
│                   ╔════════════════════╗                                    │
│                   ║ BARRIER (pre-AR)   ║  ← 128 barriers total              │
│                   ╚════════════════════╝    (2 per layer × 64 layers)       │
│                            │                                                │
│                            ▼                                                │
│                   ╔════════════════════╗                                    │
│                   ║ AllReduce (Attn)   ║  ← 640 AllReduce tasks             │
│                   ╚════════════════════╝                                    │
│                            │                                                │
│                            ▼                                                │
│                   Add → RMSNorm → FC1 → SiLU → FC2                         │
│                                               │                             │
│                            ┌──────────────────┘                             │
│                            ▼                                                │
│                   ╔════════════════════╗                                    │
│                   ║ BARRIER (pre-AR)   ║                                    │
│                   ╚════════════════════╝                                    │
│                            │                                                │
│                            ▼                                                │
│                   ╔════════════════════╗                                    │
│                   ║ AllReduce (MLP)    ║                                    │
│                   ╚════════════════════╝                                    │
│                            │                                                │
│                            ▼                                                │
│                         Add                                                 │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Why Barriers Are Required

**Code Path** (`model_builder.py:537-549`):
```python
def make_allreduce(self, input, output, double_input_buffer=False):
    # BARRIER before AllReduce - ensures all ranks have produced their partial results
    self.make_barrier_all_intra_node(wait_inputs=[input], layer_id=layer_id)

    # AllReduce operation
    self._convert_op("allreduce_two_shot", layer_id, [[input], [output]], extra_params)

    # Optional post-barrier (skipped with double_input_buffer=True)
    if not double_input_buffer:
        self.make_barrier_all_intra_node(wait_inputs=[output], layer_id=layer_id)
```

**Barrier Implementation** (`barrier.py:33-46`):
```python
@triton.jit
def barrier_all_intra_node_atomic_cas_block(local_rank, local_world_size, symm_flag_ptr):
    thread_idx = tid(0)
    if thread_idx < local_world_size:
        # Signal readiness to all other ranks
        remote_ptr = dl.symm_at(symm_flag_ptr + local_rank, thread_idx)
        while atomic_cas(remote_ptr, 0, 1, "sys", "release") != 0:
            pass  # Spin until remote accepts

    if thread_idx < local_world_size:
        # Wait for all other ranks to signal
        while (atomic_cas(symm_flag_ptr + thread_idx, 1, 0, "sys", "acquire") != 1):
            pass  # Spin until all signals received
    __syncthreads()
```

### 3.3 Scoreboard Mechanism

**Dependency Waiting** (`task_context.py:116-141`):
```python
@triton.jit
def wait_deps(self, task_base_info):
    for t in range(entry_start + warp_id, entry_end, num_warps()):
        l = ld(self.task_deps_ptr + t * self.INT_PER_DEPS + 0)
        r = ld(self.task_deps_ptr + t * self.INT_PER_DEPS + 1)
        sb_wait_base_ptr = self.scoreboard_table + l
        for i in range(lane_id, r - l, self.WARP_SIZE):
            # SPIN-WAIT until tile is ready
            while ld(sb_wait_base_ptr + i, scope="gpu", semantic="acquire") != TILE_READY_SIGNAL:
                pass
    __syncthreads()
```

---

## 4. Bottleneck Analysis

### 4.1 Longest Sync Waits (Round-Robin)

| Rank | SM | Task # | Wait Time | After |
|------|-----|--------|-----------|-------|
| 1 | SM 4 | #658 | 6,810.37 μs | task_fetch |
| 2 | SM 5 | #658 | 6,810.37 μs | task_fetch |
| 3 | SM 3 | #658 | 6,810.34 μs | task_fetch |
| 4 | SM 6 | #658 | 6,810.34 μs | task_fetch |
| 5 | SM 7 | #658 | 6,810.30 μs | task_fetch |

**Pattern**: Multiple SMs waiting 6.8 ms at task #658 - this is a barrier synchronization point.

### 4.2 Barrier Task Granularity Problem

The barrier task creates only 1 tile:
```python
# barrier.py:87
num_tiles = 1
```

This means:
- Only **1 SM** executes the actual barrier logic
- **131 other SMs** must wait via scoreboard dependencies
- The barrier's single-tile dependency forces serialization across all SMs

### 4.3 Dynamic Scheduler Atomic Contention

```
Work Queue Atomic Add Statistics:
  Total atomic ops:   36,008
  Average atomic:     0.74 us
  Max atomic:         463.74 us    ← Contention spike
  Total atomic time:  26.788 ms
```

Near barriers, all 132 SMs complete simultaneously and race for the next task, causing atomic serialization.

---

## 5. Multi-Node Scaling Projections

### 5.1 Latency Scaling

| Path | Latency | Bandwidth |
|------|---------|-----------|
| Intra-GPU (L2/L1) | 100-500 ns | 3+ TB/s |
| NVLink (intra-node) | 1-5 μs | 900 GB/s |
| InfiniBand HDR | 5-50 μs | 200 GB/s |
| InfiniBand NDR | 3-30 μs | 400 GB/s |

### 5.2 Barrier Overhead Projection

**Current (4 GPUs, single node)**:
- Best barrier time: 100.36 μs (zig-zag)
- 128 barriers × 100 μs = **12.8 ms total barrier overhead**

**Projected (64 GPUs, 8 nodes)**:
- Inter-node barrier: 500-5000 μs (10-100x increase)
- 128 barriers × 500 μs = **64 ms barrier overhead** (minimum)
- With straggler effects: **128-640 ms** (5-50x increase)

### 5.3 AllReduce Bandwidth Impact

For Qwen3-32B AllReduce:
- Data per AllReduce: 5120 × 2 bytes × 512 = **5.2 MB**
- 2 AllReduce/layer × 64 layers = **128 AllReduce ops**
- Total data: **666 MB per forward pass**

**Bandwidth Analysis**:
| Network | Time per AllReduce | Total Time |
|---------|-------------------|------------|
| NVLink (900 GB/s) | 5.8 μs | 0.74 ms |
| InfiniBand HDR (200 GB/s) | 26 μs | 3.3 ms |
| InfiniBand NDR (400 GB/s) | 13 μs | 1.7 ms |

Multi-node adds **2-5x communication latency** per AllReduce.

### 5.4 Projected Multi-Node Performance

| Configuration | Est. E2E Time | Est. SM Activity | Sync Overhead |
|---------------|--------------|------------------|---------------|
| 4 GPU, 1 node (zig-zag) | 23.4 ms | 17.5% | 82% |
| 8 GPU, 1 node | ~35 ms | ~12% | ~88% |
| 32 GPU, 4 nodes | ~80 ms | ~6% | ~94% |
| 64 GPU, 8 nodes | ~150 ms | ~3% | ~97% |

**Without architectural changes, scaling to 64 GPUs would result in >95% synchronization overhead.**

---

## 6. Research Directions

### 6.1 Hierarchical Scheduling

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

**Key Ideas**:
- Decouple intra-node and inter-node scheduling
- Use async communication to overlap with intra-node compute
- Allow nodes to progress independently where dependencies permit

### 6.2 Barrier Relaxation Strategies

**Current**: Strict barrier before every AllReduce

**Proposed Alternatives**:

1. **Pipeline Barriers**: Start layer N+1 before layer N completes
2. **Asynchronous AllReduce**: Overlap reduce-scatter with next layer's compute
3. **Speculative Execution**: Execute tasks that might depend on in-flight AllReduce

### 6.3 Multi-Tile Barriers

Current barrier uses 1 tile, causing serialization. Alternative:
```python
# Distribute barrier work across all SMs
num_tiles = num_sms  # 132 tiles instead of 1
```

This would parallelize barrier execution but requires coordination.

### 6.4 Communication-Aware Task Placement

Currently, tasks are placed without considering:
- Which SM is closest to NIC for AllReduce
- Data locality
- Communication vs compute ratio

**Proposed**: Topology-aware scheduling that:
- Places AllReduce tasks on SMs near NIC DMA engines
- Co-locates dependent tasks when possible
- Balances communication load across nodes

---

## 7. Quantitative Research Targets

| Metric | Current (4 GPU) | Target (64 GPU) | Improvement Needed |
|--------|-----------------|-----------------|-------------------|
| SM Activity | 17.52% | >30% | 1.7x |
| Sync Overhead | 82.2% | <60% | 1.4x reduction |
| Barrier Scaling | 100 μs | <300 μs | Bound to 3x |
| E2E Scaling | 23.4 ms | <100 ms | Bound to 4.3x |

### 7.1 Communication-Compute Overlap Target

```
Current:  [Compute] → [Barrier] → [AllReduce] → [Compute]
                     ↑ Idle ↑

Target:   [Compute Layer N] → [AllReduce N (async)] → [Compute N+1]
                              ↑ Overlapped ↑
```

Goal: **>50% overlap** between communication and compute.

---

## 8. Conclusion

The profiling data reveals fundamental challenges for multi-node scaling:

1. **Scoreboard dependency waiting** dominates (99%+ of scheduling overhead)
2. **Zig-zag scheduling** is best for single-node (3.28x faster than round-robin)
3. **Barrier tasks** are bottlenecks despite being only 0.36% of tasks
4. **Dynamic scheduling** has atomic contention that limits benefits

**For multi-node research**, key opportunities are:
- Hierarchical scheduling to decouple node-local and global decisions
- Asynchronous AllReduce to overlap communication with compute
- Multi-tile barrier distribution to reduce serialization
- Communication-aware task placement to minimize network overhead

The single-node profiling data provides a baseline: with 82% sync overhead on 4 GPUs, scaling to 64 GPUs without architectural changes would likely result in **>95% sync overhead**. Novel scheduling algorithms are essential for practical multi-node megakernel execution.

---

## Appendix A: Profiling Commands

```bash
# Round-robin scheduler with detailed scheduling analysis
HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo NVSHMEM_DISABLE_CUDA_VMM=0 \
NVSHMEM_SYMMETRIC_SIZE=16000000000 \
bash ./scripts/launch.sh --nproc_per_node=4 \
python/triton_dist/mega_triton_kernel/test/models/profile_qwen3.py \
--model Qwen/Qwen3-32B --seq_len 512 --scheduler round_robin \
--mega_allreduce_method two_shot --debug_scheduling

# Zig-zag scheduler
... --scheduler zig_zag ...

# Dynamic scheduler
... --scheduler dynamic ...
```

## Appendix B: Key Code References

| Component | File | Key Functions |
|-----------|------|--------------|
| Barrier Task | `tasks/barrier.py:40` | `BarrierAllIntraNodeTask` |
| Barrier Kernel | `kernels/barrier.py:33` | `barrier_all_intra_node_atomic_cas_block` |
| AllReduce | `models/model_builder.py:512` | `make_allreduce` |
| Scoreboard | `kernels/task_context.py:90` | `Scoreboard.wait_deps`, `release_tile` |
| Scheduler | `core/scheduler.py:103` | `round_robin_scheduler`, `zig_zag_scheduler` |
| MLP Layer | `models/layers/tp_mlp.py:111` | `build_fwd` (calls `make_allreduce`) |
| Attn Layer | `models/layers/tp_attn.py:132` | `build_fwd` (calls `make_allreduce`) |

---

**Document Version**: 2.0 (Updated with actual profiling data)
**Date**: 2025-12-20
**Configuration**: Qwen3-32B, 4 GPUs, seq_len=512
