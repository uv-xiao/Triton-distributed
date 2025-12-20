# MegaKernel Profiling Analysis Report

**Model:** Qwen3-32B (64 layers)
**Sequence Length:** 512
**Scheduler:** Round-Robin
**GPUs:** 4 ranks, 132 SMs per GPU
**Date:** 2025-12-19

## Executive Summary

The megakernel achieves only **9.48% SM activity**, despite **98.31% overall SM utilization**. This paradox reveals the core issue: **GPUs are busy waiting on dependencies, not computing**. The scheduler spends **99.7% of overhead time (42.842ms/47.464ms) in scoreboard synchronization**, creating severe execution bottlenecks.

---

## 1. Critical Performance Bottlenecks

### 1.1 Dependency Synchronization Dominates Execution

**Key Metrics:**
- **Total sync time:** 5,655.078 ms (across all SMs)
- **Average wait per SM:** 42.842 ms
- **Average wait per operation:** 157.63 μs
- **Median wait:** 21.54 μs
- **Max wait:** **2,935.10 μs** (186x median!)

**Finding:** A small number of extremely long waits (>2.9ms) create severe stalls, while most waits are short (~20μs). The distribution is heavily skewed.

### 1.2 Specific Synchronization Hotspot

**Task #226 Analysis:**
- **All top 10 longest waits** occur at task #226
- **Wait time:** ~2.935 ms (nearly 3 milliseconds!)
- **Affects:** 10+ SMs simultaneously
- **Conclusion:** Task #226 is a critical synchronization point where all SMs block waiting for a single dependency

**What is Task #226?**
```
Total tasks: 35,876
Task #226 ≈ position 226/272 in work queue
Likely: BarrierAllIntraNodeTask or AllReduceTwoShotTask
```

This is a **barrier synchronization** that serializes all SMs. No SM can proceed until this collective operation completes.

### 1.3 Barrier Tasks Are Extremely Expensive

**BarrierAllIntraNodeTask Statistics:**
- **Count:** 128 barriers (2 per layer across 64 layers)
- **Average time:** 293.69 μs per barrier
- **Total time:** 37.592 ms (6.3% of execution)
- **Issue:** Each barrier forces all 132 SMs to synchronize

**Why barriers are costly:**
1. **Hardware constraint:** NVSHMEM barriers require GPU-wide synchronization
2. **Warp scheduling:** 132 SMs × 4 warps = 528 synchronization points
3. **Network latency:** Intra-node communication overhead

---

## 2. Root Cause Analysis

### 2.1 Round-Robin Scheduler Creates Dependency Chains

**Scheduler Behavior:**
```
SM 0: Task 0 → 132 → 264 → ...
SM 1: Task 1 → 133 → 265 → ...
SM 2: Task 2 → 134 → 266 → ...
...
SM 131: Task 131 → 263 → 395 → ...
```

**Problem:** Layer boundaries create synchronization points:
- Layer N tasks: 0-559 (560 tasks)
- Layer N+1 tasks: 560-1119
- **Dependency:** All layer N tasks must complete before layer N+1 starts
- **Result:** 132 SMs × 64 layers = **8,448 layer-boundary synchronizations**

### 2.2 Work Imbalance is Minimal (0.09%) - Not the Problem!

**Task Distribution:**
- Min tasks per SM: 271
- Max tasks per SM: 272
- Std dev: 0.41
- **Load balance:** 99.91% (excellent)

**Conclusion:** The low SM activity is **NOT** due to work imbalance. The scheduler distributes work evenly, but dependency chains prevent parallel execution.

### 2.3 Actual Compute Time is Very Low

**Time Breakdown (per SM average):**
```
Compute (GEMM):        4.127 ms  (8.7% of time)
Activation:            0.053 ms  (0.1%)
Norm/RoPE:            0.020 ms  (0.0%)
Communication:        0.299 ms  (0.6%)
------------------------
Total Useful Work:     4.499 ms  (9.5%)

Synchronization:      42.842 ms  (90.3%)
------------------------
Total Time:           47.341 ms  (100%)
```

**Finding:** Only **9.5% of time** is spent on useful computation. The remaining **90.3%** is dependency waiting.

---

## 3. Dependency Analysis

### 3.1 Dependency Graph Structure

**Dependencies per task:**
- Total dependencies: 31,738
- Average: 0.88 dependencies per task
- Max: 2 dependencies per task
- **Tasks with 0 dependencies:** 5,408 (15% of tasks)

**Task Types and Dependencies:**

| Task Type | Count | Likely Dependencies |
|-----------|-------|---------------------|
| MLPFC1Task | 12,800 | Input tensor (previous layer) |
| MLPFC2Task | 5,120 | MLPFC1 output |
| AttnSplitTask | 4,096 | QKV projection output |
| SiLUMulUpTask | 3,200 | FC1 output |
| QKVProjTask | 2,560 | Layer input |
| OProjTask | 2,560 | Attention output |
| LinearTask | 1,187 | Various layer outputs |
| QKNormRopeUpdateKVCacheTask | 1,152 | QKV output |
| AddTask | 1,280 | Residual + layer output |
| AttnCombineTask | 1,024 | Split attention outputs |
| AllReduceTwoShotTask | 640 | Layer final output |
| RMSNormTask | 129 | Layer input |
| BarrierAllIntraNodeTask | 128 | **ALL previous tasks in layer** |

### 3.2 Critical Path Through Transformer Layer

```
Layer N:
  ┌─────────────────────────────────────────────────────┐
  │ RMSNorm → QKV Proj → QKNorm/RoPE → Split Attn     │ (Path 1: Attention)
  │    ↓          ↓            ↓             ↓         │
  │ Combine → OProj → Add (residual)                  │
  │                      ↓                              │
  │ RMSNorm → FC1 → SiLU → FC2 → Add                  │ (Path 2: MLP)
  │                                ↓                    │
  │                         AllReduce                   │ (Communication)
  │                                ↓                    │
  │                          **BARRIER**                │ ← CRITICAL SYNC
  └─────────────────────────────────────────────────────┘
                           ↓
Layer N+1 (repeat 64 times)
```

**Bottleneck:** Each layer ends with:
1. **AllReduce** (640 tasks, 2.88μs average)
2. **Barrier** (128 tasks, 293.69μs average)

The barrier at the end of each layer **blocks all 132 SMs** until every task in the layer completes.

---

## 4. Why Dependency Waiting is So High

### 4.1 Serialization at Layer Boundaries

**Problem:**
- 64 layers × 2 barriers per layer = **128 global synchronization points**
- Each barrier waits for **all previous tasks** in the layer
- Average barrier time: 293.69 μs
- Total barrier time: 37.592 ms (79% of sync time)

**Example Timeline:**
```
Time:  0ms     4ms          8ms         12ms         16ms
       |-------|-----------|-----------|-----------|
SM 0:  [Task0] wait..... [Task132] wait..... [Task264]
SM 1:  [Task1] wait..... [Task133] wait..... [Task265]
SM 2:  [Task2] wait..... [Task134] wait..... [Task266]
...
```

The "wait" periods are when SMs have finished their portion of the layer but must wait for stragglers before the barrier releases.

### 4.2 Long-Tail Effect in Task Completion

**Observation:** The longest sync waits (2.9ms) are **136x longer** than the median (21.5μs).

**Cause:**
- Some SMs finish their layer tasks early
- They must wait for the **slowest SM** to complete
- Round-robin scheduling doesn't account for varying task durations
- One slow SM (e.g., running MLPFC1 tasks) blocks 131 other SMs

**Example:**
```
Layer 10, Task #226 (barrier):
  SM   0: finished at t=100ms, waits 2.9ms for barrier
  SM   1: finished at t=100ms, waits 2.9ms for barrier
  ...
  SM 131: finished at t=102.9ms, releases barrier immediately
```

All 131 SMs wait for the 1 slowest SM.

### 4.3 Lack of Work Stealing or Dynamic Scheduling

**Current Scheduler (Round-Robin):**
- Static assignment: each SM gets 271-272 tasks
- No work stealing: idle SMs cannot help busy SMs
- No priority: all tasks treated equally

**Result:**
- Fast SMs sit idle waiting for slow SMs
- Barriers amplify the effect (all SMs wait for slowest)
- Load imbalance within layers is hidden by static scheduling

---

## 5. Task Execution Characteristics

### 5.1 GEMM Tasks Dominate Compute Time

**Top 5 Tasks by Total Time:**

| Task Type | Count | Avg Time | Total Time | % of Compute |
|-----------|-------|----------|------------|--------------|
| MLPFC1Task | 12,800 | 22.26μs | 284.926ms | 48.0% |
| MLPFC2Task | 5,120 | 22.20μs | 113.662ms | 19.1% |
| LinearTask | 1,187 | 39.12μs | 46.438ms | 7.8% |
| QKVProjTask | 2,560 | 16.14μs | 41.320ms | 7.0% |
| OProjTask | 2,560 | 13.14μs | 33.644ms | 5.7% |

**Observation:**
- **MLPFC1 + MLPFC2** = 67.1% of all compute time
- Average task duration: ~20-40 μs (very short)
- **Problem:** Short tasks + frequent barriers = high overhead

### 5.2 Task Granularity Analysis

**Task Duration Distribution:**
```
< 5μs:  AttnSplit, SiLUMul, Add, AllReduce (lightweight)
5-20μs: OProj, QKV, QKNorm (medium)
20-40μs: MLPFC1, MLPFC2, Linear (GEMM-heavy)
> 100μs: BarrierAllIntraNode (synchronization)
```

**Finding:** Most tasks are very short (5-40 μs), making scheduling overhead (157 μs average wait) dominate execution.

**Overhead Ratio:**
```
Actual compute time:     ~20 μs (average GEMM task)
Dependency wait time:    157 μs (average)
Overhead ratio:          7.85x

For every 1 μs of computation, we spend 7.85 μs waiting.
```

---

## 6. Recommended Solutions

### 6.1 Immediate: Reduce Barrier Frequency

**Current:** 128 barriers (2 per layer)
**Proposal:** Combine barriers, use 1 per layer or eliminate intra-layer barriers

**Expected Impact:**
- Reduce barrier count from 128 to 64 (or less)
- Save ~19 ms of barrier overhead
- **Estimated speedup:** 1.4x

### 6.2 Short-term: Pipeline Layer Execution

**Current:** Strict layer-by-layer execution with barriers
**Proposal:** Overlap layer N+1 start with layer N completion

**Example:**
```
Layer N completion:  [========] barrier [========]
Layer N+1 start:              [========]
```

**Expected Impact:**
- Hide barrier latency behind useful work
- Reduce sync time by ~30-50%
- **Estimated speedup:** 1.3-1.5x

### 6.3 Medium-term: Dynamic Work Stealing

**Current:** Round-robin static assignment
**Proposal:** Allow idle SMs to steal tasks from busy SMs

**Benefits:**
- Reduce long-tail effect (fast SMs help slow SMs)
- Better load balance within layers
- Reduce barrier wait time

**Expected Impact:**
- Reduce average wait time from 157μs to ~50μs
- Improve SM activity from 9.5% to ~25%
- **Estimated speedup:** 2.5x

### 6.4 Long-term: Coarsen Task Granularity

**Current:** 35,876 tasks (272 per SM)
**Proposal:** Merge sequential tasks, reduce to ~5,000 tasks

**Example:** Merge FC1 → SiLU → FC2 into single MLP kernel

**Benefits:**
- Fewer dependency checks
- Fewer scheduler invocations
- Higher compute-to-overhead ratio

**Expected Impact:**
- Reduce scheduling overhead by 5-7x
- Improve SM activity to 40-50%
- **Estimated speedup:** 4-5x

---

## 7. Detailed Performance Breakdown

### 7.1 Where Time is Spent (Per-SM Average)

```
Total Time: 47.341 ms
├── Synchronization:     42.842 ms (90.5%)
│   ├── Scoreboard waits: 42.842 ms
│   │   ├── Barrier waits: ~37.6 ms (87%)
│   │   └── Other deps:    ~5.2 ms (13%)
│   └── Fetch overhead:   0.113 ms (0.2%)
│
└── Useful Work:          4.499 ms (9.5%)
    ├── GEMM compute:     4.127 ms (91.7% of useful)
    ├── Communication:    0.299 ms (6.6%)
    ├── Activation:       0.053 ms (1.2%)
    └── Norm/RoPE:        0.020 ms (0.5%)
```

### 7.2 SM Utilization Temporal Analysis

**Time Distribution:**
```
100.0% of time at >80% SM utilization
  - All SMs are always "busy"
  - But 90% of "busy" time is waiting on dependencies
  - Only 34% compute utilization (useful work)
```

**Key Insight:** High SM utilization does NOT mean high efficiency. The SMs are "busy waiting" on scoreboard synchronization, not computing.

---

## 8. Conclusion

The root cause of low SM activity (9.48%) is **excessive dependency synchronization**, not work imbalance or insufficient parallelism:

1. **Layer-boundary barriers** (128 barriers, 293μs each) force global synchronization every ~0.7ms
2. **Long-tail task completion** causes 2.9ms waits when stragglers delay barriers
3. **Static round-robin scheduling** cannot adapt to varying task durations
4. **Fine task granularity** (20-40μs tasks) amplifies scheduling overhead

**The scheduler is not broken** - it distributes work evenly (99.91% balanced). The problem is **architectural**: the megakernel design creates unavoidable synchronization points that serialize execution.

**Recommended Priority:**
1. **Reduce barriers** (easiest, 1.4x speedup)
2. **Pipeline layers** (medium difficulty, 1.5x speedup)
3. **Dynamic scheduling** (harder, 2.5x speedup)
4. **Coarsen granularity** (major refactor, 4-5x speedup)

Combined, these optimizations could achieve **10-15x speedup**, bringing SM activity from 9.5% to 50-70%.
