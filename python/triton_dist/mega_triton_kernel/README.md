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

Trace files will be saved to `./prof/MEGA_KERNEL_ROUND_ROBIN_RANK_*.perfetto-trace` and can be viewed at [ui.perfetto.dev](https://ui.perfetto.dev/).

**Note**: Requires `tg4perfetto` to be installed. If not available, profiling will still run but traces won't be exported.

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

### Profiler Output

The profiler outputs a detailed report including:

```
======================================================================
Profiling Report - Scheduler: round_robin (Rank 0)
======================================================================
End-to-End Time:          12.345 ms
SM Activity:              85.50 %

Average Time per SM (ms):
  Compute (GEMM):          8.123 ms
  Activation:              1.234 ms
  Norm/RoPE:               0.567 ms
  Communication:           1.890 ms
  Schedule (fetch):        0.012 ms
  Synchronization:         0.456 ms
  Other:                   0.063 ms

Overhead Breakdown:
  Scoreboard Wait:         0.456 ms (97.4%)
  Task Fetch:              0.012 ms (2.6%)

Detailed Task Breakdown (total across all SMs, ms):
  MLPFC1Task                    :     94.938 ms
  MLPFC2Task                    :     47.077 ms
  scoreboard_wait_deps          :     7.403 ms
  ...
======================================================================

Average Latency (round_robin): 12.345 ms
```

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

## Benchmarking

For performance benchmarking without detailed profiling:

```bash
HF_HUB_OFFLINE=1 NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo NVSHMEM_DISABLE_CUDA_VMM=0 \
NVSHMEM_SYMMETRIC_SIZE=16000000000 \
bash ./scripts/launch.sh --nproc_per_node=8 \
python/triton_dist/mega_triton_kernel/test/models/bench_qwen3.py \
--model Qwen/Qwen3-32B --seq_len 512 \
--allreduce_method two_shot --mega_allreduce_method two_shot
```

The benchmarking script measures end-to-end latency without the overhead of intra-kernel profiling.

## Scheduling Strategies

| Strategy | Description |
|----------|-------------|
| `round_robin` | Tasks are assigned to SMs in round-robin order. Simple and predictable. |
| `zig_zag` | Tasks are assigned in a zig-zag pattern for better load balancing. |
| `dynamic` | Tasks are dynamically assigned at runtime using atomic operations. Better load balancing but with some scheduling overhead. |

## AllReduce Methods

| Method | Description | Requirements |
|--------|-------------|--------------|
| `auto` | Automatically selects based on hardware support | - |
| `two_shot` | Non-multicast allreduce using symmetric memory | No multicast required |
| `one_shot` | Same as two_shot for megakernel | No multicast required |
| `one_shot_multimem` | Multicast-based allreduce | Requires NVLS support |
| `two_shot_multimem` | Multicast two-shot allreduce | Requires NVLS support |

For systems without multicast support (e.g., H200 NVL), use `two_shot` or `one_shot`.
