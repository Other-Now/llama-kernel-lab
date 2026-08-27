# kernel_lab — writing & benchmarking a GPU kernel (depthwise conv2d on Metal)

A self-contained **learning artifact** for Project 4. We write a depthwise 2D
convolution as a Metal compute kernel three ways — naive, shared-memory tiled, and
register-coarsened — verify all three against a CPU reference, and time before/after
on the Apple GPU. This is *not* llama.cpp code and is not for upstream; it exists to
learn how a GPU kernel is optimized and measured, the GPU counterpart to the CPU GEMM
ladder in Project 1.

> Why not contribute this to llama.cpp? The op we originally scoped (`CONV_2D_DW` for
> Metal) has since been implemented upstream — including a `_tiled` variant. So this
> is pure learning: we rebuild the idea ourselves, in our own sandbox, to understand it.

## Build & run (macOS)

```bash
clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation \
    conv2d_dw_metal.mm -o conv2d_dw_metal
./conv2d_dw_metal
```

## The op

Depthwise conv: each output channel = its matching input channel convolved with its
own KxK filter (no cross-channel mixing). Layout NCHW; config is the common depthwise
case: 3x3, stride 1, pad 1 → output size == input size.

## The three kernels

| kernel | idea | where the data lives |
|--------|------|----------------------|
| `conv_dw_naive` | one GPU thread per output pixel | every input/weight read from **global** memory |
| `conv_dw_tiled` | a threadgroup does a TILE×TILE block; loads the tile+halo once into **threadgroup (on-chip) memory**, then all threads reuse it | shared memory |
| `conv_dw_coarse` | each thread computes QX outputs; loads its input row segment once into **registers** and slides the filter across them | registers |

The overlap is the point: for a 3×3 filter, adjacent outputs share input pixels. The
naive kernel re-reads those overlaps from slow memory up to K×K times; the tiled and
coarsened versions read them once into fast memory and reuse.

## Results (Apple M2, N=1 C=512 in=256×256 k=3×3)

Median of 200 timed iters after 20 warmup iters, GPU-side time (`GPUEndTime − GPUStartTime`):

| kernel | ms/iter | GFLOP/s | speedup vs naive |
|--------|---------|---------|------------------|
| naive  | 7.19 | 84  | 1.00× |
| tiled  | 6.16 | 98  | 1.17× |
| coarse | 5.39 | 112 | **1.33×** |

All three produce bit-identical output (`max|err| = 0`).

## What we learned

1. **Register tiling beat shared memory here (1.33× vs 1.17×).** For a tiny-arithmetic
   op like 3×3 depthwise conv, the shared-memory version pays a `threadgroup_barrier`
   and cooperative-load overhead; the coarsened version keeps reuse in registers (the
   fastest memory) with no barrier, and also launches 4× fewer threads (less index/
   dispatch overhead). Same lesson as Project 1: put the reuse in the *fastest* level
   that the bottleneck actually needs — more machinery isn't automatically faster.

2. **Measurement methodology changes the answer.** At a *small* size (C=256, 128×128)
   the kernels ran <1 ms and the results were pure noise — some runs even showed the
   "optimized" kernels losing. Only after (a) enlarging the workload so each kernel
   runs several ms, and (b) reporting the **median** instead of the mean, did a stable,
   reproducible signal appear. If you benchmark a GPU kernel on a too-small problem,
   fixed launch overhead and scheduler jitter will lie to you.

3. **This op is memory-bandwidth bound.** ~84–112 GFLOP/s but the arithmetic is trivial
   (9 MACs/output); the real limit is moving input+output through memory. That's why
   the wins come from *reducing/reusing memory traffic*, not from doing math faster —
   and why the ceiling is set by bandwidth, not compute.

## Explore

Edit the config constants at the top of `conv2d_dw_metal.mm` (channels, image size,
`TILE`, `QX`) and re-run to see how the trade-offs shift with problem size.
