// Depthwise conv2d on the GPU: a naive kernel vs. a threadgroup-tiled kernel.
//
// LEARNING ARTIFACT for Project 4. This is NOT llama.cpp code and is not meant for
// upstream; it is a self-contained microbenchmark to *understand* how a GPU conv
// kernel is optimized, by writing both versions ourselves and timing before/after.
//
// The op: depthwise 2D convolution. Each output channel is produced by convolving
// the matching input channel with its own KHxKW filter (no cross-channel mixing).
// Layout: NCHW, contiguous. Config below is the common depthwise case: 3x3, stride 1,
// pad 1, dilation 1  =>  output size == input size.
//
// The optimization (naive -> tiled):
//   naive: one GPU thread per output pixel. For its KxK window it reads every input
//          pixel and weight straight from device (global) memory. Neighbouring
//          threads re-read the SAME overlapping input pixels K*K times over -> the
//          kernel is memory-bandwidth bound and wastes most of that bandwidth.
//   tiled: a threadgroup cooperates on a TILE x TILE block of outputs for one channel.
//          It loads the (TILE+K-1)^2 input "tile + halo" ONCE into fast on-chip
//          threadgroup memory, and the KxK weights once, then every thread computes
//          its output from on-chip memory. Global loads drop ~K*K x.
//
// Build (macOS):
//   clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation \
//       conv2d_dw_metal.mm -o conv2d_dw_metal
// Run:
//   ./conv2d_dw_metal

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

// ---- problem configuration (edit to explore) -------------------------------
static const int N   = 1;     // batch
static const int C   = 512;   // channels (depthwise: in==out)
static const int IH  = 256;   // input height
static const int IW  = 256;   // input width
static const int KH  = 3;     // kernel height
static const int KW  = 3;     // kernel width
static const int SX  = 1, SY = 1;   // stride
static const int PX  = 1, PY = 1;   // padding
static const int DX  = 1, DY = 1;   // dilation
static const int OH  = (IH + 2*PY - (DY*(KH-1)+1)) / SY + 1;
static const int OW  = (IW + 2*PX - (DX*(KW-1)+1)) / SX + 1;

static const int TILE  = 16;  // threadgroup tile (must match TILE in the shader)
static const int ITERS = 200; // timed iterations
static const int WARMUP = 20;

// Params struct shared with the shader (identical layout on both sides).
struct Params {
    int N, C, IH, IW, OH, OW, KH, KW, SX, SY, PX, PY, DX, DY;
};

// The Metal shader source, compiled at runtime so this stays a single file.
static const char * kSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;

#define TILE 16

struct Params {
    int N, C, IH, IW, OH, OW, KH, KW, SX, SY, PX, PY, DX, DY;
};

// ---- NAIVE: one thread per output pixel, everything from global memory --------
kernel void conv_dw_naive(
        device const float * src  [[buffer(0)]],   // [N][C][IH][IW]
        device const float * wgt  [[buffer(1)]],   // [C][KH][KW]
        device       float * dst  [[buffer(2)]],   // [N][C][OH][OW]
        constant Params    & p    [[buffer(3)]],
        uint3 gid [[thread_position_in_grid]]) {
    const int ox = gid.x;
    const int oy = gid.y;
    const int c  = gid.z % p.C;
    const int n  = gid.z / p.C;
    if (ox >= p.OW || oy >= p.OH) return;

    const device float * src_c = src + ((n*p.C + c)*p.IH)*p.IW;
    const device float * w_c   = wgt + c*p.KH*p.KW;

    float acc = 0.0f;
    for (int ky = 0; ky < p.KH; ++ky) {
        const int iy = oy*p.SY - p.PY + ky*p.DY;
        if (iy < 0 || iy >= p.IH) continue;
        for (int kx = 0; kx < p.KW; ++kx) {
            const int ix = ox*p.SX - p.PX + kx*p.DX;
            if (ix < 0 || ix >= p.IW) continue;
            acc += src_c[iy*p.IW + ix] * w_c[ky*p.KW + kx];
        }
    }
    dst[((n*p.C + c)*p.OH + oy)*p.OW + ox] = acc;
}

// ---- TILED: threadgroup loads tile+halo into on-chip memory, then reuses ------
// Assumes stride 1, dilation 1 (the common depthwise case) so the halo is simply
// pad on each side. One threadgroup = TILE x TILE outputs for a single channel.
kernel void conv_dw_tiled(
        device const float * src  [[buffer(0)]],
        device const float * wgt  [[buffer(1)]],
        device       float * dst  [[buffer(2)]],
        constant Params    & p    [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tpitg [[thread_position_in_threadgroup]]) {

    const int SH = TILE + 2;                    // halo of 1 for a 3x3 kernel (K-1=2)
    threadgroup float tile[SH * SH];            // input tile + halo, on-chip
    threadgroup float w[9];                     // 3x3 weights, on-chip

    const int c  = tgpig.z % p.C;
    const int n  = tgpig.z / p.C;
    const int lx = tpitg.x;                     // 0..TILE-1
    const int ly = tpitg.y;
    const int ox0 = tgpig.x * TILE;             // this tile's first output x
    const int oy0 = tgpig.y * TILE;

    const device float * src_c = src + ((n*p.C + c)*p.IH)*p.IW;

    // Cooperatively load the KxK weights for this channel once.
    const int lid = ly*TILE + lx;
    if (lid < p.KH*p.KW) {
        w[lid] = wgt[c*p.KH*p.KW + lid];
    }

    // Cooperatively load the (TILE+2)x(TILE+2) input tile+halo once.
    // Top-left input pixel of the halo region (stride 1, so ox*1 - PX + 0):
    const int base_ix = ox0 - p.PX;
    const int base_iy = oy0 - p.PY;
    for (int sy = ly; sy < SH; sy += TILE) {
        const int iy = base_iy + sy;
        for (int sx = lx; sx < SH; sx += TILE) {
            const int ix = base_ix + sx;
            float v = 0.0f;
            if (iy >= 0 && iy < p.IH && ix >= 0 && ix < p.IW) {
                v = src_c[iy*p.IW + ix];
            }
            tile[sy*SH + sx] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int ox = ox0 + lx;
    const int oy = oy0 + ly;
    if (ox >= p.OW || oy >= p.OH) return;

    // Every input pixel it needs is already in on-chip `tile`; window starts at (ly,lx).
    float acc = 0.0f;
    for (int ky = 0; ky < p.KH; ++ky) {
        for (int kx = 0; kx < p.KW; ++kx) {
            acc += tile[(ly+ky)*SH + (lx+kx)] * w[ky*p.KW + kx];
        }
    }
    dst[((n*p.C + c)*p.OH + oy)*p.OW + ox] = acc;
}

// ---- COARSENED: each thread computes QX outputs, reusing inputs in registers --
// Weights are held in registers; for each kernel row we load a (QX+KW-1) segment of
// the input row ONCE into registers and slide it across the QX outputs. Fewer
// threads (less launch/index overhead) and register-level reuse instead of shared
// memory. Assumes stride 1, dilation 1.
#define QX 4
kernel void conv_dw_coarse(
        device const float * src  [[buffer(0)]],
        device const float * wgt  [[buffer(1)]],
        device       float * dst  [[buffer(2)]],
        constant Params    & p    [[buffer(3)]],
        uint3 gid [[thread_position_in_grid]]) {
    const int ox0 = gid.x * QX;
    const int oy  = gid.y;
    const int c   = gid.z % p.C;
    const int n   = gid.z / p.C;
    if (ox0 >= p.OW || oy >= p.OH) return;

    const device float * src_c = src + ((n*p.C + c)*p.IH)*p.IW;
    float w[9];
    for (int i = 0; i < 9; ++i) w[i] = wgt[c*9 + i];

    float acc[QX] = { 0.0f };
    for (int ky = 0; ky < p.KH; ++ky) {
        const int iy = oy - p.PY + ky;
        if (iy < 0 || iy >= p.IH) continue;
        // Load the input row segment covering all QX outputs' windows, once.
        float row[QX + 2];
        for (int i = 0; i < QX + 2; ++i) {
            const int ix = ox0 - p.PX + i;
            row[i] = (ix >= 0 && ix < p.IW) ? src_c[iy*p.IW + ix] : 0.0f;
        }
        for (int kx = 0; kx < p.KW; ++kx) {
            const float wv = w[ky*p.KW + kx];
            for (int q = 0; q < QX; ++q) acc[q] += row[q + kx] * wv;
        }
    }
    for (int q = 0; q < QX; ++q) {
        const int ox = ox0 + q;
        if (ox < p.OW) dst[((n*p.C + c)*p.OH + oy)*p.OW + ox] = acc[q];
    }
}
)METAL";

// ---- CPU reference (correctness ground truth) ------------------------------
static void cpu_reference(const std::vector<float>& src, const std::vector<float>& wgt,
                          std::vector<float>& dst) {
    for (int n = 0; n < N; ++n)
      for (int c = 0; c < C; ++c)
        for (int oy = 0; oy < OH; ++oy)
          for (int ox = 0; ox < OW; ++ox) {
            float acc = 0.0f;
            for (int ky = 0; ky < KH; ++ky) {
              int iy = oy*SY - PY + ky*DY;
              if (iy < 0 || iy >= IH) continue;
              for (int kx = 0; kx < KW; ++kx) {
                int ix = ox*SX - PX + kx*DX;
                if (ix < 0 || ix >= IW) continue;
                acc += src[((n*C + c)*IH + iy)*IW + ix] * wgt[(c*KH + ky)*KW + kx];
              }
            }
            dst[((n*C + c)*OH + oy)*OW + ox] = acc;
          }
}

static double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::fmax(m, std::fabs((double)a[i] - b[i]));
    return m;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            // Command-line tools sometimes get nil from the "system default"; fall
            // back to enumerating all devices and taking the first.
            NSArray<id<MTLDevice>> * all = MTLCopyAllDevices();
            if (all.count > 0) dev = all[0];
        }
        if (!dev) { fprintf(stderr, "No Metal device.\n"); return 1; }
        printf("GPU: %s\n", dev.name.UTF8String);
        printf("problem: N=%d C=%d  in=%dx%d  k=%dx%d  out=%dx%d  (stride %d pad %d)\n\n",
               N, C, IH, IW, KH, KW, OH, OW, SX, PX);

        NSError * err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc]
                                               options:nil error:&err];
        if (!lib) { fprintf(stderr, "shader compile failed: %s\n", err.description.UTF8String); return 1; }

        id<MTLFunction> fnNaive  = [lib newFunctionWithName:@"conv_dw_naive"];
        id<MTLFunction> fnTiled  = [lib newFunctionWithName:@"conv_dw_tiled"];
        id<MTLFunction> fnCoarse = [lib newFunctionWithName:@"conv_dw_coarse"];
        id<MTLComputePipelineState> pNaive  = [dev newComputePipelineStateWithFunction:fnNaive error:&err];
        id<MTLComputePipelineState> pTiled  = [dev newComputePipelineStateWithFunction:fnTiled error:&err];
        id<MTLComputePipelineState> pCoarse = [dev newComputePipelineStateWithFunction:fnCoarse error:&err];
        const int QX = 4;   // must match QX in the shader
        id<MTLCommandQueue> q = [dev newCommandQueue];

        // Host data.
        const size_t src_n = (size_t)N*C*IH*IW, wgt_n = (size_t)C*KH*KW, dst_n = (size_t)N*C*OH*OW;
        std::vector<float> h_src(src_n), h_wgt(wgt_n), h_ref(dst_n, 0.0f);
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (auto& x : h_src) x = u(rng);
        for (auto& x : h_wgt) x = u(rng);
        cpu_reference(h_src, h_wgt, h_ref);

        // GPU buffers (shared storage: unified memory on Apple Silicon).
        id<MTLBuffer> bSrc = [dev newBufferWithBytes:h_src.data() length:src_n*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWgt = [dev newBufferWithBytes:h_wgt.data() length:wgt_n*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bDst = [dev newBufferWithLength:dst_n*sizeof(float) options:MTLResourceStorageModeShared];
        Params params = { N, C, IH, IW, OH, OW, KH, KW, SX, SY, PX, PY, DX, DY };
        id<MTLBuffer> bPar = [dev newBufferWithBytes:&params length:sizeof(Params) options:MTLResourceStorageModeShared];

        auto encode_naive = [&](id<MTLCommandBuffer> cb){
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pNaive];
            [e setBuffer:bSrc offset:0 atIndex:0];
            [e setBuffer:bWgt offset:0 atIndex:1];
            [e setBuffer:bDst offset:0 atIndex:2];
            [e setBuffer:bPar offset:0 atIndex:3];
            [e dispatchThreads:MTLSizeMake(OW, OH, (NSUInteger)C*N)
                 threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [e endEncoding];
        };
        auto encode_tiled = [&](id<MTLCommandBuffer> cb){
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pTiled];
            [e setBuffer:bSrc offset:0 atIndex:0];
            [e setBuffer:bWgt offset:0 atIndex:1];
            [e setBuffer:bDst offset:0 atIndex:2];
            [e setBuffer:bPar offset:0 atIndex:3];
            NSUInteger gx = (OW + TILE - 1) / TILE;
            NSUInteger gy = (OH + TILE - 1) / TILE;
            [e dispatchThreadgroups:MTLSizeMake(gx, gy, (NSUInteger)C*N)
                 threadsPerThreadgroup:MTLSizeMake(TILE, TILE, 1)];
            [e endEncoding];
        };
        auto encode_coarse = [&](id<MTLCommandBuffer> cb){
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pCoarse];
            [e setBuffer:bSrc offset:0 atIndex:0];
            [e setBuffer:bWgt offset:0 atIndex:1];
            [e setBuffer:bDst offset:0 atIndex:2];
            [e setBuffer:bPar offset:0 atIndex:3];
            NSUInteger gx = (OW + QX - 1) / QX;
            [e dispatchThreads:MTLSizeMake(gx, OH, (NSUInteger)C*N)
                 threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [e endEncoding];
        };

        auto run_and_verify = [&](const char* name, auto encode) -> double {
            // correctness
            memset(bDst.contents, 0, dst_n*sizeof(float));
            { id<MTLCommandBuffer> cb = [q commandBuffer]; encode(cb); [cb commit]; [cb waitUntilCompleted]; }
            std::vector<float> got(dst_n);
            memcpy(got.data(), bDst.contents, dst_n*sizeof(float));
            double e = max_abs_err(got, h_ref);
            // warmup
            for (int i = 0; i < WARMUP; ++i) { id<MTLCommandBuffer> cb = [q commandBuffer]; encode(cb); [cb commit]; [cb waitUntilCompleted]; }
            // timed: collect per-iter GPU execution time, report the MEDIAN (robust to jitter)
            std::vector<double> times;
            times.reserve(ITERS);
            for (int i = 0; i < ITERS; ++i) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                encode(cb);
                [cb commit];
                [cb waitUntilCompleted];
                times.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);  // ms
            }
            std::sort(times.begin(), times.end());
            double ms = times[times.size()/2];
            double flops = 2.0 * (double)dst_n * KH * KW;   // MACs*2
            double gflops = flops / (ms * 1e-3) / 1e9;
            printf("%-6s  %8.4f ms/iter   %7.1f GFLOP/s   max|err|=%.2e\n", name, ms, gflops, e);
            return ms;
        };

        printf("--- before/after ------------------------------------------------\n");
        double t_naive  = run_and_verify("naive",  encode_naive);
        double t_tiled  = run_and_verify("tiled",  encode_tiled);
        double t_coarse = run_and_verify("coarse", encode_coarse);
        printf("-----------------------------------------------------------------\n");
        printf("speedup vs naive:   tiled %.2fx   coarse %.2fx\n",
               t_naive / t_tiled, t_naive / t_coarse);
    }
    return 0;
}
