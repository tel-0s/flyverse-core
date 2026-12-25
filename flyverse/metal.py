"""Custom Metal kernels for the Apple-GPU (MPS) backend.

Torch's MPS backend has no graph capture and ~40 us per kernel launch, so the ~20 elementwise ops of a LIF
step and the COO sparse matmuls (5x off memory bandwidth) dominate on a Mac. `torch.mps.compile_shader`
(torch >= 2.7) compiles Metal source at runtime and calls it on torch tensors; the kernels here replace

    * the event-driven synaptic input (brain.py): SIMD-ballot compacted scatter over presynaptic neurons
      with outgoing edges (no host sync, ~74x fewer threads than one-SIMD-per-neuron, any batch size);
    * the whole LIF state update with compact rest-skip for frozen cells and sparse conductance decay;
    * the optic lobe's sparse products: lossless segmented uint16 column indices (50% index bandwidth
      savings for n_cols <= 131,072), transposed batch-tiled float4 SpMM for B > 1 (~4.6x faster at B=8),
      fused recurrent SpMV + substep (double-buffered dr, zero intermediate y traffic), and fused
      photoreceptor low-pass / contrast adaptation;
    * GPU motor-group reductions (364 B transfer instead of 668 KB full rate vector + cached spike total);
    * single-scene and batched ray tracing (World / BatchWorld) with branchless Mersenne noise hashing
      and fused on-GPU retina ray generation + ommatidial pooling.

Arithmetic follows the torch implementations op for op; Metal compiles with fast-math, so multiply-adds may
be contracted and results are equal to ~1e-5..1e-6 relative rather than bit-identical. Everything falls back
to the torch paths when Metal is unavailable or FLYVERSE_METAL=0.
"""
from __future__ import annotations

import os

import numpy as np
import scipy.sparse as sp
import torch

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

// ------------------------------------------------------------------ LIF synaptic scatter, decay, update

// Sparse conductance decay: skip DRAM writes for the majority of neurons with g == 0.
kernel void decay_g(device float* g [[buffer(0)]], constant float& a_s [[buffer(1)]],
                    constant uint& total [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= total) return;
    float gv = g[tid];
    if (gv != 0.0f) g[tid] = gv * a_s;
}

// SIMD-ballot compacted event scatter: one thread per (brain, active presynaptic neuron) inspects x[b, pre]
// in a coalesced 32-lane load. Silent 32-neuron blocks exit in one instruction; for each spiking neuron in
// the block, all 32 lanes cooperatively scatter its outgoing CSC edges.
kernel void event_scatter_compact(device const int* out_ptr [[buffer(0)]],
                                  device const int* out_post [[buffer(1)]],
                                  device const float* out_w [[buffer(2)]],
                                  device const float* x [[buffer(3)]],
                                  device atomic_float* g [[buffer(4)]],
                                  device const int* pre_ids [[buffer(5)]],
                                  constant uint& N [[buffer(6)]],
                                  constant uint& count [[buffer(7)]],
                                  constant uint& groups_per_b [[buffer(8)]],
                                  constant uint& use_pre_ids [[buffer(9)]],
                                  uint tid [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint sg = tid / 32;
    uint b = sg / groups_per_b;
    uint k = (sg - b * groups_per_b) * 32 + lane;
    int pre = -1;
    float xv = 0.0f;
    if (k < count) {
        pre = use_pre_ids ? pre_ids[k] : (int)k;
        xv = x[b * N + (uint)pre];
    }
    simd_vote::vote_t mask = (simd_vote::vote_t)simd_ballot(xv != 0.0f);
    if (mask == 0) return;
    device atomic_float* gb = g + b * N;
    while (mask != 0) {
        uint src_lane = ctz(mask);
        mask &= mask - 1;
        int sp = simd_broadcast(pre, (ushort)src_lane);
        float sx = simd_broadcast(xv, (ushort)src_lane);
        int end = out_ptr[sp + 1];
        for (int j = out_ptr[sp] + (int)lane; j < end; j += 32) {
            atomic_fetch_add_explicit(&gb[out_post[j]], out_w[j] * sx, memory_order_relaxed);
        }
    }
}

// The LIF update after the synaptic input (brain.Brain.step), one thread per (brain, neuron).
// P = [v_rest, v_reset, v_th, a_m, dt, t_ref, adapt_jump, a_ad, a_std, a_r, rate_gain(, a_s)]
// flags: 1 poisson forcing on, 2 synaptic depression on, 4 record spike counts, 8 adaptation on,
//        16 pre-decay g in-place for the next step (reads P[11] = a_s),
//        32 compact rest-skip for frozen cells (preserves full public state layout)
kernel void lif_update(device float* v [[buffer(0)]], device float* g [[buffer(1)]],
                       device const float* drive [[buffer(2)]], device float* adapt [[buffer(3)]],
                       device float* refrac [[buffer(4)]], device const float* active [[buffer(5)]],
                       device const float* poisson_p [[buffer(6)]], device const float* rnd [[buffer(7)]],
                       device float* res [[buffer(8)]], device const float* std_u [[buffer(9)]],
                       device float* spikes [[buffer(10)]], device float* out_buf [[buffer(11)]],
                       device float* rate [[buffer(12)]], device float* counts [[buffer(13)]],
                       device const float* P [[buffer(14)]], constant uint& N [[buffer(15)]],
                       constant uint& total [[buffer(16)]], constant uint& flags [[buffer(17)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid >= total) return;
    uint i = tid % N;
    float act = active[i];
    float gv = g[tid];
    if ((flags & 32u) && act == 0.0f && (!(flags & 1u) || poisson_p[tid] == 0.0f) &&
        v[tid] == P[0] && gv == 0.0f && drive[tid] == 0.0f && adapt[tid] == 0.0f &&
        refrac[tid] == 0.0f && rate[tid] == 0.0f && spikes[tid] == 0.0f &&
        out_buf[tid] == 0.0f && res[tid] == 1.0f) return;
    if ((flags & 16u) && gv != 0.0f) g[tid] = gv * P[11];
    float target = P[0] + gv + drive[tid] - adapt[tid];
    float vv = target + (v[tid] - target) * P[3];
    float rf = refrac[tid];
    if (rf > 0.0f) vv = P[1];
    rf = max(rf - P[4], 0.0f);
    float s = (vv >= P[2] ? 1.0f : 0.0f) * act;
    if (flags & 1u) {
        float forced = rnd[tid] < poisson_p[tid] ? 1.0f : 0.0f;
        s = max(s, forced);
    }
    bool fired = s > 0.0f;
    if (fired) { vv = P[1]; rf = P[5]; }
    v[tid] = vv; refrac[tid] = rf;
    if (flags & 8u) adapt[tid] = adapt[tid] * P[7] + s * P[6];
    if (flags & 2u) {
        float r = res[tid];
        out_buf[tid] = s * r;
        if (fired) r = r * (1.0f - std_u[i]);
        res[tid] = 1.0f - (1.0f - r) * P[8];
    } else {
        out_buf[tid] = s;
    }
    spikes[tid] = s;
    if (flags & 4u) counts[tid] += s;
    rate[tid] = rate[tid] * P[9] + s * P[10];
}

// ------------------------------------------------------------------ GPU motor group reductions

// Parallel group means: one 256-thread threadgroup per (batch, group) handles both small motor groups
// (5-100 cells) and large superclass populations (50,000+ cells) in ~0.02 ms.
kernel void group_means(device const int* ptr [[buffer(0)]], device const int* idx [[buffer(1)]],
                        device const float* rates [[buffer(2)]], device float* out [[buffer(3)]],
                        constant uint& N [[buffer(4)]], constant uint& groups [[buffer(5)]],
                        constant uint& stride [[buffer(6)]],
                        uint gid [[threadgroup_position_in_grid]],
                        uint lid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    uint b = gid / groups; uint k = gid - b * groups;
    int start = ptr[k]; int end = ptr[k + 1];
    device const float* rb = rates + b * N;
    float sum = 0.0f;
    for (int j = start + (int)lid; j < end; j += 256) sum += rb[idx[j]];
    sum = simd_sum(sum);
    threadgroup float smem[8];
    if (lane == 0u) smem[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 8u) {
        float v = smem[lid];
        v += simd_shuffle_down(v, 4);
        v += simd_shuffle_down(v, 2);
        v += simd_shuffle_down(v, 1);
        if (lid == 0u) {
            int count = end - start;
            out[b * stride + k] = count ? v / (float)count : 0.0f;
        }
    }
}

// ------------------------------------------------------------------ CSR SpMV / SpMM (32-bit and segmented uint16)

kernel void csr_spmv32(device const int* indptr [[buffer(0)]], device const int* indices [[buffer(1)]],
                       device const float* vals [[buffer(2)]], device const float* x [[buffer(3)]],
                       device float* y [[buffer(4)]], constant uint& n_rows [[buffer(5)]],
                       constant uint& n_cols [[buffer(6)]], constant uint& B [[buffer(7)]],
                       uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint gid = tid / 32;
    if (gid >= n_rows * B) return;
    uint b = gid / n_rows; uint row = gid - b * n_rows;
    device const float* xb = x + b * n_cols;
    float acc = 0.0f;
    int end = indptr[row + 1];
    for (int j = indptr[row] + (int)lane; j < end; j += 32) acc += vals[j] * xb[indices[j]];
    acc = simd_sum(acc);
    if (lane == 0) y[gid] = acc;
}

// Single-batch lossless segmented uint16 CSR SpMV (n_cols <= 131,072).
// 8 lanes per row (4 rows per 32-lane SIMD group) eliminates short-row tail waste (~1.86x faster than 32 lanes).
kernel void csr_spmv16_b1(device const int* indptr [[buffer(0)]], device const int* mid [[buffer(1)]],
                          device const ushort* idx16 [[buffer(2)]], device const float* vals [[buffer(3)]],
                          device const float* x [[buffer(4)]], device float* y [[buffer(5)]],
                          constant uint& n_rows [[buffer(6)]], constant uint& has_hi [[buffer(7)]],
                          uint tid [[thread_position_in_grid]]) {
    uint row = tid >> 3;
    uint lane = tid & 7u;
    if (row >= n_rows) return;
    int start = indptr[row]; int end = indptr[row + 1];
    int m = has_hi ? mid[row] : end;
    float acc = 0.0f;
    for (int j = start + (int)lane; j < m; j += 8) acc += vals[j] * x[(uint)idx16[j]];
    if (has_hi) {
        for (int j = m + (int)lane; j < end; j += 8) acc += vals[j] * x[65536u + (uint)idx16[j]];
    }
    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);
    if (lane == 0) y[row] = acc;
}

// Transpose + zero-pad (B, cols) -> (cols, B_pad) for coalesced float4 batched SpMM.
kernel void transpose_pad(device const float* x [[buffer(0)]], device float* xT [[buffer(1)]],
                          constant uint& B [[buffer(2)]], constant uint& B_pad [[buffer(3)]],
                          constant uint& cols [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
    uint total = cols * B_pad;
    if (tid >= total) return;
    uint c = tid / B_pad; uint b = tid - c * B_pad;
    xT[tid] = (b < B) ? x[b * cols + c] : 0.0f;
}

// Batched segmented uint16 CSR SpMM: tiles of 4 batches (B <= 4), reading xT as float4.
kernel void csr_spmv16_xT_b4(device const int* indptr [[buffer(0)]], device const int* mid [[buffer(1)]],
                             device const ushort* idx16 [[buffer(2)]], device const float* vals [[buffer(3)]],
                             device const float4* xT [[buffer(4)]], device float* y [[buffer(5)]],
                             constant uint& n_rows [[buffer(6)]], constant uint& B [[buffer(7)]],
                             constant uint& has_hi [[buffer(8)]],
                             uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = tid / 32;
    if (row >= n_rows) return;
    int start = indptr[row]; int end = indptr[row + 1];
    int m = has_hi ? mid[row] : end;
    float4 acc = float4(0.0f);
    for (int j = start + (int)lane; j < m; j += 32) acc += vals[j] * xT[(uint)idx16[j]];
    if (has_hi) {
        for (int j = m + (int)lane; j < end; j += 32) acc += vals[j] * xT[65536u + (uint)idx16[j]];
    }
    float s0 = simd_sum(acc.x), s1 = simd_sum(acc.y), s2 = simd_sum(acc.z), s3 = simd_sum(acc.w);
    if (lane == 0) {
        y[row] = s0;
        if (1u < B) y[n_rows + row] = s1;
        if (2u < B) y[2u * n_rows + row] = s2;
        if (3u < B) y[3u * n_rows + row] = s3;
    }
}

// Batched segmented uint16 CSR SpMM: tiles of 8 batches (B >= 5), reading xT as 2x float4 per column.
kernel void csr_spmv16_xT_b8(device const int* indptr [[buffer(0)]], device const int* mid [[buffer(1)]],
                             device const ushort* idx16 [[buffer(2)]], device const float* vals [[buffer(3)]],
                             device const float4* xT [[buffer(4)]], device float* y [[buffer(5)]],
                             constant uint& n_rows [[buffer(6)]], constant uint& B [[buffer(7)]],
                             constant uint& B8 [[buffer(8)]], constant uint& has_hi [[buffer(9)]],
                             uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint sg = tid / 32;
    uint g8 = sg / n_rows;
    uint row = sg - g8 * n_rows;
    if (g8 >= B8) return;
    int start = indptr[row]; int end = indptr[row + 1];
    int m = has_hi ? mid[row] : end;
    uint stride4 = B8 * 2u;
    uint off4 = g8 * 2u;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    for (int j = start + (int)lane; j < m; j += 32) {
        uint base = (uint)idx16[j] * stride4 + off4; float w = vals[j];
        a0 += w * xT[base]; a1 += w * xT[base + 1u];
    }
    if (has_hi) {
        for (int j = m + (int)lane; j < end; j += 32) {
            uint base = (65536u + (uint)idx16[j]) * stride4 + off4; float w = vals[j];
            a0 += w * xT[base]; a1 += w * xT[base + 1u];
        }
    }
    float s[8] = { simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w),
                   simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w) };
    if (lane == 0) {
        uint b0 = g8 * 8u;
        for (uint k = 0; k < 8u && b0 + k < B; ++k) y[(b0 + k) * n_rows + row] = s[k];
    }
}

// ------------------------------------------------------------------ Optic lobe: photoreceptors & fused substep

// Fused photoreceptor stage: (B, n_col, 4) radiance -> I_lp, I_mean, contrast (B, n_col*5).
kernel void optic_photoreceptor(device const float* rad [[buffer(0)]],
                                device const float* mean_sens [[buffer(1)]],
                                device const uchar* has_cell [[buffer(2)]],
                                device const uchar* fresh [[buffer(3)]],
                                device float* I_lp [[buffer(4)]],
                                device float* I_mean [[buffer(5)]],
                                device float* contrast [[buffer(6)]],
                                constant float& a_lp [[buffer(7)]],
                                constant float& a_ad [[buffer(8)]],
                                constant float& eps [[buffer(9)]],
                                constant float& contrast_clip [[buffer(10)]],
                                constant uint& n_col [[buffer(11)]],
                                constant uint& B [[buffer(12)]],
                                uint tid [[thread_position_in_grid]]) {
    uint n_cells = n_col * 5u;
    if (tid >= B * n_cells) return;
    uint b = tid / n_cells; uint cell = tid - b * n_cells;
    uint col = cell / 5u;
    device const float* r = rad + (b * n_col + col) * 4u;
    device const float* s = mean_sens + cell * 4u;
    float I_val = r[0] * s[0] + r[1] * s[1] + r[2] * s[2] + r[3] * s[3];
    bool is_fresh = fresh[b] != 0;
    float lp = is_fresh ? I_val : I_lp[tid];
    float mn = is_fresh ? I_val : I_mean[tid];
    lp = a_lp * lp + (1.0f - a_lp) * I_val;
    mn = a_ad * mn + (1.0f - a_ad) * lp;
    I_lp[tid] = lp;
    I_mean[tid] = mn;
    float c = has_cell[cell] ? clamp((lp - mn) / (mn + eps), -1.0f, contrast_clip) : 0.0f;
    contrast[tid] = c;
}

// Gather contrast[b, pr_cell[p]] -> a_pr[b, p], and clear fresh[b] after photoreceptor_activity finishes.
kernel void optic_gather_pr(device const float* contrast [[buffer(0)]],
                            device const int* pr_cell [[buffer(1)]],
                            device float* a_pr [[buffer(2)]],
                            device uchar* fresh [[buffer(3)]],
                            constant uint& n_cells [[buffer(4)]],
                            constant uint& n_pr [[buffer(5)]],
                            constant uint& B [[buffer(6)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid >= B * n_pr) return;
    uint b = tid / n_pr; uint p = tid - b * n_pr;
    a_pr[tid] = contrast[b * n_cells + (uint)pr_cell[p]];
    if (p == 0u) fresh[b] = 0;
}

// dr = clamp(v + b, 0, 1) - b  (optic.OpticLobe.rates() minus the operating point)
kernel void optic_dr(device const float* v [[buffer(0)]], device const float* bvec [[buffer(1)]],
                     device float* dr [[buffer(2)]], constant uint& n [[buffer(3)]], constant uint& total [[buffer(4)]],
                     uint tid [[thread_position_in_grid]]) {
    if (tid >= total) return;
    float bb = bvec[tid % n];
    dr[tid] = clamp(v[tid] + bb, 0.0f, 1.0f) - bb;
}

// Compute transposed padded dr_T (n, B_pad) directly from v (B, n) and bvec (n).
kernel void optic_dr_T(device const float* v [[buffer(0)]], device const float* bvec [[buffer(1)]],
                       device float* drT [[buffer(2)]], constant uint& n [[buffer(3)]],
                       constant uint& B [[buffer(4)]], constant uint& B_pad [[buffer(5)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid >= n * B_pad) return;
    uint row = tid / B_pad; uint b = tid - row * B_pad;
    if (b < B) {
        float bb = bvec[row];
        drT[tid] = clamp(v[b * n + row] + bb, 0.0f, 1.0f) - bb;
    } else {
        drT[tid] = 0.0f;
    }
}

// Standalone optic substep (retained for direct callers / unit tests / 32-bit fallback).
kernel void optic_substep(device float* v [[buffer(0)]], device float* adapt [[buffer(1)]], device float* dr [[buffer(2)]],
                          device const float* y [[buffer(3)]], device const float* pr_in [[buffer(4)]],
                          device const float* spk_in [[buffer(5)]], device const float* a [[buffer(6)]],
                          device const float* bvec [[buffer(7)]], constant float& gain_rr [[buffer(8)]],
                          constant float& adapt_gain [[buffer(9)]], constant float& a_ad [[buffer(10)]],
                          constant uint& n [[buffer(11)]], constant uint& total [[buffer(12)]],
                          uint tid [[thread_position_in_grid]]) {
    if (tid >= total) return;
    uint i = tid % n;
    float d = dr[tid];
    float inp = gain_rr * y[tid] + pr_in[tid] - adapt_gain * adapt[tid];
    inp = inp + spk_in[tid];
    float vv = inp + (v[tid] - inp) * a[i];
    v[tid] = vv;
    adapt[tid] = d + (adapt[tid] - d) * a_ad;
    float bb = bvec[i];
    dr[tid] = clamp(vv + bb, 0.0f, 1.0f) - bb;
}

// Optic substep updating transposed drT (n, B_pad) in place for B > 1 (avoids transpose_pad per substep).
kernel void optic_substep_T(device float* v [[buffer(0)]], device float* adapt [[buffer(1)]],
                            device float* drT [[buffer(2)]], device const float* y [[buffer(3)]],
                            device const float* pr_in [[buffer(4)]], device const float* spk_in [[buffer(5)]],
                            device const float* a [[buffer(6)]], device const float* bvec [[buffer(7)]],
                            constant float& gain_rr [[buffer(8)]], constant float& adapt_gain [[buffer(9)]],
                            constant float& a_ad [[buffer(10)]], constant uint& n [[buffer(11)]],
                            constant uint& B [[buffer(12)]], constant uint& B_pad [[buffer(13)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid >= B * n) return;
    uint b = tid / n; uint i = tid - b * n;
    uint t_idx = i * B_pad + b;
    float d = drT[t_idx];
    float inp = gain_rr * y[tid] + pr_in[tid] - adapt_gain * adapt[tid];
    inp = inp + spk_in[tid];
    float vv = inp + (v[tid] - inp) * a[i];
    v[tid] = vv;
    adapt[tid] = d + (adapt[tid] - d) * a_ad;
    float bb = bvec[i];
    drT[t_idx] = clamp(vv + bb, 0.0f, 1.0f) - bb;
}

// ------------------------------------------------------------------ ray tracer (world.World & batch_world.BatchWorld)
#define TRACE_INF 1e9f

struct Scene {
    device const float* sc; device const float* sr;       // (S, 3) ellipsoid centres, radii
    device const float* blo; device const float* bhi;     // (Bx, 3) boxes
    device const float* pp; device const float* pn;       // (P, 3) planes: point, unit normal
    uint S; uint Bx; uint P;
};

static float intersect(thread const Scene& sc, float3 o, float3 d, thread float3& best_n, thread int& best_id, int miss_id) {
    const float eps = 1e-4f;
    float best_t = TRACE_INF; best_id = miss_id; best_n = float3(0.0f);
    for (uint i = 0; i < sc.S; ++i) {
        float3 c = float3(sc.sc[3*i], sc.sc[3*i+1], sc.sc[3*i+2]);
        float3 r = float3(sc.sr[3*i], sc.sr[3*i+1], sc.sr[3*i+2]);
        float3 oc = (o - c) / r; float3 dd = d / r;
        float a = dot(dd, dd); float b = 2.0f * dot(oc, dd); float cc = dot(oc, oc) - 1.0f;
        float disc = b * b - 4.0f * a * cc;
        bool ok = disc > 0.0f;
        float sq = sqrt(max(disc, 0.0f));
        float t0 = (-b - sq) / (2.0f * a); float t1 = (-b + sq) / (2.0f * a);
        float t = t0 > eps ? t0 : t1;
        t = (ok && t > eps) ? t : TRACE_INF;
        if (t < best_t) {
            best_t = t; best_id = (int)i;
            float3 pt = o + d * t;
            float3 n = (pt - c) / (r * r);
            best_n = n / max(length(n), 1e-9f);
        }
    }
    float3 dsafe = float3(fabs(d.x) < 1e-9f ? 1e-9f : d.x,
                          fabs(d.y) < 1e-9f ? 1e-9f : d.y,
                          fabs(d.z) < 1e-9f ? 1e-9f : d.z);
    float3 inv = 1.0f / dsafe;
    for (uint i = 0; i < sc.Bx; ++i) {
        float3 lo = float3(sc.blo[3*i], sc.blo[3*i+1], sc.blo[3*i+2]);
        float3 hi = float3(sc.bhi[3*i], sc.bhi[3*i+1], sc.bhi[3*i+2]);
        float3 tlo = (lo - o) * inv; float3 thi = (hi - o) * inv;
        float3 tn = min(tlo, thi); float3 tf = max(tlo, thi);
        int ax = 0; float t_enter = tn.x;
        if (tn.y > t_enter) { t_enter = tn.y; ax = 1; }
        if (tn.z > t_enter) { t_enter = tn.z; ax = 2; }
        float t_exit = min(tf.x, min(tf.y, tf.z));
        float t = (t_exit > t_enter && t_enter > eps) ? t_enter : TRACE_INF;
        if (t < best_t) {
            best_t = t; best_id = (int)(sc.S + i);
            float dax = ax == 0 ? d.x : (ax == 1 ? d.y : d.z);
            float sgn = -(dax > 0.0f ? 1.0f : (dax < 0.0f ? -1.0f : 0.0f));
            best_n = float3(ax == 0 ? sgn : 0.0f, ax == 1 ? sgn : 0.0f, ax == 2 ? sgn : 0.0f);
        }
    }
    for (uint i = 0; i < sc.P; ++i) {
        float3 pt = float3(sc.pp[3*i], sc.pp[3*i+1], sc.pp[3*i+2]);
        float3 n = float3(sc.pn[3*i], sc.pn[3*i+1], sc.pn[3*i+2]);
        float denom = dot(d, n);
        float t = dot(pt - o, n) / (fabs(denom) < 1e-9f ? 1e-9f : denom);
        t = (t > eps && fabs(denom) > 1e-9f) ? t : TRACE_INF;
        if (t < best_t) {
            best_t = t; best_id = (int)(sc.S + sc.Bx + i);
            best_n = dot(n, d) > 0.0f ? -n : n;
        }
    }
    return best_t;
}

static inline float pymod(float x, float m) { float r = fmod(x, m); return r < 0.0f ? r + m : r; }

// Exact Mersenne reduction mod (2^31 - 1) without 64-bit integer division.
static inline ulong mod_m31_u(ulong u) {
    u = (u & 0x7fffffffUL) + (u >> 31);
    u = (u & 0x7fffffffUL) + (u >> 31);
    if (u >= 0x7fffffffUL) u -= 0x7fffffffUL;
    return u;
}

static inline ulong mod_m31_s(long x) {
    if (x >= 0L) return mod_m31_u((ulong)x);
    ulong r = mod_m31_u((ulong)(-x));
    return r == 0UL ? 0UL : (0x7fffffffUL - r);
}

// Matches world._hash3 exactly: note i2 * 2147483647 == 0 mod 2147483647, preserved intentionally
// so the shipped room's radiance matches world.py bit-for-bit.
static inline float hash2(long i0, long i1) {
    ulong h = mod_m31_s(i0 * 374761393L + i1 * 668265263L);
    h = mod_m31_u((h ^ (h >> 13)) * 1274126177UL);
    return (float)(h & 65535UL) * (1.0f / 32768.0f) - 1.0f;
}

static float value_noise(float3 p, float inv_scale) {
    float3 q = p * inv_scale;
    float3 fl = floor(q);
    long i0 = (long)fl.x, i1 = (long)fl.y;
    float2 f = q.xy - fl.xy;
    f = f * f * (3.0f - 2.0f * f);
    float wx0 = 1.0f - f.x, wx1 = f.x;
    float wy0 = 1.0f - f.y, wy1 = f.y;
    return wx0 * (wy0 * hash2(i0, i1) + wy1 * hash2(i0, i1 + 1L))
         + wx1 * (wy0 * hash2(i0 + 1L, i1) + wy1 * hash2(i0 + 1L, i1 + 1L));
}

static inline float4 shade_ray(thread const Scene& scene, float3 ro, float3 rd,
                               device const float* refl, device const float* refl2,
                               device const float* emit, device const int* pattern,
                               device const float* pscale, device const float* light,
                               uint K, float detail) {
    float3 n; int mid;
    float t = intersect(scene, ro, rd, n, mid, (int)K - 1);
    if (!(t < TRACE_INF)) return float4(0.0f);
    float3 p = ro + rd * t;
    float3 lp = float3(light[0], light[1], light[2]);
    float3 to_l = lp - p;
    float dist = length(to_l);
    float3 l = to_l / max(dist, 1e-9f);
    float lam = max(dot(n, l), 0.0f);
    float3 n2; int id2;
    float ts = intersect(scene, p + n * 1e-3f, l, n2, id2, (int)K - 1);
    float lit = ts >= dist ? 1.0f : 0.0f;
    float falloff = 4.0f / (1.0f + dist * dist);
    int pat = pattern[mid]; float psc = pscale[mid];
    float fx = floor(p.x / psc); float fy = floor(p.y / psc);
    bool checks = pymod(fx + fy, 2.0f) == 1.0f;
    float horiz = fabs(n.x) > 0.5f ? fy : fx;
    bool stripes = pymod(horiz, 2.0f) == 1.0f;
    bool planks = (pymod(fy, 2.0f) == 1.0f) || (pymod(fx + 3.0f * fy, 7.0f) == 0.0f);
    bool second = pat == 1 ? checks : (pat == 2 ? stripes : (pat == 3 ? planks : false));
    device const float* rf = second ? refl2 + 4 * mid : refl + 4 * mid;
    float m = 1.0f;
    if (detail > 0.0f) {
        m = 1.0f + detail * (0.5f * value_noise(p, 50.0f) + 0.3f * value_noise(p, 125.0f) + 0.2f * value_noise(p, 1.0f / 0.003f));
        m = max(m, 0.1f);
    }
    float shade = lam * lit * falloff;
    float4 r4 = float4(rf[0], rf[1], rf[2], rf[3]);
    if (detail > 0.0f) r4 *= m;
    float4 amb = float4(light[7], light[8], light[9], light[10]);
    float4 lc = float4(light[3], light[4], light[5], light[6]);
    float4 em = float4(emit[4*mid], emit[4*mid+1], emit[4*mid+2], emit[4*mid+3]);
    return r4 * (amb + lc * shade) + em;
}

// Single-scene ray trace: o, d (M, 3) -> out (M, 4)
kernel void trace_rays(device const float* o [[buffer(0)]], device const float* d [[buffer(1)]],
                       device const float* sc [[buffer(2)]], device const float* sr [[buffer(3)]],
                       device const float* blo [[buffer(4)]], device const float* bhi [[buffer(5)]],
                       device const float* pp [[buffer(6)]], device const float* pn [[buffer(7)]],
                       device const float* refl [[buffer(8)]], device const float* refl2 [[buffer(9)]],
                       device const float* emit [[buffer(10)]], device const int* pattern [[buffer(11)]],
                       device const float* pscale [[buffer(12)]], device const float* light [[buffer(13)]],
                       device float* out [[buffer(14)]],
                       constant uint& S [[buffer(15)]], constant uint& Bx [[buffer(16)]], constant uint& P [[buffer(17)]],
                       constant uint& K [[buffer(18)]], constant uint& M [[buffer(19)]], constant float& detail [[buffer(20)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid >= M) return;
    Scene scene = {sc, sr, blo, bhi, pp, pn, S, Bx, P};
    float3 ro = float3(o[3*tid], o[3*tid+1], o[3*tid+2]);
    float3 rd = float3(d[3*tid], d[3*tid+1], d[3*tid+2]);
    float4 rad = shade_ray(scene, ro, rd, refl, refl2, emit, pattern, pscale, light, K, detail);
    out[4*tid] = rad.x; out[4*tid+1] = rad.y; out[4*tid+2] = rad.z; out[4*tid+3] = rad.w;
}

// Batched independent-scene ray trace (batch_world.BatchWorld): o, d (B, R, 3) -> out (B, R, 4)
kernel void trace_rays_batch(device const float* o [[buffer(0)]], device const float* d [[buffer(1)]],
                             device const float* sc [[buffer(2)]], device const float* sr [[buffer(3)]],
                             device const float* blo [[buffer(4)]], device const float* bhi [[buffer(5)]],
                             device const float* pp [[buffer(6)]], device const float* pn [[buffer(7)]],
                             device const float* refl [[buffer(8)]], device const float* refl2 [[buffer(9)]],
                             device const float* emit [[buffer(10)]], device const int* pattern [[buffer(11)]],
                             device const float* pscale [[buffer(12)]], device const float* light [[buffer(13)]],
                             device float* out [[buffer(14)]],
                             constant uint& S [[buffer(15)]], constant uint& Bx [[buffer(16)]], constant uint& P [[buffer(17)]],
                             constant uint& K [[buffer(18)]], constant uint& B [[buffer(19)]],
                             constant uint& R [[buffer(20)]], constant float& detail [[buffer(21)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid >= B * R) return;
    uint b = tid / R;
    Scene scene = {
        sc + b * S * 3u, sr + b * S * 3u,
        blo + b * Bx * 3u, bhi + b * Bx * 3u,
        pp + b * P * 3u, pn + b * P * 3u,
        S, Bx, P
    };
    uint mat_off = b * K;
    float3 ro = float3(o[3*tid], o[3*tid+1], o[3*tid+2]);
    float3 rd = float3(d[3*tid], d[3*tid+1], d[3*tid+2]);
    float4 rad = shade_ray(scene, ro, rd, refl + mat_off * 4u, refl2 + mat_off * 4u,
                           emit + mat_off * 4u, pattern + mat_off, pscale + mat_off,
                           light + b * 11u, K, detail);
    out[4*tid] = rad.x; out[4*tid+1] = rad.y; out[4*tid+2] = rad.z; out[4*tid+3] = rad.w;
}

// Fused retina ray generation + tracing (1 thread per ray -> full GPU occupancy across all cores),
// followed by pool_retina. Uploads only 12 floats/fly instead of B*n_col*k*6 floats of origins/dirs.
kernel void trace_retina_rays(device const float* pose [[buffer(0)]],
                              device const float* dirs_b [[buffer(1)]],
                              device const float* sc [[buffer(2)]], device const float* sr [[buffer(3)]],
                              device const float* blo [[buffer(4)]], device const float* bhi [[buffer(5)]],
                              device const float* pp [[buffer(6)]], device const float* pn [[buffer(7)]],
                              device const float* refl [[buffer(8)]], device const float* refl2 [[buffer(9)]],
                              device const float* emit [[buffer(10)]], device const int* pattern [[buffer(11)]],
                              device const float* pscale [[buffer(12)]], device const float* light [[buffer(13)]],
                              device float* ray_out [[buffer(14)]],
                              constant uint& S [[buffer(15)]], constant uint& Bx [[buffer(16)]], constant uint& P [[buffer(17)]],
                              constant uint& K [[buffer(18)]], constant uint& B [[buffer(19)]],
                              constant uint& R [[buffer(20)]], constant uint& multi_scene [[buffer(21)]],
                              constant float& detail [[buffer(22)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid >= B * R) return;
    uint b = tid / R; uint r = tid - b * R;
    device const float* pb = pose + b * 12u;
    float3 ro = float3(pb[0], pb[1], pb[2]);
    float3 fx = float3(pb[3], pb[4], pb[5]);
    float3 lx = float3(pb[6], pb[7], pb[8]);
    float3 ux = float3(pb[9], pb[10], pb[11]);
    float bx = dirs_b[3u * r], by = dirs_b[3u * r + 1u], bz = dirs_b[3u * r + 2u];
    float3 rd = bx * fx + by * lx + bz * ux;
    uint sb = multi_scene ? b : 0u;
    Scene scene = {
        sc + sb * S * 3u, sr + sb * S * 3u,
        blo + sb * Bx * 3u, bhi + sb * Bx * 3u,
        pp + sb * P * 3u, pn + sb * P * 3u,
        S, Bx, P
    };
    uint mat_off = sb * K;
    float4 rad = shade_ray(scene, ro, rd, refl + mat_off * 4u, refl2 + mat_off * 4u,
                           emit + mat_off * 4u, pattern + mat_off, pscale + mat_off,
                           light + sb * 11u, K, detail);
    ray_out[4u * tid] = rad.x; ray_out[4u * tid + 1u] = rad.y;
    ray_out[4u * tid + 2u] = rad.z; ray_out[4u * tid + 3u] = rad.w;
}

kernel void pool_retina(device const float* ray_in [[buffer(0)]], device const float* wts [[buffer(1)]],
                        device float* out [[buffer(2)]], constant uint& total_cols [[buffer(3)]],
                        constant uint& k_rays [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= total_cols) return;
    float4 acc = float4(0.0f);
    uint base = tid * k_rays * 4u;
    for (uint j = 0; j < k_rays; ++j) {
        float w = wts[j];
        uint o = base + j * 4u;
        acc += w * float4(ray_in[o], ray_in[o + 1u], ray_in[o + 2u], ray_in[o + 3u]);
    }
    out[4u * tid] = acc.x; out[4u * tid + 1u] = acc.y;
    out[4u * tid + 2u] = acc.z; out[4u * tid + 3u] = acc.w;
}

// Single-launch pinhole camera render (world.World.render_camera): avoids ~20 tiny PyTorch meshgrid/norm ops on MPS.
// cam: [pos(3), f(3), r(3), u(3), tan_half_fov, aspect]
kernel void trace_camera(device const float* cam [[buffer(0)]],
                         device const float* sc [[buffer(1)]], device const float* sr [[buffer(2)]],
                         device const float* blo [[buffer(3)]], device const float* bhi [[buffer(4)]],
                         device const float* pp [[buffer(5)]], device const float* pn [[buffer(6)]],
                         device const float* refl [[buffer(7)]], device const float* refl2 [[buffer(8)]],
                         device const float* emit [[buffer(9)]], device const int* pattern [[buffer(10)]],
                         device const float* pscale [[buffer(11)]], device const float* light [[buffer(12)]],
                         device float* out [[buffer(13)]],
                         constant uint& S [[buffer(14)]], constant uint& Bx [[buffer(15)]], constant uint& P [[buffer(16)]],
                         constant uint& K [[buffer(17)]], constant uint& width [[buffer(18)]],
                         constant uint& height [[buffer(19)]], constant float& detail [[buffer(20)]],
                         uint tid [[thread_position_in_grid]]) {
    uint total = width * height;
    if (tid >= total) return;
    uint py = tid / width; uint px = tid - py * width;
    float3 ro = float3(cam[0], cam[1], cam[2]);
    float3 fv = float3(cam[3], cam[4], cam[5]);
    float3 rv = float3(cam[6], cam[7], cam[8]);
    float3 uv = float3(cam[9], cam[10], cam[11]);
    float t = cam[12], asp = cam[13];
    float gx = (width > 1u) ? (-t * asp + (2.0f * t * asp) * ((float)px / (float)(width - 1u))) : (-t * asp);
    float gy = (height > 1u) ? (t - (2.0f * t) * ((float)py / (float)(height - 1u))) : t;
    float3 d = fv + gx * (-rv) + gy * uv;
    float3 rd = d / length(d);
    Scene scene = {sc, sr, blo, bhi, pp, pn, S, Bx, P};
    float4 rad = shade_ray(scene, ro, rd, refl, refl2, emit, pattern, pscale, light, K, detail);
    out[4u * tid] = rad.x; out[4u * tid + 1u] = rad.y;
    out[4u * tid + 2u] = rad.z; out[4u * tid + 3u] = rad.w;
}

// ------------------------------------------------------------------ High-throughput B=1 kernels (SELL-32 pack24, optic & LIF fast paths)

// Lossless 3-tier single-launch SpMV for integer-factored matrices (n_cols <= 131,072):
//   - long rows (> med_max nnz): full threadgroup reduction
//   - medium rows (short_max < nnz <= med_max): 1 SIMD group (32 lanes) per row
//   - short rows (<= short_max nnz, including zero rows at len=0): SELL-32 (1 thread/row, coalesced 4x unrolled)
// Encoding per nonzero = 3 bytes: ushort lo16 + signed char hw = (w7 << 1) | (col >> 16), exact integer w7 in [-63, 63].
kernel void sell32_3tier_p24(device const int* slice_rows [[buffer(0)]],
                             device const int* slice_ptr [[buffer(1)]],
                             device const int* slice_len [[buffer(2)]],
                             device const ushort* sell_lo [[buffer(3)]],
                             device const char* sell_hw [[buffer(4)]],
                             device const int* med_rows [[buffer(5)]],
                             device const int* med_ptr [[buffer(6)]],
                             device const ushort* med_lo [[buffer(7)]],
                             device const char* med_hw [[buffer(8)]],
                             device const int* long_rows [[buffer(9)]],
                             device const int* long_ptr [[buffer(10)]],
                             device const ushort* long_lo [[buffer(11)]],
                             device const char* long_hw [[buffer(12)]],
                             device const float* rscale [[buffer(13)]],
                             device const float* x [[buffer(14)]],
                             device float* y [[buffer(15)]],
                             constant uint& n_long [[buffer(16)]],
                             constant uint& n_med [[buffer(17)]],
                             constant uint& n_slices [[buffer(18)]],
                             constant uint& sgs_per_tg [[buffer(19)]],
                             constant float& gain [[buffer(20)]],
                             uint gid [[threadgroup_position_in_grid]],
                             uint lid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    if (gid < n_long) {
        uint row = (uint)long_rows[gid];
        int start = long_ptr[gid]; int end = long_ptr[gid + 1];
        float acc = 0.0f;
        int stride = (int)(sgs_per_tg * 32u);
        for (int j = start + (int)lid; j < end; j += stride) {
            int hw = (int)long_hw[j];
            acc += (float)(hw >> 1) * x[(uint)long_lo[j] | (((uint)hw & 1u) << 16)];
        }
        acc = simd_sum(acc);
        threadgroup float smem[32];
        if (lane == 0) smem[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 32u) {
            float v = (lid < sgs_per_tg) ? smem[lid] : 0.0f;
            v = simd_sum(v);
            if (lid == 0) y[row] = v * rscale[row] * gain;
        }
        return;
    }
    uint sg_id = (gid - n_long) * sgs_per_tg + sg;
    if (sg_id < n_med) {
        uint row = (uint)med_rows[sg_id];
        int start = med_ptr[sg_id]; int end = med_ptr[sg_id + 1];
        float acc = 0.0f;
        for (int j = start + (int)lane; j < end; j += 32) {
            int hw = (int)med_hw[j];
            acc += (float)(hw >> 1) * x[(uint)med_lo[j] | (((uint)hw & 1u) << 16)];
        }
        acc = simd_sum(acc);
        if (lane == 0) y[row] = acc * rscale[row] * gain;
        return;
    }
    uint s = sg_id - n_med;
    if (s >= n_slices) return;
    int row = slice_rows[s * 32u + lane];
    int len = slice_len[s];
    int base = slice_ptr[s] + (int)lane;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int k = 0;
    for (; k + 3 < len; k += 4) {
        int o0 = base + k * 32; int o1 = o0 + 32; int o2 = o0 + 64; int o3 = o0 + 96;
        int h0 = (int)sell_hw[o0]; int h1 = (int)sell_hw[o1];
        int h2 = (int)sell_hw[o2]; int h3 = (int)sell_hw[o3];
        acc0 += (float)(h0 >> 1) * x[(uint)sell_lo[o0] | (((uint)h0 & 1u) << 16)];
        acc1 += (float)(h1 >> 1) * x[(uint)sell_lo[o1] | (((uint)h1 & 1u) << 16)];
        acc2 += (float)(h2 >> 1) * x[(uint)sell_lo[o2] | (((uint)h2 & 1u) << 16)];
        acc3 += (float)(h3 >> 1) * x[(uint)sell_lo[o3] | (((uint)h3 & 1u) << 16)];
    }
    for (; k < len; ++k) {
        int o0 = base + k * 32;
        int h0 = (int)sell_hw[o0];
        acc0 += (float)(h0 >> 1) * x[(uint)sell_lo[o0] | (((uint)h0 & 1u) << 16)];
    }
    if (row >= 0) y[row] = ((acc0 + acc1) + (acc2 + acc3)) * rscale[row] * gain;
}

// Lossless 3-tier 16-bit SELL-32-k2 (delta-9 + signed weight-7) SpMV + fused optic substep.
// Short rows (<= short_max tokens) pack two 16-bit tokens per lane into short2 (128-byte coalesced SIMD reads):
//   w = tok >> 9 (signed [-63, 63]; 0 = escape jump col += (d << 8) or padding tok=0)
//   d = tok & 511
// Medium and long rows use pack24 CSR SIMD/TG reductions. Double-buffers dr_in -> dr_out (zero y traffic).
kernel void sell32_k2_d9w7_substep(
    device const int* slice_rows [[buffer(0)]], device const int* slice_ptr [[buffer(1)]],
    device const int* slice_len2 [[buffer(2)]], device const short2* sell_tok2 [[buffer(3)]],
    device const int* med_rows [[buffer(4)]], device const int* med_ptr [[buffer(5)]],
    device const ushort* med_lo [[buffer(6)]], device const char* med_hw [[buffer(7)]],
    device const int* long_rows [[buffer(8)]], device const int* long_ptr [[buffer(9)]],
    device const ushort* long_lo [[buffer(10)]], device const char* long_hw [[buffer(11)]],
    device const float* rscale [[buffer(12)]], device const float* dr_in [[buffer(13)]],
    device float* v [[buffer(14)]], device float* adapt [[buffer(15)]],
    device float* dr_out [[buffer(16)]], device const float* pr_in [[buffer(17)]],
    device const float* spk_in [[buffer(18)]], device const float* a_vec [[buffer(19)]],
    device const float* b_vec [[buffer(20)]],
    constant uint& n_long [[buffer(21)]], constant uint& n_med [[buffer(22)]],
    constant uint& n_slices [[buffer(23)]], constant uint& sgs_per_tg [[buffer(24)]],
    constant float& gain_rr [[buffer(25)]], constant float& adapt_gain [[buffer(26)]],
    constant float& a_ad [[buffer(27)]],
    uint gid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    if (gid < n_long) {
        uint row = (uint)long_rows[gid];
        int start = long_ptr[gid]; int end = long_ptr[gid + 1];
        float acc = 0.0f;
        int stride = (int)(sgs_per_tg * 32u);
        for (int j = start + (int)lid; j < end; j += stride) {
            int hw = (int)long_hw[j];
            acc += (float)(hw >> 1) * dr_in[(uint)long_lo[j] | (((uint)hw & 1u) << 16)];
        }
        acc = simd_sum(acc);
        threadgroup float smem[32];
        if (lane == 0) smem[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 32u) {
            float s = (lid < sgs_per_tg) ? smem[lid] : 0.0f;
            s = simd_sum(s);
            if (lid == 0) {
                float y = s * rscale[row];
                float d = dr_in[row];
                float inp = (gain_rr * y + pr_in[row] - adapt_gain * adapt[row]) + spk_in[row];
                float vv = inp + (v[row] - inp) * a_vec[row];
                v[row] = vv;
                adapt[row] = d + (adapt[row] - d) * a_ad;
                float bb = b_vec[row];
                dr_out[row] = clamp(vv + bb, 0.0f, 1.0f) - bb;
            }
        }
        return;
    }
    uint sg_id = (gid - n_long) * sgs_per_tg + sg;
    if (sg_id < n_med) {
        uint row = (uint)med_rows[sg_id];
        int start = med_ptr[sg_id]; int end = med_ptr[sg_id + 1];
        float acc = 0.0f;
        for (int j = start + (int)lane; j < end; j += 32) {
            int hw = (int)med_hw[j];
            acc += (float)(hw >> 1) * dr_in[(uint)med_lo[j] | (((uint)hw & 1u) << 16)];
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            float y = acc * rscale[row];
            float d = dr_in[row];
            float inp = (gain_rr * y + pr_in[row] - adapt_gain * adapt[row]) + spk_in[row];
            float vv = inp + (v[row] - inp) * a_vec[row];
            v[row] = vv;
            adapt[row] = d + (adapt[row] - d) * a_ad;
            float bb = b_vec[row];
            dr_out[row] = clamp(vv + bb, 0.0f, 1.0f) - bb;
        }
        return;
    }
    uint s = sg_id - n_med;
    if (s >= n_slices) return;
    int row = slice_rows[s * 32u + lane];
    int len2 = slice_len2[s];
    int base = slice_ptr[s] + (int)lane;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint col = 0u;
    int k = 0;
    for (; k + 1 < len2; k += 2) {
        short2 p0 = sell_tok2[base + k * 32];
        int w0 = (int)p0.x >> 9; uint d0 = (uint)((int)p0.x & 511);
        col += (w0 == 0) ? (d0 << 8) : d0;
        acc0 += (float)w0 * dr_in[col];
        int w1 = (int)p0.y >> 9; uint d1 = (uint)((int)p0.y & 511);
        col += (w1 == 0) ? (d1 << 8) : d1;
        acc1 += (float)w1 * dr_in[col];

        short2 p1 = sell_tok2[base + (k + 1) * 32];
        int w2 = (int)p1.x >> 9; uint d2 = (uint)((int)p1.x & 511);
        col += (w2 == 0) ? (d2 << 8) : d2;
        acc0 += (float)w2 * dr_in[col];
        int w3 = (int)p1.y >> 9; uint d3 = (uint)((int)p1.y & 511);
        col += (w3 == 0) ? (d3 << 8) : d3;
        acc1 += (float)w3 * dr_in[col];
    }
    if (k < len2) {
        short2 p0 = sell_tok2[base + k * 32];
        int w0 = (int)p0.x >> 9; uint d0 = (uint)((int)p0.x & 511);
        col += (w0 == 0) ? (d0 << 8) : d0;
        acc0 += (float)w0 * dr_in[col];
        int w1 = (int)p0.y >> 9; uint d1 = (uint)((int)p0.y & 511);
        col += (w1 == 0) ? (d1 << 8) : d1;
        acc1 += (float)w1 * dr_in[col];
    }
    if (row >= 0) {
        float y = (acc0 + acc1) * rscale[row];
        float d = dr_in[row];
        float inp = (gain_rr * y + pr_in[row] - adapt_gain * adapt[row]) + spk_in[row];
        float vv = inp + (v[row] - inp) * a_vec[row];
        v[row] = vv;
        adapt[row] = d + (adapt[row] - d) * a_ad;
        float bb = b_vec[row];
        dr_out[row] = clamp(vv + bb, 0.0f, 1.0f) - bb;
    }
}

// Standalone matvec for MetalSELL16 (used by tests and non-fused callers).
kernel void sell32_k2_d9w7_matvec(
    device const int* slice_rows [[buffer(0)]], device const int* slice_ptr [[buffer(1)]],
    device const int* slice_len2 [[buffer(2)]], device const short2* sell_tok2 [[buffer(3)]],
    device const int* med_rows [[buffer(4)]], device const int* med_ptr [[buffer(5)]],
    device const ushort* med_lo [[buffer(6)]], device const char* med_hw [[buffer(7)]],
    device const int* long_rows [[buffer(8)]], device const int* long_ptr [[buffer(9)]],
    device const ushort* long_lo [[buffer(10)]], device const char* long_hw [[buffer(11)]],
    device const float* rscale [[buffer(12)]], device const float* x [[buffer(13)]],
    device float* y [[buffer(14)]],
    constant uint& n_long [[buffer(15)]], constant uint& n_med [[buffer(16)]],
    constant uint& n_slices [[buffer(17)]], constant uint& sgs_per_tg [[buffer(18)]],
    constant float& gain [[buffer(19)]],
    uint gid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    if (gid < n_long) {
        uint row = (uint)long_rows[gid];
        int start = long_ptr[gid]; int end = long_ptr[gid + 1];
        float acc = 0.0f;
        int stride = (int)(sgs_per_tg * 32u);
        for (int j = start + (int)lid; j < end; j += stride) {
            int hw = (int)long_hw[j];
            acc += (float)(hw >> 1) * x[(uint)long_lo[j] | (((uint)hw & 1u) << 16)];
        }
        acc = simd_sum(acc);
        threadgroup float smem[32];
        if (lane == 0) smem[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 32u) {
            float v = (lid < sgs_per_tg) ? smem[lid] : 0.0f;
            v = simd_sum(v);
            if (lid == 0) y[row] = v * rscale[row] * gain;
        }
        return;
    }
    uint sg_id = (gid - n_long) * sgs_per_tg + sg;
    if (sg_id < n_med) {
        uint row = (uint)med_rows[sg_id];
        int start = med_ptr[sg_id]; int end = med_ptr[sg_id + 1];
        float acc = 0.0f;
        for (int j = start + (int)lane; j < end; j += 32) {
            int hw = (int)med_hw[j];
            acc += (float)(hw >> 1) * x[(uint)med_lo[j] | (((uint)hw & 1u) << 16)];
        }
        acc = simd_sum(acc);
        if (lane == 0) y[row] = acc * rscale[row] * gain;
        return;
    }
    uint s = sg_id - n_med;
    if (s >= n_slices) return;
    int row = slice_rows[s * 32u + lane];
    int len2 = slice_len2[s];
    int base = slice_ptr[s] + (int)lane;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint col = 0u;
    int k = 0;
    for (; k + 1 < len2; k += 2) {
        short2 p0 = sell_tok2[base + k * 32];
        int w0 = (int)p0.x >> 9; uint d0 = (uint)((int)p0.x & 511);
        col += (w0 == 0) ? (d0 << 8) : d0;
        acc0 += (float)w0 * x[col];
        int w1 = (int)p0.y >> 9; uint d1 = (uint)((int)p0.y & 511);
        col += (w1 == 0) ? (d1 << 8) : d1;
        acc1 += (float)w1 * x[col];

        short2 p1 = sell_tok2[base + (k + 1) * 32];
        int w2 = (int)p1.x >> 9; uint d2 = (uint)((int)p1.x & 511);
        col += (w2 == 0) ? (d2 << 8) : d2;
        acc0 += (float)w2 * x[col];
        int w3 = (int)p1.y >> 9; uint d3 = (uint)((int)p1.y & 511);
        col += (w3 == 0) ? (d3 << 8) : d3;
        acc1 += (float)w3 * x[col];
    }
    if (k < len2) {
        short2 p0 = sell_tok2[base + k * 32];
        int w0 = (int)p0.x >> 9; uint d0 = (uint)((int)p0.x & 511);
        col += (w0 == 0) ? (d0 << 8) : d0;
        acc0 += (float)w0 * x[col];
        int w1 = (int)p0.y >> 9; uint d1 = (uint)((int)p0.y & 511);
        col += (w1 == 0) ? (d1 << 8) : d1;
        acc1 += (float)w1 * x[col];
    }
    if (row >= 0) y[row] = (acc0 + acc1) * rscale[row] * gain;
}

// Gather optic state into Morton-permuted buffers (called only when external state changed).
kernel void gather_optic_state(device const int* perm [[buffer(0)]],
                               device const float* v [[buffer(1)]], device const float* adapt [[buffer(2)]],
                               device float* v_p [[buffer(3)]], device float* adapt_p [[buffer(4)]],
                               constant uint& n [[buffer(5)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    uint src = (uint)perm[tid];
    v_p[tid] = v[src];
    adapt_p[tid] = adapt[src];
}

// Scatter permuted optic state back to public rate_idx order in one launch.
kernel void scatter_optic_state(device const int* perm [[buffer(0)]],
                                device const float* v_p [[buffer(1)]], device const float* adapt_p [[buffer(2)]],
                                device const float* dr_p [[buffer(3)]],
                                device float* v [[buffer(4)]], device float* adapt [[buffer(5)]],
                                device float* dr [[buffer(6)]],
                                constant uint& n [[buffer(7)]], constant uint& write_dr [[buffer(8)]],
                                uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    uint dst = (uint)perm[tid];
    v[dst] = v_p[tid];
    adapt[dst] = adapt_p[tid];
    if (write_dr) dr[dst] = dr_p[tid];
}

// Gather spiking rates into optic feedback vector s = clamp(rate[b, spk_idx[j]] / 100, 0, 3).
kernel void gather_spk_rate(device const int* spk_idx [[buffer(0)]], device const float* rate [[buffer(1)]],
                            device float* out [[buffer(2)]], constant uint& N [[buffer(3)]],
                            constant uint& n_spk [[buffer(4)]], constant uint& B [[buffer(5)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid >= B * n_spk) return;
    uint b = tid / n_spk; uint j = tid - b * n_spk;
    float s = rate[b * N + (uint)spk_idx[j]] * 0.01f;
    out[tid] = clamp(s, 0.0f, 3.0f);
}

// Scatter clamped optic output directly into drive[:, spk_idx] without touching frozen cells.
kernel void scatter_optic_drive(device const int* spk_idx [[buffer(0)]], device const float* src [[buffer(1)]],
                                device float* drive [[buffer(2)]], constant float& gain_out [[buffer(3)]],
                                constant float& clip_mv [[buffer(4)]], constant uint& N [[buffer(5)]],
                                constant uint& n_spk [[buffer(6)]], constant uint& B [[buffer(7)]],
                                uint tid [[thread_position_in_grid]]) {
    if (tid >= B * n_spk) return;
    uint b = tid / n_spk; uint j = tid - b * n_spk;
    drive[b * N + (uint)spk_idx[j]] = clamp(src[tid] * gain_out, -clip_mv, clip_mv);
}

// Fused sensory Poisson probability write into both brain.poisson_p and _base_poisson in one launch.
kernel void scatter_poisson(device const int* idx [[buffer(0)]], device const float* hz [[buffer(1)]],
                            device float* poisson_p [[buffer(2)]], device float* base_p [[buffer(3)]],
                            constant float& scale [[buffer(4)]], constant uint& N [[buffer(5)]],
                            constant uint& M [[buffer(6)]], constant uint& B [[buffer(7)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid >= B * M) return;
    uint b = tid / M; uint j = tid - b * M;
    float p = hz[tid] * scale;
    uint dst = b * N + (uint)idx[j];
    poisson_p[dst] = p;
    base_p[dst] = p;
}

// Active-only B=1 LIF update with spike-list append and next-slot counter clear (zero extra clear launch).
kernel void lif_active_list(device const int* active_ids [[buffer(0)]],
                            device float* v [[buffer(1)]], device float* g [[buffer(2)]],
                            device const float* drive [[buffer(3)]], device float* adapt [[buffer(4)]],
                            device float* refrac [[buffer(5)]], device const float* poisson_p [[buffer(6)]],
                            device const float* rnd [[buffer(7)]], device float* res [[buffer(8)]],
                            device const float* std_u [[buffer(9)]], device float* spikes [[buffer(10)]],
                            device float* out_buf [[buffer(11)]], device float* rate [[buffer(12)]],
                            device float* counts [[buffer(13)]], device const float* P [[buffer(14)]],
                            device atomic_uint* spk_cnt [[buffer(15)]], device int* spk_idx [[buffer(16)]],
                            device float* spk_val [[buffer(17)]], device uint* clear_cnt [[buffer(18)]],
                            constant uint& n_act [[buffer(19)]], constant uint& flags [[buffer(20)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) clear_cnt[0] = 0u;
    if (tid >= n_act) return;
    uint i = (uint)active_ids[tid];
    float gv = g[i];
    if ((flags & 16u) && gv != 0.0f) g[i] = gv * P[11];
    float target = P[0] + gv + drive[i] - adapt[i];
    float vv = target + (v[i] - target) * P[3];
    float rf = refrac[i];
    if (rf > 0.0f) vv = P[1];
    rf = max(rf - P[4], 0.0f);
    float s = (vv >= P[2] ? 1.0f : 0.0f);
    if (flags & 1u) {
        float forced = rnd[i] < poisson_p[i] ? 1.0f : 0.0f;
        s = max(s, forced);
    }
    bool fired = s > 0.0f;
    if (fired) { vv = P[1]; rf = P[5]; }
    v[i] = vv; refrac[i] = rf;
    if (flags & 8u) adapt[i] = adapt[i] * P[7] + s * P[6];
    float out_v = s;
    if (flags & 2u) {
        float r = res[i];
        out_v = s * r;
        if (fired) r = r * (1.0f - std_u[i]);
        res[i] = 1.0f - (1.0f - r) * P[8];
    }
    out_buf[i] = out_v;
    spikes[i] = s;
    if (flags & 4u) counts[i] += s;
    rate[i] = rate[i] * P[9] + s * P[10];
    if (out_v != 0.0f) {
        uint pos = atomic_fetch_add_explicit(spk_cnt, 1u, memory_order_relaxed);
        spk_idx[pos] = (int)i;
        spk_val[pos] = out_v;
    }
}

// Grid-stride scatter from compact B=1 spike list (handles 0..n_act spikes without overflow).
kernel void scatter_from_list(device const int* out_ptr [[buffer(0)]],
                              device const int* out_post [[buffer(1)]],
                              device const float* out_w [[buffer(2)]],
                              device const uint* spk_cnt [[buffer(3)]],
                              device const int* spk_idx [[buffer(4)]],
                              device const float* spk_val [[buffer(5)]],
                              device atomic_float* g [[buffer(6)]],
                              constant uint& total_simds [[buffer(7)]],
                              uint tid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint cnt = spk_cnt[0];
    for (uint s = tid >> 5; s < cnt; s += total_simds) {
        int pre = spk_idx[s];
        float sx = spk_val[s];
        int end = out_ptr[pre + 1];
        for (int j = out_ptr[pre] + (int)lane; j < end; j += 32) {
            atomic_fetch_add_explicit(&g[out_post[j]], out_w[j] * sx, memory_order_relaxed);
        }
    }
}

// Compact contiguous active-only B=1 LIF kernels: eliminate 27,188 scattered cache-line holes across 167k neurons.
kernel void gather_brain_state(device const int* active_ids [[buffer(0)]],
                               device const float* v [[buffer(1)]], device const float* g [[buffer(2)]],
                               device const float* drive [[buffer(3)]], device const float* adapt [[buffer(4)]],
                               device const float* refrac [[buffer(5)]], device const float* poisson_p [[buffer(6)]],
                               device const float* res [[buffer(7)]], device const float* std_u [[buffer(8)]],
                               device const float* rate [[buffer(9)]], device const float* counts [[buffer(10)]],
                               device float* vc [[buffer(11)]], device float* gc [[buffer(12)]],
                               device float* dc [[buffer(13)]], device float* adc [[buffer(14)]],
                               device float* rfc [[buffer(15)]], device float* ppc [[buffer(16)]],
                               device float* rsc [[buffer(17)]], device float* suc [[buffer(18)]],
                               device float* rtc [[buffer(19)]], device float* cnc [[buffer(20)]],
                               constant uint& n_act [[buffer(21)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= n_act) return;
    uint i = (uint)active_ids[tid];
    vc[tid] = v[i]; gc[tid] = g[i]; dc[tid] = drive[i]; adc[tid] = adapt[i];
    rfc[tid] = refrac[i]; ppc[tid] = poisson_p[i]; rsc[tid] = res[i];
    suc[tid] = std_u[i]; rtc[tid] = rate[i]; cnc[tid] = counts[i];
}

kernel void gather_brain_inputs(device const int* active_ids [[buffer(0)]],
                                device const float* drive [[buffer(1)]], device const float* poisson_p [[buffer(2)]],
                                device float* dc [[buffer(3)]], device float* ppc [[buffer(4)]],
                                constant uint& n_act [[buffer(5)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= n_act) return;
    uint i = (uint)active_ids[tid];
    dc[tid] = drive[i];
    ppc[tid] = poisson_p[i];
}

// Compact B=1 LIF step over contiguous [0..n_act-1] state.
// flags: 1 poisson, 2 std, 4 record counts, 8 adapt, 16 pre-decay g, 64 write spikes_c, 128 write full out_buf[active_ids[tid]].
kernel void lif_compact_list(device float* v [[buffer(0)]], device float* g [[buffer(1)]],
                             device const float* drive [[buffer(2)]], device float* adapt [[buffer(3)]],
                             device float* refrac [[buffer(4)]], device const float* poisson_p [[buffer(5)]],
                             device const float* rnd [[buffer(6)]], device float* res [[buffer(7)]],
                             device const float* std_u [[buffer(8)]], device float* rate [[buffer(9)]],
                             device float* counts [[buffer(10)]], device const int* active_ids [[buffer(11)]],
                             device float* spikes_c [[buffer(12)]], device float* out_buf [[buffer(13)]],
                             device const float* P [[buffer(14)]],
                             device atomic_uint* spk_cnt [[buffer(15)]], device int* spk_idx [[buffer(16)]],
                             device float* spk_val [[buffer(17)]], device uint* clear_cnt [[buffer(18)]],
                             constant uint& n_act [[buffer(19)]], constant uint& flags [[buffer(20)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) clear_cnt[0] = 0u;
    if (tid >= n_act) return;
    float gv = g[tid];
    if ((flags & 16u) && gv != 0.0f) g[tid] = gv * P[11];
    float ad = adapt[tid];
    float target = P[0] + gv + drive[tid] - ad;
    float vo = v[tid];
    float vv = target + (vo - target) * P[3];
    float rf = refrac[tid];
    if (rf > 0.0f) {
        vv = P[1];
        rf = max(rf - P[4], 0.0f);
        refrac[tid] = rf;
    }
    float s = (vv >= P[2] ? 1.0f : 0.0f);
    if (flags & 1u) {
        float pp = poisson_p[tid];
        if (pp > 0.0f && rnd[(uint)active_ids[tid]] < pp) s = 1.0f;
    }
    bool fired = s > 0.0f;
    if (fired) {
        vv = P[1];
        refrac[tid] = P[5];
    }
    if (vv != vo) v[tid] = vv;
    if (flags & 8u) {
        if (ad != 0.0f || fired) adapt[tid] = ad * P[7] + s * P[6];
    }
    float out_v = s;
    if (flags & 2u) {
        float r = res[tid];
        if (fired) {
            out_v = r;
            r = r * (1.0f - std_u[tid]);
            res[tid] = 1.0f - (1.0f - r) * P[8];
        } else if (r != 1.0f) {
            res[tid] = 1.0f - (1.0f - r) * P[8];
        }
    }
    if (flags & 128u) out_buf[(uint)active_ids[tid]] = out_v;
    if (flags & 64u) spikes_c[tid] = s;
    if (fired && (flags & 4u)) counts[tid] += s;
    float rt = rate[tid];
    if (rt != 0.0f || fired) rate[tid] = rt * P[9] + s * P[10];
    if (out_v != 0.0f) {
        uint pos = atomic_fetch_add_explicit(spk_cnt, 1u, memory_order_relaxed);
        spk_idx[pos] = (int)tid;
        spk_val[pos] = out_v;
    }
}

kernel void scatter_brain_state(device const int* active_ids [[buffer(0)]],
                                device const float* vc [[buffer(1)]], device const float* gc [[buffer(2)]],
                                device const float* adc [[buffer(3)]], device const float* rfc [[buffer(4)]],
                                device const float* rsc [[buffer(5)]], device const float* rtc [[buffer(6)]],
                                device const float* spkc [[buffer(7)]], device const float* cntc [[buffer(8)]],
                                device float* v [[buffer(9)]], device float* g [[buffer(10)]],
                                device float* ad [[buffer(11)]], device float* rf [[buffer(12)]],
                                device float* rs [[buffer(13)]], device float* rt [[buffer(14)]],
                                device float* spk [[buffer(15)]], device float* cnt [[buffer(16)]],
                                constant uint& n_act [[buffer(17)]], constant uint& write_cnt [[buffer(18)]],
                                uint tid [[thread_position_in_grid]]) {
    if (tid >= n_act) return;
    uint i = (uint)active_ids[tid];
    v[i] = vc[tid]; g[i] = gc[tid]; ad[i] = adc[tid]; rf[i] = rfc[tid];
    rs[i] = rsc[tid]; rt[i] = rtc[tid]; spk[i] = spkc[tid];
    if (write_cnt) cnt[i] = cntc[tid];
}

// Single-threadgroup mean(|x|) reduction for RoomUI batched readback (no temp abs allocation).
kernel void abs_mean(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                     constant uint& n [[buffer(2)]],
                     uint lid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    float sum = 0.0f;
    for (uint j = lid; j < n; j += 256u) sum += fabs(x[j]);
    sum = simd_sum(sum);
    threadgroup float smem[8];
    if (lane == 0u) smem[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 8u) {
        float v = smem[lid];
        v += simd_shuffle_down(v, 4);
        v += simd_shuffle_down(v, 2);
        v += simd_shuffle_down(v, 1);
        if (lid == 0u) out[0] = n ? v / (float)n : 0.0f;
    }
}

// Extract R1-R6 (family 0) contrast values into a contiguous 1D vector for batched RoomUI readback.
kernel void extract_r16_contrast(device const float* contrast [[buffer(0)]], device float* out [[buffer(1)]],
                                 constant uint& n_col [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= n_col) return;
    out[tid] = contrast[tid * 5u];
}

// ------------------------------------------------------------------ Conductance-based shunting LIF + split monoamines

kernel void decay_shunt_all(device float* g_e [[buffer(0)]], device float* g_i [[buffer(1)]],
                            device float* g_mono [[buffer(2)]], constant float& a_s [[buffer(3)]],
                            constant float& a_da [[buffer(4)]], constant float& a_oa [[buffer(5)]],
                            constant float& a_ht [[buffer(6)]], constant uint& n_act [[buffer(7)]],
                            constant uint& do_mono [[buffer(8)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= n_act) return;
    float ge = g_e[tid]; if (ge != 0.0f) g_e[tid] = ge * a_s;
    float gi = g_i[tid]; if (gi != 0.0f) g_i[tid] = gi * a_s;
    if (do_mono) {
        float gd = g_mono[tid]; if (gd != 0.0f) g_mono[tid] = gd * a_da;
        float go = g_mono[n_act + tid]; if (go != 0.0f) g_mono[n_act + tid] = go * a_oa;
        float gh = g_mono[2u * n_act + tid]; if (gh != 0.0f) g_mono[2u * n_act + tid] = gh * a_ht;
    }
}

kernel void scatter_from_list_ei(device const int* out_ptr [[buffer(0)]],
                                 device const int* out_post [[buffer(1)]],
                                 device const float* out_w [[buffer(2)]],
                                 device const uint* spk_cnt [[buffer(3)]],
                                 device const int* spk_idx [[buffer(4)]],
                                 device const float* spk_val [[buffer(5)]],
                                 device atomic_float* g_e [[buffer(6)]],
                                 device atomic_float* g_i [[buffer(7)]],
                                 device const int* m_ptr [[buffer(8)]],
                                 device const int* m_post [[buffer(9)]],
                                 device const float* m_w [[buffer(10)]],
                                 device const char* m_ch [[buffer(11)]],
                                 device atomic_float* g_mono [[buffer(12)]],
                                 constant float& inv_df_e [[buffer(13)]],
                                 constant float& inv_df_i [[buffer(14)]],
                                 constant uint& n_act [[buffer(15)]],
                                 constant uint& do_mono [[buffer(16)]],
                                 constant uint& total_simds [[buffer(17)]],
                                 uint tid [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint cnt = spk_cnt[0];
    for (uint s = tid >> 5; s < cnt; s += total_simds) {
        int pre = spk_idx[s];
        float sx = spk_val[s];
        int end = out_ptr[pre + 1];
        for (int j = out_ptr[pre] + (int)lane; j < end; j += 32) {
            float w = out_w[j];
            if (w > 0.0f) {
                atomic_fetch_add_explicit(&g_e[out_post[j]], (w * inv_df_e) * sx, memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&g_i[out_post[j]], ((-w) * inv_df_i) * sx, memory_order_relaxed);
            }
        }
        if (do_mono) {
            int m_start = m_ptr[pre];
            int m_end = m_ptr[pre + 1];
            for (int j = m_start + (int)lane; j < m_end; j += 32) {
                atomic_fetch_add_explicit(&g_mono[(uint)m_ch[j] * n_act + (uint)m_post[j]],
                                          m_w[j] * sx, memory_order_relaxed);
            }
        }
    }
}

static inline uint pcg_hash32(uint x) {
    uint st = x * 747796405u + 2891336453u;
    uint w = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u;
    return (w >> 22u) ^ w;
}

// Stateless zero-mean unit-variance triangular fluctuation in [-sqrt(6), +sqrt(6)], matched bit-for-bit on Torch.
static inline float shunt_noise_unit(uint gid_n, uint step_id, uint seed) {
    uint h1 = pcg_hash32(gid_n ^ (step_id * 1664525u + seed * 1013904223u));
    uint h2 = pcg_hash32(h1 ^ 0x9e3779b9u);
    float u1 = (float)(h1 >> 8) * (1.0f / 16777216.0f);
    float u2 = (float)(h2 >> 8) * (1.0f / 16777216.0f);
    return (u1 + u2 - 1.0f) * 2.44948974f;
}

// P: [0:v_rest, 1:v_reset, 2:v_th, 3:dt/tau_m, 4:dt, 5:t_ref, 6:adapt_jump, 7:a_ad,
//     8:a_std, 9:a_r, 10:rate_gain, 11:a_s, 12:e_exc, 13:e_inh, 14:bg_drive, 15:bg_noise_mv,
//     16:a_da, 17:a_oa, 18:a_ht, 19:oa_gain_scale, 20:mono_clip_mv]
kernel void lif_compact_shunt(device float* v [[buffer(0)]], device float* g_e [[buffer(1)]],
                              device float* g_i [[buffer(2)]], device float* g_mono [[buffer(3)]],
                              device float* g_eff [[buffer(4)]], device const float* drive [[buffer(5)]],
                              device float* adapt [[buffer(6)]], device float* refrac [[buffer(7)]],
                              device const float* poisson_p [[buffer(8)]], device const float* rnd [[buffer(9)]],
                              device float* res [[buffer(10)]], device const float* std_u [[buffer(11)]],
                              device float* rate [[buffer(12)]], device float* counts [[buffer(13)]],
                              device const int* active_ids [[buffer(14)]], device float* spikes_c [[buffer(15)]],
                              device float* out_buf [[buffer(16)]], device const float* P [[buffer(17)]],
                              device atomic_uint* spk_cnt [[buffer(18)]], device int* spk_idx [[buffer(19)]],
                              device float* spk_val [[buffer(20)]], device uint* clear_cnt [[buffer(21)]],
                              device const float* bg_mask [[buffer(22)]],
                              constant uint& n_act [[buffer(23)]], constant uint& flags [[buffer(24)]],
                              constant uint& step_id [[buffer(25)]], constant uint& noise_seed [[buffer(26)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) clear_cnt[0] = 0u;
    if (tid >= n_act) return;
    uint gid_n = (uint)active_ids[tid];
    float ge = g_e[tid]; float gi = g_i[tid];
    if (flags & 16u) {
        if (ge != 0.0f) g_e[tid] = ge * P[11];
        if (gi != 0.0f) g_i[tid] = gi * P[11];
    }
    float g_da = g_mono[tid];
    float g_oa = g_mono[n_act + tid];
    float g_ht = g_mono[2u * n_act + tid];
    if (flags & 16u) {
        if (g_da != 0.0f) g_mono[tid] = g_da * P[16];
        if (g_oa != 0.0f) g_mono[n_act + tid] = g_oa * P[17];
        if (g_ht != 0.0f) g_mono[2u * n_act + tid] = g_ht * P[18];
    }
    float oa_mult = clamp(1.0f + g_oa * P[19], 0.25f, 2.5f);
    float ge_eff = ge * oa_mult;
    float mono_mv = clamp(g_da + g_ht, -P[20], P[20]);
    float ad = adapt[tid];
    float g_tot = 1.0f + ge_eff + gi;
    float bm = bg_mask[tid];
    float v_noise = (P[15] > 0.0f && bm != 0.0f) ? (P[15] * shunt_noise_unit(gid_n, step_id, noise_seed)) : 0.0f;
    float bg = bm * P[14] + v_noise;
    float v_inf = (P[0] + ge_eff * P[12] + gi * P[13] + drive[tid] - ad + bg + mono_mv) / g_tot;
    float vo = v[tid];
    float vv = v_inf + (vo - v_inf) * exp(-P[3] * g_tot);
    float rf = refrac[tid];
    if (rf > 0.0f) {
        vv = P[1];
        rf = max(rf - P[4], 0.0f);
        refrac[tid] = rf;
    }
    float s = (vv >= P[2] ? 1.0f : 0.0f);
    if (flags & 1u) {
        float pp = poisson_p[tid];
        if (pp > 0.0f && rnd[gid_n] < pp) s = 1.0f;
    }
    bool fired = s > 0.0f;
    if (fired) { vv = P[1]; refrac[tid] = P[5]; }
    if (vv != vo) v[tid] = vv;
    if (flags & 64u) {
        g_eff[tid] = ge_eff * (P[12] - vo) + gi * (P[13] - vo);
        spikes_c[tid] = s;
    }
    if (flags & 8u) {
        if (ad != 0.0f || fired) adapt[tid] = ad * P[7] + s * P[6];
    }
    float out_v = s;
    if (flags & 2u) {
        float r = res[tid];
        if (fired) {
            out_v = r;
            r = r * (1.0f - std_u[tid]);
            res[tid] = 1.0f - (1.0f - r) * P[8];
        } else if (r != 1.0f) {
            res[tid] = 1.0f - (1.0f - r) * P[8];
        }
    }
    if (flags & 128u) out_buf[gid_n] = out_v;
    if (fired && (flags & 4u)) counts[tid] += s;
    float rt = rate[tid];
    if (rt != 0.0f || fired) rate[tid] = rt * P[9] + s * P[10];
    if (out_v != 0.0f) {
        uint pos = atomic_fetch_add_explicit(spk_cnt, 1u, memory_order_relaxed);
        spk_idx[pos] = (int)tid;
        spk_val[pos] = out_v;
    }
}

kernel void gather_shunt_state(device const int* active_ids [[buffer(0)]],
                               device const float* g_exc [[buffer(1)]], device const float* g_inh [[buffer(2)]],
                               device const float* g_slow_cls [[buffer(3)]],
                               device float* ge_c [[buffer(4)]], device float* gi_c [[buffer(5)]],
                               device float* gm_c [[buffer(6)]],
                               constant int& idx_da [[buffer(7)]], constant int& idx_oa [[buffer(8)]],
                               constant int& idx_ht [[buffer(9)]], constant uint& N [[buffer(10)]],
                               constant uint& n_act [[buffer(11)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= n_act) return;
    uint i = (uint)active_ids[tid];
    ge_c[tid] = g_exc[i];
    gi_c[tid] = g_inh[i];
    gm_c[tid] = (idx_da >= 0) ? g_slow_cls[(uint)idx_da * N + i] : 0.0f;
    gm_c[n_act + tid] = (idx_oa >= 0) ? g_slow_cls[(uint)idx_oa * N + i] : 0.0f;
    gm_c[2u * n_act + tid] = (idx_ht >= 0) ? g_slow_cls[(uint)idx_ht * N + i] : 0.0f;
}

kernel void scatter_shunt_state(device const int* active_ids [[buffer(0)]],
                                device const float* ge_c [[buffer(1)]], device const float* gi_c [[buffer(2)]],
                                device const float* gm_c [[buffer(3)]],
                                device float* g_exc [[buffer(4)]], device float* g_inh [[buffer(5)]],
                                device float* g_slow_cls [[buffer(6)]], device float* g_slow [[buffer(7)]],
                                constant int& idx_da [[buffer(8)]], constant int& idx_oa [[buffer(9)]],
                                constant int& idx_ht [[buffer(10)]], constant uint& N [[buffer(11)]],
                                constant uint& n_act [[buffer(12)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= n_act) return;
    uint i = (uint)active_ids[tid];
    g_exc[i] = ge_c[tid];
    g_inh[i] = gi_c[tid];
    float s = 0.0f;
    if (idx_da >= 0) { float v = gm_c[tid]; g_slow_cls[(uint)idx_da * N + i] = v; s += v; }
    if (idx_oa >= 0) { float v = gm_c[n_act + tid]; g_slow_cls[(uint)idx_oa * N + i] = v; s += v; }
    if (idx_ht >= 0) { float v = gm_c[2u * n_act + tid]; g_slow_cls[(uint)idx_ht * N + i] = v; s += v; }
    g_slow[i] = s;
}
"""

_LIB = None
GROUP = 256          # threads per threadgroup (a multiple of the 32-lane SIMD width)
SPMV_GROUP = 512     # higher occupancy on Apple Silicon for memory-bound SpMV


def available() -> bool:
    """Metal kernels can be used: MPS present, torch has compile_shader, not disabled by FLYVERSE_METAL=0."""
    if os.environ.get("FLYVERSE_METAL", "1") == "0":
        return False
    return bool(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"))


def use(device, explicit=None) -> bool:
    """Backend decision for a component on `device`: explicit True/False, else auto (MPS and available)."""
    if explicit is not None:
        if explicit and not (torch.device(device).type == "mps" and available()):
            raise ValueError("Metal kernels need an MPS device with torch.mps.compile_shader (and FLYVERSE_METAL != 0)")
        return bool(explicit)
    return torch.device(device).type == "mps" and available()


def lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(SOURCE)
    return _LIB


def _c(t: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """The kernels read raw storage: a non-contiguous tensor would be silently misread."""
    if not t.is_contiguous():
        raise ValueError("Metal kernels need contiguous tensors")
    if t.dtype != dtype:
        raise ValueError(f"expected {dtype}, got {t.dtype}")
    return t


class MetalCSR:
    """A scipy sparse matrix on the GPU for batched matrix-vector products y (B, rows) = M @ x (B, cols).

    Uses lossless segmented uint16 column indices when n_cols <= 131,072 (halving index bandwidth)
    and transposed float4/2xfloat4 batch tiling when B > 1 (sharing matrix reads across flies)."""

    def __init__(self, M: sp.spmatrix, device):
        M = sp.csr_matrix(M, dtype=np.float32)
        if not M.has_canonical_format:
            M.sum_duplicates()
        if not M.has_sorted_indices:
            M.sort_indices()
        if M.nnz >= 2**31:
            raise ValueError("MetalCSR needs fewer than 2^31 nonzeros")
        self.shape = tuple(int(s) for s in M.shape)
        self.nnz = int(M.nnz)
        self.device = torch.device(device)
        rows, cols = self.shape
        self.indptr = torch.from_numpy(M.indptr.astype(np.int32, copy=False)).to(self.device)
        vals_np = M.data.astype(np.float32, copy=False) if M.nnz else np.zeros(1, dtype=np.float32)
        self.values = torch.from_numpy(vals_np).to(self.device)
        self._xT_buf = None
        if cols <= 131072:
            self._seg16 = True
            self._has_hi = int(cols > 65536 and bool(M.nnz and M.indices.max() >= 65536))
            idx16 = (M.indices & 0xFFFF).astype(np.uint16).view(np.int16) if M.nnz else np.zeros(1, dtype=np.int16)
            self.idx16 = torch.from_numpy(idx16).to(self.device)
            if self._has_hi:
                nnz_row = np.diff(M.indptr)
                row_id = np.repeat(np.arange(rows, dtype=np.int32), nnz_row)
                low_cnt = np.bincount(row_id[M.indices < 65536], minlength=rows)
                self.mid = torch.from_numpy((M.indptr[:-1] + low_cnt).astype(np.int32)).to(self.device)
            else:
                self.mid = self.indptr  # unused placeholder when has_hi == 0
            self._indices32 = None
        else:
            self._seg16 = False
            self._has_hi = 0
            self.idx16 = None
            self.mid = None
            idx32_np = M.indices.astype(np.int32, copy=False) if M.nnz else np.zeros(1, dtype=np.int32)
            self._indices32 = torch.from_numpy(idx32_np).to(self.device)

    @property
    def indices(self) -> torch.Tensor:
        if self._indices32 is not None:
            return self._indices32
        # Reconstruct 32-bit indices only if explicitly inspected
        idx = self.idx16.to(torch.int32) & 0xFFFF
        if self._has_hi:
            indptr = self.indptr.cpu().numpy()
            mid = self.mid.cpu().numpy()
            idx_np = idx.cpu().numpy()
            for r in range(self.shape[0]):
                if mid[r] < indptr[r + 1]:
                    idx_np[mid[r]:indptr[r + 1]] += 65536
            idx = torch.from_numpy(idx_np).to(self.device)
        return idx

    def _xT(self, x: torch.Tensor, B_pad: int) -> torch.Tensor:
        B, cols = x.shape
        if self._xT_buf is None or self._xT_buf.shape != (cols, B_pad):
            self._xT_buf = torch.empty(cols, B_pad, dtype=torch.float32, device=self.device)
        if cols * B_pad:
            lib().transpose_pad(x, self._xT_buf, B, B_pad, cols, threads=cols * B_pad, group_size=GROUP)
        return self._xT_buf

    def matvec(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """x (B, cols) or (cols,) -> (B, rows) (or (rows,) for 1-D input)."""
        squeeze = x.dim() == 1
        x = _c(x[None] if squeeze else x)
        B, cols = x.shape
        rows = self.shape[0]
        if cols != self.shape[1]:
            raise ValueError(f"matvec: x has {cols} columns, matrix has {self.shape[1]}")
        y = torch.empty(B, rows, dtype=torch.float32, device=self.device) if out is None else _c(out)
        if rows and B:
            if self.nnz == 0:
                y.zero_()
            elif self._seg16:
                if B == 1:
                    lib().csr_spmv16_b1(self.indptr, self.mid, self.idx16, self.values, x, y,
                                        rows, self._has_hi, threads=rows * 8, group_size=GROUP)
                elif B <= 4:
                    xT = self._xT(x, 4)
                    lib().csr_spmv16_xT_b4(self.indptr, self.mid, self.idx16, self.values, xT, y,
                                           rows, B, self._has_hi, threads=rows * 32, group_size=SPMV_GROUP)
                else:
                    B8 = (B + 7) // 8
                    xT = self._xT(x, B8 * 8)
                    lib().csr_spmv16_xT_b8(self.indptr, self.mid, self.idx16, self.values, xT, y,
                                           rows, B, B8, self._has_hi, threads=B8 * rows * 32, group_size=SPMV_GROUP)
            else:
                lib().csr_spmv32(self.indptr, self._indices32, self.values, x, y,
                                 rows, cols, B, threads=B * rows * 32, group_size=SPMV_GROUP)
        return y[0] if squeeze else y

    def matvec_T(self, xT: torch.Tensor, B: int, out: torch.Tensor) -> torch.Tensor:
        """Segmented uint16 SpMM from pre-transposed padded xT (cols, B_pad) -> out (B, rows)."""
        rows = self.shape[0]
        if not (rows and B):
            return out
        if self.nnz == 0:
            out.zero_()
            return out
        if B <= 4:
            lib().csr_spmv16_xT_b4(self.indptr, self.mid, self.idx16, self.values, _c(xT), _c(out),
                                   rows, B, self._has_hi, threads=rows * 32, group_size=SPMV_GROUP)
        else:
            B8 = (B + 7) // 8
            lib().csr_spmv16_xT_b8(self.indptr, self.mid, self.idx16, self.values, _c(xT), _c(out),
                                   rows, B, B8, self._has_hi, threads=B8 * rows * 32, group_size=SPMV_GROUP)
        return out

    def _nnz(self) -> int:
        return self.nnz


class MetalSELL24:
    """Lossless 3-tier SELL-32 + 3-byte integer-factored (col17 + signed_w7) B=1 SpMV on Apple Silicon.

    Represents M[i, j] = row_scale[i] * c_int[i, j] exactly (splitting |c_int| > 63 into exact +-63 chunks),
    reaching ~87 GB/s (~92% of Apple M5 sustained DRAM bandwidth) with zero fidelity loss."""

    def __init__(self, M_int: sp.csr_matrix, row_scale: np.ndarray, device, *,
                 short_max: int = 256, med_max: int = 1536, sigma: int = 1024):
        M_int = sp.csr_matrix(M_int)
        if not M_int.has_canonical_format:
            M_int.sum_duplicates()
        if not M_int.has_sorted_indices:
            M_int.sort_indices()
        rows, cols = M_int.shape
        if cols > 131072:
            raise ValueError("MetalSELL24 requires n_cols <= 131072")
        self.shape = (int(rows), int(cols))
        self.nnz = int(M_int.nnz)
        self.device = torch.device(device)
        ip = M_int.indptr.astype(np.int32, copy=False)
        col = M_int.indices.astype(np.int32, copy=False)
        w = np.rint(M_int.data).astype(np.int32)
        if len(w):
            reps = np.maximum(1, (np.abs(w) + 62) // 63)
            if (reps > 1).any():
                nnz_ = np.diff(ip)
                rid_ = np.repeat(np.arange(rows, dtype=np.int32), nnz_)
                col_o = np.repeat(col, reps)
                rid_o = np.repeat(rid_, reps)
                starts = np.empty(len(reps), dtype=np.int32); starts[0] = 0
                np.cumsum(reps[:-1], out=starts[1:])
                w_o = np.empty(len(col_o), dtype=np.int8)
                single = reps == 1
                w_o[starts[single]] = w[single].astype(np.int8)
                for bi in np.flatnonzero(~single):
                    vv = int(w[bi]); sgn = 1 if vv > 0 else -1; rem = abs(vv); pos = int(starts[bi])
                    while rem > 0:
                        ch = min(63, rem); w_o[pos] = sgn * ch; pos += 1; rem -= ch
                cnt = np.bincount(rid_o, minlength=rows)
                ip_o = np.empty(rows + 1, dtype=np.int32); ip_o[0] = 0; np.cumsum(cnt, out=ip_o[1:])
            else:
                ip_o, col_o, w_o = ip, col, w.astype(np.int8)
                cnt = np.diff(ip_o)
            lo_all = (col_o & 0xFFFF).astype(np.uint16)
            hw_all = ((w_o.astype(np.int32) << 1) | ((col_o >> 16) & 1)).astype(np.int8)
        else:
            ip_o = np.zeros(rows + 1, dtype=np.int32)
            cnt = np.zeros(rows, dtype=np.int32)
            lo_all = np.zeros(0, dtype=np.uint16)
            hw_all = np.zeros(0, dtype=np.int8)

        def pack_csr(row_list):
            if not len(row_list):
                return (np.zeros(1, np.int32), np.zeros(2, np.int32),
                        np.zeros(1, np.int16), np.zeros(1, np.int8))
            lens = cnt[row_list]
            tot = int(lens.sum())
            grp = np.empty(len(row_list), dtype=np.int32); grp[0] = 0
            if len(row_list) > 1:
                np.cumsum(lens[:-1], out=grp[1:])
            k = np.arange(tot, dtype=np.int32) - np.repeat(grp, lens)
            src = np.repeat(ip_o[row_list], lens) + k
            ptr = np.empty(len(row_list) + 1, dtype=np.int32); ptr[0] = 0; np.cumsum(lens, out=ptr[1:])
            return row_list.astype(np.int32), ptr, lo_all[src].view(np.int16), hw_all[src]

        long_r = np.flatnonzero(cnt > med_max).astype(np.int32)
        med_r = np.flatnonzero((cnt > short_max) & (cnt <= med_max)).astype(np.int32)
        nz_short = np.flatnonzero((cnt > 0) & (cnt <= short_max)).astype(np.int32)
        zero_r = np.flatnonzero(cnt == 0).astype(np.int32)
        if len(nz_short):
            if sigma > 0:
                chunks = [nz_short[s0:s0 + sigma][np.argsort(-cnt[nz_short[s0:s0 + sigma]], kind="stable")]
                          for s0 in range(0, len(nz_short), sigma)]
                nz_short = np.concatenate(chunks)
            else:
                nz_short = nz_short[np.argsort(-cnt[nz_short], kind="stable")]
        # Append zero-nnz rows in trailing len=0 slices (0 data bytes) so every row 0..rows-1 is written.
        reg_r = np.concatenate([nz_short, zero_r]) if len(zero_r) else nz_short
        n_reg = len(reg_r)
        n_slices = (n_reg + 31) // 32
        padded = np.full(max(1, n_slices * 32), -1, dtype=np.int32)
        if n_reg:
            padded[:n_reg] = reg_r
        if n_slices:
            lens_2d = np.where(padded.reshape(n_slices, 32) >= 0, cnt[np.maximum(padded.reshape(n_slices, 32), 0)], 0)
            slice_len = lens_2d.max(axis=1).astype(np.int32)
            slice_ptr = np.empty(n_slices + 1, dtype=np.int32); slice_ptr[0] = 0
            np.cumsum(slice_len * 32, out=slice_ptr[1:])
            total = int(slice_ptr[-1])
        else:
            slice_len = np.zeros(1, dtype=np.int32)
            slice_ptr = np.zeros(2, dtype=np.int32)
            total = 0
        slo = np.zeros(max(1, total), dtype=np.uint16)
        shw = np.zeros(max(1, total), dtype=np.int8)
        n_nz_short = len(nz_short)
        if n_nz_short:
            rl = cnt[nz_short]
            ss = np.arange(n_nz_short, dtype=np.int32) >> 5
            sl = np.arange(n_nz_short, dtype=np.int32) & 31
            tot_r = int(rl.sum())
            gs_ = np.empty(n_nz_short, dtype=np.int32); gs_[0] = 0
            if n_nz_short > 1:
                np.cumsum(rl[:-1], out=gs_[1:])
            ki = np.arange(tot_r, dtype=np.int32) - np.repeat(gs_, rl)
            src = np.repeat(ip_o[nz_short], rl) + ki
            dst = np.repeat(slice_ptr[ss] + sl, rl) + ki * 32
            slo[dst] = lo_all[src]
            shw[dst] = hw_all[src]
        mr, mptr, mlo, mhw = pack_csr(med_r)
        lr, lptr, llo, lhw = pack_csr(long_r)
        dev = self.device
        self._slice_rows = torch.from_numpy(padded).to(dev)
        self._slice_ptr = torch.from_numpy(slice_ptr).to(dev)
        self._slice_len = torch.from_numpy(slice_len).to(dev)
        self._sell_lo = torch.from_numpy(slo.view(np.int16)).to(dev)
        self._sell_hw = torch.from_numpy(shw).to(dev)
        self._med_rows = torch.from_numpy(mr).to(dev)
        self._med_ptr = torch.from_numpy(mptr).to(dev)
        self._med_lo = torch.from_numpy(mlo).to(dev)
        self._med_hw = torch.from_numpy(mhw).to(dev)
        self._long_rows = torch.from_numpy(lr).to(dev)
        self._long_ptr = torch.from_numpy(lptr).to(dev)
        self._long_lo = torch.from_numpy(llo).to(dev)
        self._long_hw = torch.from_numpy(lhw).to(dev)
        self._rscale = torch.from_numpy(np.ascontiguousarray(row_scale, dtype=np.float32)).to(dev)
        self._n_long = int(len(long_r))
        self._n_med = int(len(med_r))
        self._n_slices = int(n_slices)
        self._sgs_per_tg = SPMV_GROUP // 32
        self._n_tg = self._n_long + (self._n_med + self._n_slices + self._sgs_per_tg - 1) // self._sgs_per_tg

    def matvec(self, x: torch.Tensor, out: torch.Tensor | None = None, gain: float = 1.0) -> torch.Tensor:
        squeeze = x.dim() == 1
        x = _c(x[None] if squeeze else x)
        if x.shape != (1, self.shape[1]):
            raise ValueError(f"MetalSELL24 expects shape (1, {self.shape[1]}), got {tuple(x.shape)}")
        y = torch.empty(1, self.shape[0], dtype=torch.float32, device=self.device) if out is None else _c(out)
        if self._n_tg:
            lib().sell32_3tier_p24(
                self._slice_rows, self._slice_ptr, self._slice_len, self._sell_lo, self._sell_hw,
                self._med_rows, self._med_ptr, self._med_lo, self._med_hw,
                self._long_rows, self._long_ptr, self._long_lo, self._long_hw,
                self._rscale, x, y, self._n_long, self._n_med, self._n_slices, self._sgs_per_tg, float(gain),
                threads=self._n_tg * SPMV_GROUP, group_size=SPMV_GROUP,
            )
        return y[0] if squeeze else y


class MetalSELL16:
    """Lossless 3-tier 16-bit SELL-32-k2 (delta-9 + signed weight-7) + fused optic substep on Apple Silicon.

    Short rows pack two 16-bit tokens per lane into short2 (128-byte coalesced SIMD loads), saving ~25% DRAM
    over MetalSELL24 and eliminating intermediate y traffic by double-buffering dr_in -> dr_out."""

    def __init__(self, M_int: sp.csr_matrix, row_scale: np.ndarray, device, *,
                 short_max: int = 256, med_max: int = 1536, sigma: int = 1024):
        M_int = sp.csr_matrix(M_int, dtype=np.float32).copy()
        M_int.data = np.rint(M_int.data).astype(np.float32)
        M_int.eliminate_zeros()
        if not M_int.has_canonical_format:
            M_int.sum_duplicates()
        if not M_int.has_sorted_indices:
            M_int.sort_indices()
        rows, cols = M_int.shape
        if cols > 131072:
            raise ValueError("MetalSELL16 requires n_cols <= 131072")
        self.shape = (int(rows), int(cols))
        self.nnz = int(M_int.nnz)
        self.device = torch.device(device)
        ip = M_int.indptr.astype(np.int32, copy=False)
        col = M_int.indices.astype(np.int32, copy=False)
        w = M_int.data.astype(np.int32, copy=False)
        nnz_r = np.diff(ip)
        if len(w):
            nz_r = np.flatnonzero(nnz_r > 0)
            prev = np.empty_like(col)
            prev[0] = 0
            if len(col) > 1:
                prev[1:] = col[:-1]
            prev[ip[nz_r]] = 0
            delta = col - prev
            need_esc = delta > 511
            w_reps = np.maximum(1, (np.abs(w) + 62) // 63).astype(np.int32)
            tok_per_e = need_esc.astype(np.int32) + w_reps
            rid = np.repeat(np.arange(rows, dtype=np.int32), nnz_r)
            rtok = np.bincount(rid, weights=tok_per_e, minlength=rows).astype(np.int32)
        else:
            delta = np.zeros(0, dtype=np.int32)
            need_esc = np.zeros(0, dtype=bool)
            w_reps = np.zeros(0, dtype=np.int32)
            tok_per_e = np.zeros(0, dtype=np.int32)
            rid = np.zeros(0, dtype=np.int32)
            rtok = np.zeros(rows, dtype=np.int32)

        short_mask = (rtok > 0) & (rtok <= short_max)
        short_r = np.flatnonzero(short_mask).astype(np.int32)
        med_r = np.flatnonzero((rtok > short_max) & (rtok <= med_max)).astype(np.int32)
        long_r = np.flatnonzero(rtok > med_max).astype(np.int32)
        zero_r = np.flatnonzero(rtok == 0).astype(np.int32)

        # Encode short rows into 16-bit (w7 << 9 | d9) tokens
        if len(short_r):
            e_s = short_mask[rid]
            w_s = w[e_s]; d_s = delta[e_s]; esc_s = need_esc[e_s]; wrep_s = w_reps[e_s]
            ntok_s = tok_per_e[e_s]
            starts = np.empty(len(ntok_s), dtype=np.int32); starts[0] = 0
            if len(ntok_s) > 1:
                np.cumsum(ntok_s[:-1], out=starts[1:])
            toks = np.empty(int(ntok_s.sum()), dtype=np.int16)
            if esc_s.any():
                toks[starts[esc_s]] = (d_s[esc_s] >> 8).astype(np.int16)
            rem_d = np.where(esc_s, d_s & 255, d_s)
            w_pos = starts + esc_s.astype(np.int32)
            sw = wrep_s == 1
            toks[w_pos[sw]] = ((w_s[sw] << 9) | rem_d[sw]).astype(np.int16)
            for bi in np.flatnonzero(~sw):
                vv = int(w_s[bi]); sgn = 1 if vv > 0 else -1; rem = abs(vv); pos = int(w_pos[bi]); dd = int(rem_d[bi])
                while rem > 0:
                    ch = min(63, rem)
                    toks[pos] = np.int16(((sgn * ch) << 9) | dd)
                    dd = 0
                    pos += 1; rem -= ch
            s_len = rtok[short_r]
            s_ip = np.empty(len(short_r) + 1, dtype=np.int32); s_ip[0] = 0; np.cumsum(s_len, out=s_ip[1:])
            g2s = np.full(rows, -1, dtype=np.int32); g2s[short_r] = np.arange(len(short_r), dtype=np.int32)
            if sigma > 0:
                chunks = [short_r[s0:s0 + sigma][np.argsort(-rtok[short_r[s0:s0 + sigma]], kind="stable")]
                          for s0 in range(0, len(short_r), sigma)]
                ord_s = np.concatenate(chunks)
            else:
                ord_s = short_r[np.argsort(-rtok[short_r], kind="stable")]
        else:
            toks = np.zeros(0, dtype=np.int16)
            s_ip = np.zeros(1, dtype=np.int32)
            g2s = np.full(rows, -1, dtype=np.int32)
            ord_s = np.zeros(0, dtype=np.int32)

        reg_r = np.concatenate([ord_s, zero_r]) if len(zero_r) else ord_s
        n_reg = len(reg_r)
        n_slices = (n_reg + 31) // 32
        pad_r = np.full(max(1, n_slices * 32), -1, dtype=np.int32)
        if n_reg:
            pad_r[:n_reg] = reg_r
        if n_slices:
            lens_2d = np.where(pad_r.reshape(n_slices, 32) >= 0, rtok[np.maximum(pad_r.reshape(n_slices, 32), 0)], 0)
            sl_len2 = ((lens_2d.max(axis=1) + 1) // 2).astype(np.int32)
            sl_ptr = np.empty(n_slices + 1, dtype=np.int32); sl_ptr[0] = 0
            np.cumsum(sl_len2 * 32, out=sl_ptr[1:])
            total_pairs = int(sl_ptr[-1])
        else:
            sl_len2 = np.zeros(1, dtype=np.int32)
            sl_ptr = np.zeros(2, dtype=np.int32)
            total_pairs = 0
        sell_tok2 = np.zeros((max(1, total_pairs), 2), dtype=np.int16)
        if len(ord_s):
            rl = rtok[ord_s]
            ss = np.arange(len(ord_s), dtype=np.int32) >> 5
            sl = np.arange(len(ord_s), dtype=np.int32) & 31
            gs_ = np.empty(len(ord_s), dtype=np.int32); gs_[0] = 0
            if len(ord_s) > 1:
                np.cumsum(rl[:-1], out=gs_[1:])
            ki = np.arange(int(rl.sum()), dtype=np.int32) - np.repeat(gs_, rl)
            src_idx = np.repeat(s_ip[g2s[ord_s]], rl) + ki
            dst_pair = np.repeat(sl_ptr[ss] + sl, rl) + (ki >> 1) * 32
            sell_tok2[dst_pair, ki & 1] = toks[src_idx]

        # Pack medium & long rows into compact pack24 CSR (random-access friendly for SIMD/TG reductions)
        def pack_ml(row_list):
            if not len(row_list):
                return (np.zeros(1, np.int32), np.zeros(2, np.int32),
                        np.zeros(1, np.int16), np.zeros(1, np.int8))
            sub = M_int[row_list].tocsr()
            sub.sort_indices()
            sub_ip = sub.indptr.astype(np.int32, copy=False)
            sub_col = sub.indices.astype(np.int32, copy=False)
            sub_w = np.rint(sub.data).astype(np.int32)
            sub_reps = np.maximum(1, (np.abs(sub_w) + 62) // 63)
            if (sub_reps > 1).any():
                sub_rid = np.repeat(np.arange(len(row_list), dtype=np.int32), np.diff(sub_ip))
                co = np.repeat(sub_col, sub_reps)
                ro = np.repeat(sub_rid, sub_reps)
                st_ = np.empty(len(sub_reps), dtype=np.int32); st_[0] = 0
                np.cumsum(sub_reps[:-1], out=st_[1:])
                wo = np.empty(len(co), dtype=np.int8)
                s1 = sub_reps == 1
                wo[st_[s1]] = sub_w[s1].astype(np.int8)
                for bi in np.flatnonzero(~s1):
                    vv = int(sub_w[bi]); sgn = 1 if vv > 0 else -1; rem = abs(vv); pos = int(st_[bi])
                    while rem > 0:
                        ch = min(63, rem); wo[pos] = sgn * ch; pos += 1; rem -= ch
                cnt_s = np.bincount(ro, minlength=len(row_list))
                ptr_s = np.empty(len(row_list) + 1, dtype=np.int32); ptr_s[0] = 0; np.cumsum(cnt_s, out=ptr_s[1:])
            else:
                ptr_s, co, wo = sub_ip, sub_col, sub_w.astype(np.int8)
            lo_s = (co & 0xFFFF).astype(np.uint16).view(np.int16)
            hw_s = ((wo.astype(np.int32) << 1) | ((co >> 16) & 1)).astype(np.int8)
            return row_list.astype(np.int32), ptr_s, lo_s, hw_s

        mr, mptr, mlo, mhw = pack_ml(med_r)
        lr, lptr, llo, lhw = pack_ml(long_r)
        dev = self.device
        self._slice_rows = torch.from_numpy(pad_r).to(dev)
        self._slice_ptr = torch.from_numpy(sl_ptr).to(dev)
        self._slice_len2 = torch.from_numpy(sl_len2).to(dev)
        self._sell_tok2 = torch.from_numpy(sell_tok2.reshape(-1)).to(dev)
        self._med_rows = torch.from_numpy(mr).to(dev)
        self._med_ptr = torch.from_numpy(mptr).to(dev)
        self._med_lo = torch.from_numpy(mlo).to(dev)
        self._med_hw = torch.from_numpy(mhw).to(dev)
        self._long_rows = torch.from_numpy(lr).to(dev)
        self._long_ptr = torch.from_numpy(lptr).to(dev)
        self._long_lo = torch.from_numpy(llo).to(dev)
        self._long_hw = torch.from_numpy(lhw).to(dev)
        self._rscale = torch.from_numpy(np.ascontiguousarray(row_scale, dtype=np.float32)).to(dev)
        self._n_long = int(len(long_r))
        self._n_med = int(len(med_r))
        self._n_slices = int(n_slices)
        self._sgs_per_tg = SPMV_GROUP // 32
        self._n_tg = self._n_long + (self._n_med + self._n_slices + self._sgs_per_tg - 1) // self._sgs_per_tg

    def matvec(self, x: torch.Tensor, out: torch.Tensor | None = None, gain: float = 1.0) -> torch.Tensor:
        squeeze = x.dim() == 1
        x = _c(x[None] if squeeze else x)
        if x.shape != (1, self.shape[1]):
            raise ValueError(f"MetalSELL16 expects shape (1, {self.shape[1]}), got {tuple(x.shape)}")
        y = torch.empty(1, self.shape[0], dtype=torch.float32, device=self.device) if out is None else _c(out)
        if self._n_tg:
            lib().sell32_k2_d9w7_matvec(
                self._slice_rows, self._slice_ptr, self._slice_len2, self._sell_tok2,
                self._med_rows, self._med_ptr, self._med_lo, self._med_hw,
                self._long_rows, self._long_ptr, self._long_lo, self._long_hw,
                self._rscale, x, y, self._n_long, self._n_med, self._n_slices, self._sgs_per_tg, float(gain),
                threads=self._n_tg * SPMV_GROUP, group_size=SPMV_GROUP,
            )
        return y[0] if squeeze else y

    def substep(self, dr_in: torch.Tensor, v: torch.Tensor, adapt: torch.Tensor, dr_out: torch.Tensor,
                pr_in: torch.Tensor, spk_in: torch.Tensor, a_vec: torch.Tensor, b_vec: torch.Tensor,
                gain_rr: float, adapt_gain: float, a_ad: float) -> None:
        if self._n_tg:
            lib().sell32_k2_d9w7_substep(
                self._slice_rows, self._slice_ptr, self._slice_len2, self._sell_tok2,
                self._med_rows, self._med_ptr, self._med_lo, self._med_hw,
                self._long_rows, self._long_ptr, self._long_lo, self._long_hw,
                self._rscale, _c(dr_in), _c(v), _c(adapt), _c(dr_out), _c(pr_in), _c(spk_in), _c(a_vec), _c(b_vec),
                self._n_long, self._n_med, self._n_slices, self._sgs_per_tg,
                float(gain_rr), float(adapt_gain), float(a_ad),
                threads=self._n_tg * SPMV_GROUP, group_size=SPMV_GROUP,
            )


def gather_optic_state(perm, v, adapt, v_p, adapt_p) -> None:
    n = perm.numel()
    if n:
        lib().gather_optic_state(_c(perm, torch.int32), _c(v), _c(adapt), _c(v_p), _c(adapt_p),
                                 n, threads=n, group_size=GROUP)


def scatter_optic_state(perm, v_p, adapt_p, dr_p, v, adapt, dr, write_dr: bool) -> None:
    n = perm.numel()
    if n:
        lib().scatter_optic_state(_c(perm, torch.int32), _c(v_p), _c(adapt_p), _c(dr_p),
                                  _c(v), _c(adapt), _c(dr), n, int(write_dr), threads=n, group_size=GROUP)


def gather_spk_rate(spk_idx, rate, out) -> None:
    B, N = rate.shape
    n_spk = spk_idx.numel()
    if B * n_spk:
        lib().gather_spk_rate(_c(spk_idx, torch.int32), _c(rate), _c(out), N, n_spk, B,
                              threads=B * n_spk, group_size=GROUP)


def scatter_optic_drive(spk_idx, src, drive, gain_out: float, clip_mv: float) -> None:
    B, N = drive.shape
    n_spk = spk_idx.numel()
    if B * n_spk:
        lib().scatter_optic_drive(_c(spk_idx, torch.int32), _c(src), _c(drive),
                                  float(gain_out), float(clip_mv), N, n_spk, B,
                                  threads=B * n_spk, group_size=GROUP)


def scatter_poisson(idx, hz, poisson_p, base_p, scale: float) -> None:
    B, N = poisson_p.shape
    M = idx.numel()
    if B * M:
        lib().scatter_poisson(_c(idx, torch.int32), _c(hz), _c(poisson_p), _c(base_p),
                              float(scale), N, M, B, threads=B * M, group_size=GROUP)


def lif_active_list(active_ids, v, g, drive, adapt, refrac, poisson_p, rnd, res, std_u,
                    spikes, out_buf, rate, counts, P, spk_cnt, spk_idx, spk_val, clear_cnt, flags: int) -> None:
    n_act = active_ids.numel()
    if n_act:
        lib().lif_active_list(_c(active_ids, torch.int32), _c(v), _c(g), _c(drive), _c(adapt), _c(refrac),
                              _c(poisson_p), _c(rnd), _c(res), _c(std_u), _c(spikes), _c(out_buf),
                              _c(rate), _c(counts), _c(P), _c(spk_cnt, torch.int32), _c(spk_idx, torch.int32),
                              _c(spk_val), _c(clear_cnt, torch.int32), n_act, int(flags),
                              threads=n_act, group_size=GROUP)


def scatter_from_list(out_ptr, out_post, out_w, spk_cnt, spk_idx, spk_val, g, total_simds: int = 256) -> None:
    if out_post.numel():
        lib().scatter_from_list(_c(out_ptr, torch.int32), _c(out_post, torch.int32), _c(out_w),
                                _c(spk_cnt, torch.int32), _c(spk_idx, torch.int32), _c(spk_val), _c(g),
                                int(total_simds), threads=int(total_simds) * 32, group_size=GROUP)


def gather_brain_state(active_ids, v, g, drive, adapt, refrac, poisson_p, res, std_u, rate, counts,
                       vc, gc, dc, adc, rfc, ppc, rsc, suc, rtc, cnc) -> None:
    n_act = active_ids.numel()
    if n_act:
        lib().gather_brain_state(_c(active_ids, torch.int32), _c(v), _c(g), _c(drive), _c(adapt), _c(refrac),
                                 _c(poisson_p), _c(res), _c(std_u), _c(rate), _c(counts),
                                 _c(vc), _c(gc), _c(dc), _c(adc), _c(rfc), _c(ppc), _c(rsc), _c(suc), _c(rtc), _c(cnc),
                                 n_act, threads=n_act, group_size=GROUP)


def gather_brain_inputs(active_ids, drive, poisson_p, dc, ppc) -> None:
    n_act = active_ids.numel()
    if n_act:
        lib().gather_brain_inputs(_c(active_ids, torch.int32), _c(drive), _c(poisson_p), _c(dc), _c(ppc),
                                  n_act, threads=n_act, group_size=GROUP)


def lif_compact_list(vc, gc, dc, adc, rfc, ppc, rnd, rsc, suc, rtc, cnc, active_ids, spikes_c, out_buf, P,
                     spk_cnt, spk_idx, spk_val, clear_cnt, flags: int) -> None:
    n_act = active_ids.numel()
    if n_act:
        lib().lif_compact_list(_c(vc), _c(gc), _c(dc), _c(adc), _c(rfc), _c(ppc), _c(rnd), _c(rsc), _c(suc),
                               _c(rtc), _c(cnc), _c(active_ids, torch.int32), _c(spikes_c), _c(out_buf), _c(P),
                               _c(spk_cnt, torch.int32), _c(spk_idx, torch.int32), _c(spk_val),
                               _c(clear_cnt, torch.int32), n_act, int(flags), threads=n_act, group_size=GROUP)


def scatter_brain_state(active_ids, vc, gc, adc, rfc, rsc, rtc, spkc, cntc,
                        v, g, ad, rf, rs, rt, spk, cnt, write_cnt: bool) -> None:
    n_act = active_ids.numel()
    if n_act:
        lib().scatter_brain_state(_c(active_ids, torch.int32), _c(vc), _c(gc), _c(adc), _c(rfc), _c(rsc), _c(rtc),
                                  _c(spkc), _c(cntc), _c(v), _c(g), _c(ad), _c(rf), _c(rs), _c(rt), _c(spk), _c(cnt),
                                  n_act, int(write_cnt), threads=n_act, group_size=GROUP)


def decay_shunt_all(g_e, g_i, g_mono, a_s: float, a_da: float, a_oa: float, a_ht: float, do_mono: bool) -> None:
    n_act = g_e.numel()
    if n_act:
        lib().decay_shunt_all(_c(g_e), _c(g_i), _c(g_mono), float(a_s), float(a_da), float(a_oa), float(a_ht),
                              n_act, int(do_mono), threads=n_act, group_size=GROUP)


def scatter_from_list_ei(out_ptr, out_post, out_w, spk_cnt, spk_idx, spk_val, g_e, g_i,
                         m_ptr, m_post, m_w, m_ch, g_mono, inv_df_e: float, inv_df_i: float,
                         n_act: int, do_mono: bool, total_simds: int = 64) -> None:
    if out_post.numel() or (do_mono and m_post.numel()):
        mp = _c(m_post, torch.int32) if m_post.numel() else _c(out_ptr, torch.int32)
        mw = _c(m_w) if m_w.numel() else _c(g_e)
        mc = _c(m_ch, torch.int8) if m_ch.numel() else _c(m_ch, torch.int8)
        op = _c(out_post, torch.int32) if out_post.numel() else _c(out_ptr, torch.int32)
        ow = _c(out_w) if out_w.numel() else _c(g_e)
        lib().scatter_from_list_ei(_c(out_ptr, torch.int32), op, ow,
                                   _c(spk_cnt, torch.int32), _c(spk_idx, torch.int32), _c(spk_val),
                                   _c(g_e), _c(g_i), _c(m_ptr, torch.int32), mp, mw, mc, _c(g_mono),
                                   float(inv_df_e), float(inv_df_i), int(n_act), int(do_mono), int(total_simds),
                                   threads=int(total_simds) * 32, group_size=GROUP)


def lif_compact_shunt(vc, g_e, g_i, g_mono, g_eff, dc, adc, rfc, ppc, rnd, rsc, suc, rtc, cnc,
                      active_ids, spikes_c, out_buf, P, spk_cnt, spk_idx, spk_val, clear_cnt, bg_mask,
                      flags: int, step_id: int, noise_seed: int) -> None:
    n_act = active_ids.numel()
    if n_act:
        lib().lif_compact_shunt(_c(vc), _c(g_e), _c(g_i), _c(g_mono), _c(g_eff), _c(dc), _c(adc), _c(rfc),
                                _c(ppc), _c(rnd), _c(rsc), _c(suc), _c(rtc), _c(cnc), _c(active_ids, torch.int32),
                                _c(spikes_c), _c(out_buf), _c(P), _c(spk_cnt, torch.int32),
                                _c(spk_idx, torch.int32), _c(spk_val), _c(clear_cnt, torch.int32), _c(bg_mask),
                                n_act, int(flags), int(step_id) & 0xFFFFFFFF, int(noise_seed) & 0xFFFFFFFF,
                                threads=n_act, group_size=GROUP)


def gather_shunt_state(active_ids, g_exc, g_inh, g_slow_cls, ge_c, gi_c, gm_c,
                       idx_da: int, idx_oa: int, idx_ht: int, N: int) -> None:
    n_act = active_ids.numel()
    if n_act:
        cls_buf = _c(g_slow_cls) if g_slow_cls.numel() else _c(g_exc)
        lib().gather_shunt_state(_c(active_ids, torch.int32), _c(g_exc), _c(g_inh), cls_buf,
                                 _c(ge_c), _c(gi_c), _c(gm_c), int(idx_da), int(idx_oa), int(idx_ht),
                                 int(N), n_act, threads=n_act, group_size=GROUP)


def scatter_shunt_state(active_ids, ge_c, gi_c, gm_c, g_exc, g_inh, g_slow_cls, g_slow,
                        idx_da: int, idx_oa: int, idx_ht: int, N: int) -> None:
    n_act = active_ids.numel()
    if n_act:
        cls_buf = _c(g_slow_cls) if g_slow_cls.numel() else _c(g_exc)
        lib().scatter_shunt_state(_c(active_ids, torch.int32), _c(ge_c), _c(gi_c), _c(gm_c),
                                  _c(g_exc), _c(g_inh), cls_buf, _c(g_slow),
                                  int(idx_da), int(idx_oa), int(idx_ht), int(N), n_act,
                                  threads=n_act, group_size=GROUP)


def abs_mean(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    x = _c(x)
    n = x.numel()
    y = torch.empty(1, dtype=torch.float32, device=x.device) if out is None else _c(out)
    lib().abs_mean(x, y, n, threads=256, group_size=256)
    return y


def extract_r16_contrast(contrast: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    c = _c(contrast)
    n_col = c.numel() // 5
    y = torch.empty(n_col, dtype=torch.float32, device=c.device) if out is None else _c(out)
    if n_col:
        lib().extract_r16_contrast(c, y, n_col, threads=n_col, group_size=GROUP)
    return y


def decay_g(g: torch.Tensor, a_s: float) -> None:
    g = _c(g)
    total = g.numel()
    if total:
        lib().decay_g(g, float(a_s), total, threads=total, group_size=GROUP)


def event_scatter(out_ptr, out_post, out_w, x: torch.Tensor, g: torch.Tensor, pre_ids=None) -> None:
    """g (B, N) += W @ x for transmitted spikes x (B, N), W given pre-major (CSC: out_ptr, out_post, out_w)."""
    x = _c(x); g = _c(g)
    B, N = x.shape
    count = int(pre_ids.numel()) if pre_ids is not None else N
    if not (B and count and out_post.numel()):
        return
    groups_per_b = (count + 31) // 32
    use_ids = 1 if pre_ids is not None else 0
    ids_buf = _c(pre_ids, torch.int32) if pre_ids is not None else _c(out_ptr, torch.int32)
    lib().event_scatter_compact(out_ptr, out_post, out_w, x, g, ids_buf, N, count, groups_per_b, use_ids,
                                threads=B * groups_per_b * 32, group_size=GROUP)


def lif_update(v, g, drive, adapt, refrac, active, poisson_p, rnd, res, std_u, spikes, out_buf, rate, counts, P, flags: int) -> None:
    B, N = v.shape
    args = [_c(t) for t in (v, g, drive, adapt, refrac, active, poisson_p, rnd, res, std_u, spikes, out_buf, rate, counts, P)]
    if B * N:
        lib().lif_update(*args, N, B * N, int(flags), threads=B * N, group_size=GROUP)


def group_means(ptr, idx, rates: torch.Tensor, spikes: torch.Tensor | None = None) -> torch.Tensor:
    """Reduce motor groups on MPS + optional packed spike total in the final column."""
    rates = _c(rates)
    ptr = _c(ptr, torch.int32); idx = _c(idx, torch.int32)
    B, N = rates.shape
    groups = int(ptr.numel()) - 1
    stride = groups + int(spikes is not None)
    out = torch.empty(B, stride, dtype=torch.float32, device=rates.device)
    if B and groups:
        idx_buf = idx if idx.numel() else ptr
        lib().group_means(ptr, idx_buf, rates, out, N, groups, stride, threads=B * groups * 256, group_size=256)
    if spikes is not None:
        torch.sum(_c(spikes), dim=1, out=out[:, -1])
    return out


def optic_photoreceptor(rad, mean_sens, has_u8, fresh, I_lp, I_mean, contrast, pr_cell, a_pr,
                        a_lp: float, a_ad: float, eps: float, contrast_clip: float, n_col: int) -> None:
    B = rad.shape[0]
    n_cells = n_col * 5
    n_pr = pr_cell.shape[0]
    if B and n_cells:
        lib().optic_photoreceptor(_c(rad), _c(mean_sens), _c(has_u8, torch.uint8), _c(fresh, torch.uint8),
                                  _c(I_lp), _c(I_mean), _c(contrast),
                                  float(a_lp), float(a_ad), float(eps), float(contrast_clip),
                                  n_col, B, threads=B * n_cells, group_size=GROUP)
    if B and n_pr:
        lib().optic_gather_pr(_c(contrast), _c(pr_cell, torch.int32), _c(a_pr), _c(fresh, torch.uint8),
                              n_cells, n_pr, B, threads=B * n_pr, group_size=GROUP)
    elif B:
        fresh.zero_()


def optic_dr(v, bvec, dr) -> None:
    B, n = v.shape
    if B * n:
        lib().optic_dr(_c(v), _c(bvec), _c(dr), n, B * n, threads=B * n, group_size=GROUP)


def optic_dr_T(v, bvec, drT) -> None:
    B, n = v.shape
    B_pad = drT.shape[1]
    if n * B_pad:
        lib().optic_dr_T(_c(v), _c(bvec), _c(drT), n, B, B_pad, threads=n * B_pad, group_size=GROUP)


def optic_substep(v, adapt, dr, y, pr_in, spk_in, a, bvec, gain_rr: float, adapt_gain: float, a_ad: float) -> None:
    B, n = v.shape
    args = [_c(t) for t in (v, adapt, dr, y, pr_in, spk_in, a, bvec)]
    if B * n:
        lib().optic_substep(*args, float(gain_rr), float(adapt_gain), float(a_ad), n, B * n, threads=B * n, group_size=GROUP)


def optic_substep_T(v, adapt, drT, y, pr_in, spk_in, a, bvec, gain_rr: float, adapt_gain: float, a_ad: float) -> None:
    B, n = v.shape
    B_pad = drT.shape[1]
    args = [_c(t) for t in (v, adapt, drT, y, pr_in, spk_in, a, bvec)]
    if B * n:
        lib().optic_substep_T(*args, float(gain_rr), float(adapt_gain), float(a_ad), n, B, B_pad,
                              threads=B * n, group_size=GROUP)


def _scene_buf(t: torch.Tensor, count: int, device) -> torch.Tensor:
    return _c(t) if count else torch.zeros(1, 3, dtype=torch.float32, device=device)


def trace_rays(o, d, sc, sr, blo, bhi, pp, pn, refl, refl2, emit, pattern, pscale, light, detail: float) -> torch.Tensor:
    """Radiance (M, 4) for rays o, d (M, 3) in the packed scene (world.World). Empty object classes pass a
    dummy row with count 0."""
    o = _c(o); d = _c(d)
    M = o.shape[0]
    out = torch.empty(M, 4, dtype=torch.float32, device=o.device)
    if M == 0:
        return out
    S, Bx, P = sc.shape[0], blo.shape[0], pp.shape[0]
    lib().trace_rays(o, d, _scene_buf(sc, S, o.device), _scene_buf(sr, S, o.device),
                     _scene_buf(blo, Bx, o.device), _scene_buf(bhi, Bx, o.device),
                     _scene_buf(pp, P, o.device), _scene_buf(pn, P, o.device),
                     _c(refl), _c(refl2), _c(emit), _c(pattern, torch.int32), _c(pscale), _c(light), out,
                     S, Bx, P, refl.shape[0], M, float(detail), threads=M, group_size=GROUP)
    return out


def trace_rays_batch(o, d, sc, sr, blo, bhi, pp, pn, refl, refl2, emit, pattern, pscale, light,
                     stride: int, detail: float) -> torch.Tensor:
    """Radiance (B, R, 4) for batched independent scenes (batch_world.BatchWorld)."""
    o = _c(o); d = _c(d)
    B, R, _ = o.shape
    out = torch.empty(B, R, 4, dtype=torch.float32, device=o.device)
    if B == 0 or R == 0:
        return out
    S, Bx, P = sc.shape[1], blo.shape[1], pp.shape[1]
    lib().trace_rays_batch(o, d, _scene_buf(sc, S, o.device), _scene_buf(sr, S, o.device),
                           _scene_buf(blo, Bx, o.device), _scene_buf(bhi, Bx, o.device),
                           _scene_buf(pp, P, o.device), _scene_buf(pn, P, o.device),
                           _c(refl), _c(refl2), _c(emit), _c(pattern, torch.int32), _c(pscale), _c(light), out,
                           S, Bx, P, int(stride), B, R, float(detail), threads=B * R, group_size=GROUP)
    return out


def trace_retina(pose, dirs_b, wts, sc, sr, blo, bhi, pp, pn, refl, refl2, emit, pattern, pscale, light,
                 stride: int, multi_scene: bool, detail: float) -> torch.Tensor:
    """Fused retina ray generation + 1-thread-per-ray trace + ommatidial pooling -> (B, n_col, 4)."""
    pose = _c(pose); dirs_b = _c(dirs_b); wts = _c(wts)
    B = pose.shape[0]
    n_col, k_rays, _ = dirs_b.shape
    out = torch.empty(B, n_col, 4, dtype=torch.float32, device=pose.device)
    if B == 0 or n_col == 0 or k_rays == 0:
        return out.zero_()
    S = sc.shape[1] if multi_scene else sc.shape[0]
    Bx = blo.shape[1] if multi_scene else blo.shape[0]
    P = pp.shape[1] if multi_scene else pp.shape[0]
    R = n_col * k_rays
    ray_buf = torch.empty(B, R, 4, dtype=torch.float32, device=pose.device)
    lib().trace_retina_rays(pose, dirs_b,
                            _scene_buf(sc, S, pose.device), _scene_buf(sr, S, pose.device),
                            _scene_buf(blo, Bx, pose.device), _scene_buf(bhi, Bx, pose.device),
                            _scene_buf(pp, P, pose.device), _scene_buf(pn, P, pose.device),
                            _c(refl), _c(refl2), _c(emit), _c(pattern, torch.int32), _c(pscale), _c(light), ray_buf,
                            S, Bx, P, int(stride), B, R, int(multi_scene), float(detail),
                            threads=B * R, group_size=GROUP)
    lib().pool_retina(ray_buf, wts, out, B * n_col, k_rays, threads=B * n_col, group_size=GROUP)
    return out


def trace_camera(cam, sc, sr, blo, bhi, pp, pn, refl, refl2, emit, pattern, pscale, light,
                 width: int, height: int, detail: float) -> torch.Tensor:
    """Single-launch pinhole camera render -> (height, width, 4)."""
    cam = _c(cam)
    out = torch.empty(height, width, 4, dtype=torch.float32, device=cam.device)
    total = width * height
    if total == 0:
        return out
    S, Bx, P = sc.shape[0], blo.shape[0], pp.shape[0]
    lib().trace_camera(cam, _scene_buf(sc, S, cam.device), _scene_buf(sr, S, cam.device),
                       _scene_buf(blo, Bx, cam.device), _scene_buf(bhi, Bx, cam.device),
                       _scene_buf(pp, P, cam.device), _scene_buf(pn, P, cam.device),
                       _c(refl), _c(refl2), _c(emit), _c(pattern, torch.int32), _c(pscale), _c(light), out,
                       S, Bx, P, refl.shape[0], width, height, float(detail),
                       threads=total, group_size=GROUP)
    return out
