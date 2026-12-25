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

kernel void group_means(device const int* ptr [[buffer(0)]], device const int* idx [[buffer(1)]],
                        device const float* rates [[buffer(2)]], device float* out [[buffer(3)]],
                        constant uint& N [[buffer(4)]], constant uint& groups [[buffer(5)]],
                        constant uint& B [[buffer(6)]], constant uint& stride [[buffer(7)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid >= groups * B) return;
    uint b = tid / groups; uint k = tid - b * groups;
    int start = ptr[k]; int end = ptr[k + 1];
    device const float* rb = rates + b * N;
    float sum = 0.0f;
    for (int j = start; j < end; ++j) sum += rb[idx[j]];
    int count = end - start;
    out[b * stride + k] = count ? sum / (float)count : 0.0f;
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
        lib().group_means(ptr, idx_buf, rates, out, N, groups, B, stride, threads=B * groups, group_size=128)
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
