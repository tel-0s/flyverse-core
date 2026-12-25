#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

struct Lif {
    float *v, *g, *drive, *adapt, *refrac, *active, *prob, *rnd;
    float *res, *std_u, *spikes, *out, *rate, *counts, *p, *phase;
};

// p: rest, reset, threshold, a_m, dt, refractory, adapt_jump, a_ad, a_std, a_r, rate_gain
// phase, when present: a_m, dt, a_ad, a_std, a_r, rate_gain, update_mask, poisson_multiplier
__global__ void lif_update(Lif s, int n, int total, int flags) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    int i = t % n;
    // Frozen optic cells normally sit at rest. Preserve their full public state,
    // and fall through immediately when stimulation or a restored state needs work.
    if ((flags & 32) && s.active[i]==0 && (!(flags & 1) || s.prob[t]==0) &&
        s.v[t]==s.p[0] && s.g[t]==0 && s.drive[t]==0 && s.adapt[t]==0 &&
        s.refrac[t]==0 && s.rate[t]==0 && s.spikes[t]==0 && s.out[t]==0 && s.res[t]==1) return;
    float am=s.p[3], dt=s.p[4], aad=s.p[7], ast=s.p[8], ar=s.p[9], rg=s.p[10], u=1, pois=1;
    if (flags & 16) {
        am=s.phase[i]; dt=s.phase[n+i]; aad=s.phase[2*n+i]; ast=s.phase[3*n+i];
        ar=s.phase[4*n+i]; rg=s.phase[5*n+i]; u=s.phase[6*n+i]; pois=s.phase[7*n+i];
    }
    float target = s.p[0] + s.g[t] + s.drive[t] - s.adapt[t];
    float v = target + (s.v[t] - target) * am;
    float ref = s.refrac[t];
    if (ref > 0) v = s.p[1];
    ref = ref - dt; if (ref < 0) ref = 0;
    float spike = (v >= s.p[2] ? 1.0f : 0.0f) * u * s.active[i];
    if ((flags & 1) && s.rnd[t] < s.prob[t] * pois) spike = fmaxf(spike,1.0f);
    bool fired = spike > 0;
    if (fired) { v = s.p[1]; ref = s.p[5]; }
    s.v[t] = v; s.refrac[t] = ref; s.spikes[t] = spike;
    // torch's add_(spikes, alpha=jump) may contract this one multiply-add.
    if (flags & 8) s.adapt[t] = fmaf(spike, s.p[6], s.adapt[t] * aad);
    if (flags & 2) {
        float resource = s.res[t];
        s.out[t] = spike * resource;
        if (fired) resource *= 1.0f - s.std_u[i];
        s.res[t] = 1.0f - (1.0f - resource) * ast;
    } else s.out[t] = spike;
    if (flags & 4) s.counts[t] += spike;
    s.rate[t] = s.rate[t] * ar + spike * rg;
}

EXPORT int launch_lif(void** p, int n, int batch, int flags, void* stream) {
    Lif s{(float*)p[0],(float*)p[1],(float*)p[2],(float*)p[3],(float*)p[4],(float*)p[5],
          (float*)p[6],(float*)p[7],(float*)p[8],(float*)p[9],(float*)p[10],(float*)p[11],
          (float*)p[12],(float*)p[13],(float*)p[14],(float*)p[15]};
    if (n*batch) lif_update<<<(n*batch+255)/256,256,0,(cudaStream_t)stream>>>(s,n,n*batch,flags);
    return (int)cudaGetLastError();
}

__device__ float clip01(float x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
__global__ void optic_dr(const float* v, const float* b, float* dr, int n, int total) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t<total) { float base=b[t%n]; dr[t]=clip01(v[t]+base)-base; }
}
struct Optic { float *v,*adapt,*dr,*y,*pr,*spk,*a,*b; };
__global__ void optic_update(Optic s,int n,int total,float gr,float ga,float aad) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=total) return;
    int i=t%n;
    float old=s.dr[t];
    float inp=gr*s.y[t]+s.pr[t]-ga*s.adapt[t];
    inp=inp+s.spk[t];
    float v=inp+(s.v[t]-inp)*s.a[i];
    s.v[t]=v;
    s.adapt[t]=old+(s.adapt[t]-old)*aad;
    s.dr[t]=clip01(v+s.b[i])-s.b[i];
}
EXPORT int launch_optic_dr(void** p,int n,int batch,void* stream) {
    if(n*batch) optic_dr<<<(n*batch+255)/256,256,0,(cudaStream_t)stream>>>((float*)p[0],(float*)p[1],(float*)p[2],n,n*batch);
    return (int)cudaGetLastError();
}
EXPORT int launch_optic(void** p,int n,int batch,float gr,float ga,float aad,void* stream) {
    Optic s{(float*)p[0],(float*)p[1],(float*)p[2],(float*)p[3],(float*)p[4],(float*)p[5],(float*)p[6],(float*)p[7]};
    if(n*batch) optic_update<<<(n*batch+255)/256,256,0,(cudaStream_t)stream>>>(s,n,n*batch,gr,ga,aad);
    return (int)cudaGetLastError();
}

// Batch-tiled deterministic warp-per-row CSR product: shares matrix reads across up to BT batch
// elements while preserving the exact fixed warp-shuffle reduction order per (batch, row).
template<typename W, int BT> __global__ void csr_product_tiled(const int* ptr,const int* idx,const W* w,
        const float* x,float* out,int rows,int cols,int batch,int n_tiles) {
    int lane = threadIdx.x & 31;
    int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (gid >= rows * n_tiles) return;
    int tile = gid / rows;
    int row = gid - tile * rows;
    int b0 = tile * BT;
    int nb = batch - b0;
    if (nb > BT) nb = BT;
    float sum[BT];
    #pragma unroll
    for (int t = 0; t < BT; ++t) sum[t] = 0.0f;
    int start = ptr[row], end = ptr[row + 1];
    for (int e = start + lane; e < end; e += 32) {
        int col = idx[e];
        float wv = (float)w[e];
        if (nb == BT) {
            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                float xv = x[(b0 + t) * cols + col];
                if (sizeof(W) == 2) xv = __half2float(__float2half_rn(xv));
                sum[t] += wv * xv;
            }
        } else {
            for (int t = 0; t < nb; ++t) {
                float xv = x[(b0 + t) * cols + col];
                if (sizeof(W) == 2) xv = __half2float(__float2half_rn(xv));
                sum[t] += wv * xv;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < BT; ++t) {
        if (t < nb) {
            float s = sum[t];
            for (int k = 16; k; k >>= 1) s += __shfl_down_sync(0xffffffffu, s, k);
            if (lane == 0) out[(b0 + t) * rows + row] = s;
        }
    }
}
template<int BT> static void launch_csr_bt(void** p,int rows,int cols,int batch,int half,cudaStream_t stream) {
    int n_tiles = (batch + BT - 1) / BT;
    int blocks = (rows * n_tiles + 7) / 8;
    if (!blocks) return;
    if (half) csr_product_tiled<__half, BT><<<blocks,256,0,stream>>>((int*)p[0],(int*)p[1],(__half*)p[2],(float*)p[3],(float*)p[4],rows,cols,batch,n_tiles);
    else csr_product_tiled<float, BT><<<blocks,256,0,stream>>>((int*)p[0],(int*)p[1],(float*)p[2],(float*)p[3],(float*)p[4],rows,cols,batch,n_tiles);
}
EXPORT int launch_csr(void** p,int rows,int cols,int batch,int half,void* stream) {
    if (rows <= 0 || batch <= 0) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    if (batch == 1) launch_csr_bt<1>(p, rows, cols, batch, half, st);
    else if (batch <= 4) launch_csr_bt<4>(p, rows, cols, batch, half, st);
    else launch_csr_bt<8>(p, rows, cols, batch, half, st);
    return (int)cudaGetLastError();
}

// Warp-ballot compacted event scatter: one thread per (batch, active presynaptic neuron) inspects
// x[b, pre] in a coalesced 32-lane load. Silent 32-neuron blocks exit in one ballot; for each
// spiking neuron in the warp, all 32 lanes cooperatively scatter its outgoing CSC edges.
template<typename W> __global__ void event_scatter(const int* ptr,const int* idx,const W* w,
        const float* x,float* g,const int* pre_ids,int n,int batch,int count,int warps_per_b) {
    int lane = threadIdx.x & 31;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int b = warp / warps_per_b;
    if (b >= batch) return;
    int size = count < 0 ? n : count;
    int k = (warp - b * warps_per_b) * 32 + lane;
    int pre = -1;
    float value = 0.0f;
    if (k < size) {
        pre = count < 0 ? k : pre_ids[k];
        value = x[b * n + pre];
    }
    unsigned int mask = __ballot_sync(0xffffffffu, value != 0.0f);
    if (!mask) return;
    float* gb = g + b * n;
    while (mask) {
        int src = __ffs((int)mask) - 1;
        mask &= mask - 1u;
        int sp = __shfl_sync(0xffffffffu, pre, src);
        float sx = __shfl_sync(0xffffffffu, value, src);
        int end = ptr[sp + 1];
        for (int e = ptr[sp] + lane; e < end; e += 32) {
            atomicAdd(gb + idx[e], (float)w[e] * sx);
        }
    }
}
EXPORT int launch_events(void** p,int n,int batch,int half,int count,void* stream) {
    int size = count < 0 ? n : count;
    if (size <= 0 || batch <= 0) return 0;
    int warps_per_b = (size + 31) / 32;
    int blocks = (warps_per_b * batch + 7) / 8;
    if (half) event_scatter<<<blocks,256,0,(cudaStream_t)stream>>>((int*)p[0],(int*)p[1],(__half*)p[2],(float*)p[3],(float*)p[4],(int*)p[5],n,batch,count,warps_per_b);
    else event_scatter<<<blocks,256,0,(cudaStream_t)stream>>>((int*)p[0],(int*)p[1],(float*)p[2],(float*)p[3],(float*)p[4],(int*)p[5],n,batch,count,warps_per_b);
    return (int)cudaGetLastError();
}

// Small motor groups: fixed-order double accumulation matches CPU bincount PN means.
__global__ void group_means(const int* ptr,const int* idx,const float* rates,double* out,int n,int groups,int batch,int stride) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=groups*batch) return;
    int b=t/groups,k=t%groups; double sum=0;
    for(int j=ptr[k];j<ptr[k+1];++j) sum+=(double)rates[b*n+idx[j]];
    int count=ptr[k+1]-ptr[k]; out[b*stride+k]=count ? sum/count : 0;
}
EXPORT int launch_means(void** p,int n,int groups,int batch,int stride,void* stream) {
    if(groups*batch) group_means<<<(groups*batch+127)/128,128,0,(cudaStream_t)stream>>>((int*)p[0],(int*)p[1],(float*)p[2],(double*)p[3],n,groups,batch,stride);
    return (int)cudaGetLastError();
}
