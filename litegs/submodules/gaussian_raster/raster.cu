#if !defined(USE_ROCM)
#ifndef __CUDACC__
#define __CUDACC__
#define __NVCC__
#endif
#endif
#include "cuda_runtime.h"
#include <cooperative_groups.h>
#if !defined(USE_ROCM)
#include <cooperative_groups/reduce.h>
#include <cuda/atomic>
#endif
#include <math.h>
#include <cuda_fp16.h>
namespace cg = cooperative_groups;

#include <ATen/core/TensorAccessor.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include "cuda_errchk.h"
#include "raster.h"

// The rasterizer launches blockDim.x == 32: each tile is a positional group of
// 32 threads (one tile-row group). On a 64-wide AMD wavefront (gfx90a) two such
// tiles share a wavefront, so every cross-lane primitive below must operate
// WITHIN each 32-lane tile group (width 32), never across the full wavefront,
// or the two tiles' partials would contaminate each other (and a full-wavefront
// __any_sync would be called divergently when the two tiles' loops end on
// different iterations -- a hardware fault).
#if defined(USE_ROCM)
static constexpr int kTileLanes = 32;

// __h*2_mask on CUDA return a 32-bit word with 0xFFFF set per half lane that
// passes; HIP <hip/hip_fp16.h> ships the comparing __h*2 (half2 of 1.0/0.0)
// but not the *_mask form. Synthesize the 0xFFFF-per-half mask from the bool2
// compare so the downstream `reinterpret_cast<unsigned*>(&x)[0] &= mask` and
// `count += (0x00010001u & mask)` bit-masking behave exactly as on CUDA.
__device__ __forceinline__ unsigned int half2_cmp_to_mask(half2 cmp)
{
    unsigned int lo = (__low2half(cmp) != half(0.0f)) ? 0x0000FFFFu : 0u;
    unsigned int hi = (__high2half(cmp) != half(0.0f)) ? 0xFFFF0000u : 0u;
    return lo | hi;
}
__device__ __forceinline__ unsigned int __hgt2_mask(half2 a, half2 b)
{
    return half2_cmp_to_mask(__hgt2(a, b));
}
__device__ __forceinline__ unsigned int __hge2_mask(half2 a, half2 b)
{
    return half2_cmp_to_mask(__hge2(a, b));
}
__device__ __forceinline__ unsigned int __hle2_mask(half2 a, half2 b)
{
    return half2_cmp_to_mask(__hle2(a, b));
}
// SIMD packed unsigned-16 compare-less-equal: per 16-bit lane, 0xFFFF if
// a_lane <= b_lane else 0. Used for last_contributor index masking.
__device__ __forceinline__ unsigned int __vcmpleu2(unsigned int a, unsigned int b)
{
    unsigned int alo = a & 0xFFFFu, ahi = a >> 16;
    unsigned int blo = b & 0xFFFFu, bhi = b >> 16;
    unsigned int lo = (alo <= blo) ? 0x0000FFFFu : 0u;
    unsigned int hi = (ahi <= bhi) ? 0xFFFF0000u : 0u;
    return lo | hi;
}

// HIP ships __hmin (scalar) but not __hmin2 (packed half2 min).
__device__ __forceinline__ half2 __hmin2(half2 a, half2 b)
{
    half lo = __hlt(__low2half(a), __low2half(b)) ? __low2half(a) : __low2half(b);
    half hi = __hlt(__high2half(a), __high2half(b)) ? __high2half(a) : __high2half(b);
    return __halves2half2(lo, hi);
}

// sm_80 hardware warp-redux (__reduce_{add,max}_sync) does exist in HIP 7.2 but
// reduces over the WHOLE 64-lane wavefront, which would fold the adjacent tile.
// These tile_warp_reduce_* helpers butterfly-all-reduce confined to each 32-lane
// tile group (width kTileLanes) so the result lands in every lane and the two
// tiles sharing a wavefront stay independent. The integer domain keeps the
// rasterizer's deliberate exponent-rescale path exact (int add is associative ->
// bitwise-deterministic).
template<class T>
__device__ __forceinline__ T tile_warp_reduce_add(T v)
{
    #pragma unroll
    for (int o = kTileLanes / 2; o > 0; o >>= 1)
        v += __shfl_xor(v, o, kTileLanes);
    return v;
}
__device__ __forceinline__ int tile_warp_reduce_max(int v)
{
    #pragma unroll
    for (int o = kTileLanes / 2; o > 0; o >>= 1)
        v = max(v, __shfl_xor(v, o, kTileLanes));
    return v;
}
// Per-tile "any": OR-reduce a predicate within the 32-lane tile group via a
// width-32 butterfly. CUDA's __any_sync over a 32-lane warp == one tile, so on
// wave64 (two tiles per wavefront, EACH WITH ITS OWN loop bounds) a
// __any_sync over the full 64-lane mask would be called divergently when one
// tile's loop has ended and the other's has not -- undefined and faulting.
// The butterfly stays inside the tile and never diverges across tiles.
__device__ __forceinline__ bool tile_any(bool pred)
{
    int v = pred ? 1 : 0;
    #pragma unroll
    for (int o = kTileLanes / 2; o > 0; o >>= 1)
        v |= __shfl_xor(v, o, kTileLanes);
    return v != 0;
}
#else
template<class T>
__device__ __forceinline__ T tile_warp_reduce_add(T v) { return __reduce_add_sync(0xffffffff, v); }
__device__ __forceinline__ int tile_warp_reduce_max(int v) { return __reduce_max_sync(0xffffffff, v); }
__device__ __forceinline__ bool tile_any(bool pred) { return __any_sync(0xffffffff, pred); }
#endif


struct __align__(16) PackedParams
{
    float pixel_x;
    float pixel_y;
    float depth;
    half2 rg;
    float inv_cov00;
    float inv_cov01;
    float inv_cov11;
    half2 ba;
};

struct PackedGrad
{
    float dx;
    float dy;
    float inv_cov00;
    float inv_cov01;
    float inv_cov11;
    float r;
    float g;
    float b;
    float a;
};

struct RGBA16
{
    half r;
    half g;
    half b;
    half a;
};

struct RGBA16x2
{
    half2 r;
    half2 g;
    half2 b;
    half2 a;
};

struct RegisterBuffer
{
    half2 r;
    half2 g;
    half2 b;
    half2 t;
    unsigned int lst_contributor;//simd ushort2
    half2 alpha;
};

#define __HALF2_TO_UI(var) *(reinterpret_cast<unsigned int *>(&(var)))
#define __HALF2_TO_CUI(var) *(reinterpret_cast<const unsigned int *>(&(var)))
inline __device__ half2 fast_exp_approx(half2 input) {
    half2 output;
    half2 log2_e(1.4426950409f, 1.4426950409f);
    half2 scaled_input = input * log2_e;
#if defined(USE_ROCM)
    // hipcc cannot assemble NVIDIA PTX; ex2.approx.f16x2 is base-2 exp on a
    // packed half2. h2exp2 is the HIP intrinsic for exactly that.
    output = h2exp2(scaled_input);
#else
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(__HALF2_TO_UI(output)) : "r"(__HALF2_TO_CUI(scaled_input)));
#endif
    return output;
}


template<class T, bool boardcast>
inline __device__ void warp_reduce_sum(T& data)
{
#if defined(USE_ROCM)
    // Confine the down-shuffle reduction to each 32-lane tile group; HIP's
    // __shfl_* default to width=warpSize (64), which would fold the adjacent
    // tile in the same wavefront into this tile's sum.
    data += __shfl_down(data, 16, kTileLanes);
    data += __shfl_down(data, 8, kTileLanes);
    data += __shfl_down(data, 4, kTileLanes);
    data += __shfl_down(data, 2, kTileLanes);
    data += __shfl_down(data, 1, kTileLanes);
    if (boardcast)
        data = __shfl(data, 0, kTileLanes);
#else
    data += __shfl_down_sync(0xffffffff, data, 16);
    data += __shfl_down_sync(0xffffffff, data, 8);
    data += __shfl_down_sync(0xffffffff, data, 4);
    data += __shfl_down_sync(0xffffffff, data, 2);
    data += __shfl_down_sync(0xffffffff, data, 1);
    if (boardcast)
        data = __shfl_sync(0xffffffff, data, 0);
#endif
}

template<>
inline __device__ void warp_reduce_sum<unsigned int, false>(unsigned int& data)
{
    data = tile_warp_reduce_add(data);
}

template<>
inline __device__ void warp_reduce_sum<float, false>(float& data)
{
    int exponent = (__float_as_uint(data) >> 23) & 0xff;
    exponent = tile_warp_reduce_max(exponent) - 127;
    int scale_exponent = 23 - exponent;
    bool valid = (exponent > -127) && (scale_exponent < 128);

    float scaler = __uint_as_float(0 | ((scale_exponent + 127) << 23));
    float inv_scaler = __uint_as_float(0 | ((127 - scale_exponent) << 23));
    int scaled_value = static_cast<int>(data * scaler);
    scaled_value = tile_warp_reduce_add(scaled_value) * valid;

    data = scaled_value * inv_scaler;
}

template<>
inline __device__ void warp_reduce_sum<float2, false>(float2& data)
{
    int exponent = (__float_as_uint(data.x) >> 23) & 0xff;
    exponent = max(exponent, (__float_as_uint(data.y) >> 23) & 0xff);
    exponent = tile_warp_reduce_max(exponent) - 127;
    int scale_exponent = 23 - exponent;
    bool valid = (exponent > -127) && (scale_exponent < 128);

    float scaler = __uint_as_float(0 | ((scale_exponent + 127) << 23));
    float inv_scaler = __uint_as_float(0 | ((127 - scale_exponent) << 23));

    int scaled_value_x = static_cast<int>(data.x * scaler);
    scaled_value_x = tile_warp_reduce_add(scaled_value_x) * valid;
    data.x = scaled_value_x * inv_scaler;
    int scaled_value_y = static_cast<int>(data.y * scaler);
    scaled_value_y = tile_warp_reduce_add(scaled_value_y) * valid;
    data.y = scaled_value_y * inv_scaler;
}

template<>
inline __device__ void warp_reduce_sum<float3, false>(float3& data)
{
    int exponent = (__float_as_uint(data.x) >> 23) & 0xff;
    exponent = max(exponent, (__float_as_uint(data.y) >> 23) & 0xff);
    exponent = max(exponent, (__float_as_uint(data.z) >> 23) & 0xff);
    exponent = tile_warp_reduce_max(exponent) - 127;
    int scale_exponent = 23 - exponent;
    bool valid = (exponent > -127) && (scale_exponent < 128);

    float scaler = __uint_as_float(0 | ((scale_exponent + 127) << 23));
    float inv_scaler = __uint_as_float(0 | ((127 - scale_exponent) << 23));

    int scaled_value_x = static_cast<int>(data.x * scaler);
    scaled_value_x = tile_warp_reduce_add(scaled_value_x) * valid;
    data.x = scaled_value_x * inv_scaler;
    int scaled_value_y = static_cast<int>(data.y * scaler);
    scaled_value_y = tile_warp_reduce_add(scaled_value_y) * valid;
    data.y = scaled_value_y * inv_scaler;
    int scaled_value_z = static_cast<int>(data.z * scaler);
    scaled_value_z = tile_warp_reduce_add(scaled_value_z) * valid;
    data.z = scaled_value_z * inv_scaler;
}



template <int tile_size_y, int tile_size_x, bool enable_statistic, bool enable_trans, bool enable_depth>
__global__ void raster_forward_kernel(
    const torch::PackedTensorAccessor32<int32_t, 2, torch::RestrictPtrTraits> sorted_points,    //[batch,tile]  p.s. tile_id 0 is invalid!
    const torch::PackedTensorAccessor32<int32_t, 2, torch::RestrictPtrTraits> start_index,    //[batch,tile]  p.s. tile_id 0 is invalid!
    const PackedParams* __restrict__ packed_params,         //[batch,point_num]
    const torch::PackedTensorAccessor32<int32_t, 2, torch::RestrictPtrTraits> specific_tiles,          //[batch,tiles_num]
    torch::PackedTensorAccessor32<float, 4, torch::RestrictPtrTraits> output_img,    //[batch,3,h,w]
    torch::PackedTensorAccessor32<float, 4, torch::RestrictPtrTraits> output_transmitance,    //[batch,1,h,w]
    torch::PackedTensorAccessor32<float, 4, torch::RestrictPtrTraits> output_depth,     //[batch,1,h,w]
    torch::PackedTensorAccessor32<short, 4, torch::RestrictPtrTraits> output_last_contributor,    //[batch,1,h,w]
    torch::PackedTensorAccessor32<int32_t, 3, torch::RestrictPtrTraits> out_fragment_count,  //[batch,1,point_num]
    torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> out_fragment_weight_sum,  //[batch,1,point_num]
    int tiles_num_x, int pointsnum)
{
    //assert blockDim.x==32

    constexpr int VECTOR_SIZE = 2;
    constexpr int PIXELS_PER_THREAD = (tile_size_x * tile_size_y) / (32* VECTOR_SIZE);//half2: 32 pixel per warp->64 pixel per warp
    constexpr float SCALER = 128.0f;
    constexpr float INV_SCALER = 1.0f / 128;

    const int batch_id = blockIdx.y;
    packed_params += batch_id * pointsnum;
    int tile_id = blockIdx.x * blockDim.y + threadIdx.y + 1;// +1, tile_id 0 is invalid
    if (specific_tiles.size(1) != 0)
    {
        if (blockIdx.x * blockDim.y + threadIdx.y < specific_tiles.size(1))
        {
            tile_id = specific_tiles[batch_id][blockIdx.x * blockDim.y + threadIdx.y];
        }
        else
        {
            tile_id = 0;
        }
    }

    if (tile_id != 0 && tile_id < start_index.size(1) - 1)
    {

        int start_index_in_tile = start_index[batch_id][tile_id];
        int end_index_in_tile = start_index[batch_id][tile_id + 1];
        RegisterBuffer reg_buffer[PIXELS_PER_THREAD];
        #pragma unroll
        for (int i = 0; i < PIXELS_PER_THREAD; i++)
        {
            reg_buffer[i].r = half2(0, 0);
            reg_buffer[i].g = half2(0, 0);
            reg_buffer[i].b = half2(0, 0);
            //alpha_min 1/256
            //t_min 1/8192
            //-> t_mul_alpha_min 1/(256*8192) -> half underflow
            reg_buffer[i].t = half2(SCALER, SCALER);//mul 128.0f to avoid underflow; t_max * 128 * color_max < half_max;
            reg_buffer[i].lst_contributor = 0;//simd ushort2
        }
        
        const int pixel_x = ((tile_id - 1) % tiles_num_x) * tile_size_x + threadIdx.x % tile_size_x;
        const int pixel_y = ((tile_id - 1) / tiles_num_x) * tile_size_y + threadIdx.x / tile_size_x * PIXELS_PER_THREAD * VECTOR_SIZE;

        if (start_index_in_tile != -1)
        {

            unsigned int any_active = 0xffffffffu;
            int index_in_tile = 0;
            auto points_id_in_tile = &sorted_points[batch_id][start_index_in_tile];
            for (; (index_in_tile+ start_index_in_tile < end_index_in_tile) && tile_any(any_active != 0); index_in_tile++)
            {
                int point_id = points_id_in_tile[index_in_tile];
                PackedParams params = packed_params[point_id];
                RGBA16x2 point_color_x2;
                point_color_x2.r = half2(params.rg.x, params.rg.x);
                point_color_x2.g = half2(params.rg.y, params.rg.y);
                point_color_x2.b = half2(params.ba.x, params.ba.x);
                point_color_x2.a = half2(params.ba.y, params.ba.y);
                float2 xy{ params.pixel_x,params.pixel_y };

                float2 d { xy.x - pixel_x,xy.y - pixel_y };
                float bxcy = params.inv_cov11 * d.y + params.inv_cov01 * d.x;
                float axby = params.inv_cov00 * d.x + params.inv_cov01 * d.y;
                float cur_val = -0.5f * (d.x * axby + d.y * bxcy);
                float cur_diff = bxcy - 0.5f * params.inv_cov11;
                float second_diff = -params.inv_cov11;
                //basic+=(cy+bx)*delta - 0.5*c*delta*delta

                any_active = 0;
                unsigned int fragment_count = 0x0;//ushort2
                half2 weight_sum = half2(0, 0);
#pragma unroll
                for (int i = 0; i < PIXELS_PER_THREAD; i++)
                {
                    half2 power;
                    power.x = cur_val;
                    cur_val += cur_diff;
                    cur_diff += second_diff;
                    power.y = cur_val;
                    cur_val += cur_diff;
                    cur_diff += second_diff;

                    unsigned int active_mask = 0xffffffffu;
                    active_mask = __hgt2_mask(reg_buffer[i].t, half2(SCALER / 8192, SCALER / 8192));
                    any_active |= active_mask;

                    unsigned int alpha_valid_mask = active_mask;
                    //alpha_valid_mask &= __hle2_mask(power, half2(1.0f / (1 << 24), 1.0f / (1 << 24)));//1 ULP:2^(-14) * (0 + 1/1024)
                    reg_buffer[i].alpha = point_color_x2.a * fast_exp_approx(power);
                    alpha_valid_mask &= __hge2_mask(reg_buffer[i].alpha, half2(1.0f / 256, 1.0f / 256));
                    reg_buffer[i].alpha = __hmin2(half2(255.0f / 256, 255.0f / 256), reg_buffer[i].alpha);

                    reg_buffer[i].lst_contributor += (0x00010001 & active_mask);
                    reinterpret_cast<unsigned int*>(&reg_buffer[i].alpha)[0] &= alpha_valid_mask;

                    half2 weight = reg_buffer[i].t * reg_buffer[i].alpha;
                    if (enable_statistic)
                    {
                        fragment_count += (0x00010001u & alpha_valid_mask);
                        weight_sum += weight;
                    }

                    reg_buffer[i].r += (point_color_x2.r * weight);
                    reg_buffer[i].g += (point_color_x2.g * weight);
                    reg_buffer[i].b += (point_color_x2.b * weight);
                    reg_buffer[i].t = reg_buffer[i].t * (half2(1.0f, 1.0f) - reg_buffer[i].alpha);
                }
                //reg_buffer[1].alpha = (half2(2.0f, 2.0f) * reg_buffer[0].alpha + reg_buffer[3].alpha) * half2(1.0f / 3, 1.0f / 3);
                //reg_buffer[2].alpha = (reg_buffer[0].alpha + half2(2.0f, 2.0f) * reg_buffer[3].alpha) * half2(1.0f / 3, 1.0f / 3);


                //reduce statistic
                if (enable_statistic)
                {
                    unsigned int reduced_fragment_count = (fragment_count >> 16u) + (fragment_count & 0xffffu);
                    warp_reduce_sum<unsigned int, false>(reduced_fragment_count);
                    float weight_sum_f32 = float(weight_sum.x + weight_sum.y) * INV_SCALER;
                    warp_reduce_sum<float, false>(weight_sum_f32);
                    if (threadIdx.x == 0)
                    {
                        atomicAdd(&out_fragment_count[batch_id][0][point_id], reduced_fragment_count);
                        atomicAdd(&out_fragment_weight_sum[batch_id][0][point_id], weight_sum_f32);
                    }

                }
            }
            
        }

        #pragma unroll
        for (int i = 0; i < PIXELS_PER_THREAD; i++)
        {
            int output_x = pixel_x;
            int output_y = pixel_y + 2 * i;
            //if (output_x < output_img.size(3) && output_y < output_img.size(2))
            {
                output_img[batch_id][0][output_y][output_x] = min(float(reg_buffer[i].r.x) * INV_SCALER, 1.0f);
                output_img[batch_id][1][output_y][output_x] = min(float(reg_buffer[i].g.x) * INV_SCALER, 1.0f);
                output_img[batch_id][2][output_y][output_x] = min(float(reg_buffer[i].b.x) * INV_SCALER, 1.0f);
                output_transmitance[batch_id][0][output_y][output_x] = float(reg_buffer[i].t.x) * INV_SCALER;
                output_last_contributor[batch_id][0][output_y][output_x] = reg_buffer[i].lst_contributor & 0xffff;
            }
            

            output_y = pixel_y + 2 * i + 1;
            //if (output_x < output_img.size(3) && output_y < output_img.size(2))
            {
                output_img[batch_id][0][output_y][output_x] = min(float(reg_buffer[i].r.y) * INV_SCALER, 1.0f);
                output_img[batch_id][1][output_y][output_x] = min(float(reg_buffer[i].g.y) * INV_SCALER, 1.0f);
                output_img[batch_id][2][output_y][output_x] = min(float(reg_buffer[i].b.y) * INV_SCALER, 1.0f);
                output_transmitance[batch_id][0][output_y][output_x] = float(reg_buffer[i].t.y) * INV_SCALER;
                output_last_contributor[batch_id][0][output_y][output_x] = (reg_buffer[i].lst_contributor >> 16) & 0xffff;
            }
        }
    }
}

__global__ void pack_forward_params(
    const torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> ndc,         //[batch,3,point_num]
    const torch::PackedTensorAccessor32<float, 4, torch::RestrictPtrTraits> cov2d_inv,      //[batch,2,2,point_num]
    const torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> color,          //[batch,3,point_num]
    const torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> opacity,          //[1,point_num]
    torch::PackedTensorAccessor32<float/*torch::Half*/, 3, torch::RestrictPtrTraits> packed_params,//[batch,point_num,sizeof(PackedParams)/4]
    int img_h, int img_w
)
{
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < ndc.size(2))
    {
        PackedParams* output = (PackedParams*) & packed_params[blockIdx.y][index][0];
        output->pixel_x = (ndc[blockIdx.y][0][index] + 1.0f) * 0.5f * img_w - 0.5f;
        output->pixel_y = (ndc[blockIdx.y][1][index] + 1.0f) * 0.5f * img_h - 0.5f;
        output->depth = ndc[blockIdx.y][2][index];
        output->inv_cov00 = cov2d_inv[blockIdx.y][0][0][index];
        output->inv_cov01 = cov2d_inv[blockIdx.y][0][1][index];
        output->inv_cov11 = cov2d_inv[blockIdx.y][1][1][index];
        output->rg = half2(color[blockIdx.y][0][index], color[blockIdx.y][1][index]);
        output->ba = half2(color[blockIdx.y][2][index], opacity[0][index]);
    }
}

#define RASTER_FORWARD_PARAMS sorted_points.packed_accessor32<int32_t, 2, torch::RestrictPtrTraits>(),\
start_index.packed_accessor32<int32_t, 2, torch::RestrictPtrTraits>(),\
reinterpret_cast<PackedParams*>(packed_params.data_ptr<float>()),\
specific_tiles.packed_accessor32<int32_t, 2, torch::RestrictPtrTraits>(),\
output_img.packed_accessor32<float, 4, torch::RestrictPtrTraits>(),\
output_transmitance.packed_accessor32<float, 4, torch::RestrictPtrTraits>(),\
output_depth.packed_accessor32<float, 4, torch::RestrictPtrTraits>(),\
output_last_contributor.packed_accessor32<short, 4, torch::RestrictPtrTraits>(),\
fragment_count.packed_accessor32<int32_t, 3, torch::RestrictPtrTraits>(),\
fragment_weight_sum.packed_accessor32<float, 3, torch::RestrictPtrTraits>(),\
tilesnum_x,packed_params.size(1)

#define ENCODE(STATISTIC, TRANS, DEPTH) (((STATISTIC)*1)<<2)|(((TRANS)*1)<<1)|((DEPTH)*1)

#define LAUNCH_RASTER_FORWARD_KERNEL(TILE_H, TILE_W, STATISTIC, TRANS, DEPTH) \
    raster_forward_kernel<TILE_H, TILE_W, STATISTIC, TRANS, DEPTH><<<Block3d, Thread3d>>> (RASTER_FORWARD_PARAMS);

#define DISPATCH_RASTER_FORWARD_KERNEL(STATISTIC, TRANS, DEPTH) \
    if (tile_h == 8 && tile_w == 16) { \
        LAUNCH_RASTER_FORWARD_KERNEL(8, 16, STATISTIC, TRANS, DEPTH); } \
    else if (tile_h == 12 && tile_w == 16) { \
        LAUNCH_RASTER_FORWARD_KERNEL(12, 16, STATISTIC, TRANS, DEPTH); } \
    else if (tile_h == 16 && tile_w == 16) { \
        LAUNCH_RASTER_FORWARD_KERNEL(16, 16, STATISTIC, TRANS, DEPTH); } \
    else if (tile_h == 8 && tile_w == 8) { \
        LAUNCH_RASTER_FORWARD_KERNEL(8, 8, STATISTIC, TRANS, DEPTH); }


std::vector<at::Tensor> rasterize_forward(
    at::Tensor sorted_points,
    at::Tensor start_index,
    at::Tensor ndc,// 
    at::Tensor cov2d_inv,
    at::Tensor color,
    at::Tensor opacity,
    std::optional<at::Tensor>  specific_tiles_arg,
    int64_t img_h,
    int64_t img_w,
    int64_t tile_h,
    int64_t tile_w,
    bool enable_statistic,
    bool enable_trans,
    bool enable_depth
)
{
    at::DeviceGuard guard(ndc.device());

    int64_t viewsnum = start_index.sizes()[0];
    int tilesnum_x = std::ceil(img_w / float(tile_w));
    int tilesnum_y = std::ceil(img_h / float(tile_h));
    int pad_img_w = tilesnum_x * tile_w;
    int pad_img_h = tilesnum_y * tile_h;
    int64_t tilesnum = tilesnum_x * tilesnum_y;
    int64_t render_tile_num = tilesnum;
    at::Tensor specific_tiles;
    if (specific_tiles_arg.has_value())
    {
        specific_tiles = *specific_tiles_arg;
        render_tile_num = specific_tiles.sizes()[1];
    }
    else
    {
        specific_tiles = torch::empty({ 0,0 }, ndc.options().dtype(torch::kInt32));
    }
    //pack params
    int points_num = ndc.size(2);
    at::Tensor packed_params = torch::empty({ viewsnum,points_num,sizeof(PackedParams)/sizeof(float)}, ndc.options().requires_grad(false));
    dim3 Block3d(std::ceil(points_num / 512.0f), viewsnum, 1);
    {
        pack_forward_params<<<Block3d,512>>>(
            ndc.packed_accessor32<float, 3, torch::RestrictPtrTraits>(),
            cov2d_inv.packed_accessor32<float, 4, torch::RestrictPtrTraits>(),
            color.packed_accessor32<float, 3, torch::RestrictPtrTraits>(),
            opacity.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
            packed_params.packed_accessor32<float, 3, torch::RestrictPtrTraits>(),
            img_h, img_w);
    }
    //raster
    
    torch::TensorOptions opt_img = torch::TensorOptions().dtype(torch::kFloat32).layout(torch::kStrided).device(start_index.device()).requires_grad(true);
    at::Tensor output_img = torch::empty({ viewsnum, 3, pad_img_h, pad_img_w }, opt_img);

    torch::TensorOptions opt_t = torch::TensorOptions().dtype(torch::kFloat32).layout(torch::kStrided).device(start_index.device()).requires_grad(enable_trans);
    at::Tensor output_transmitance = torch::empty({ viewsnum,1, pad_img_h, pad_img_w }, opt_t);

    at::Tensor output_depth = torch::empty({ 0, 0, 0, 0 }, opt_t);
    if (enable_depth)
    {
        output_depth = torch::empty({ viewsnum,1, pad_img_h, pad_img_w }, opt_t.requires_grad(true));
    }

    torch::TensorOptions opt_c = torch::TensorOptions().dtype(torch::kShort).layout(torch::kStrided).device(start_index.device()).requires_grad(false);
    at::Tensor output_last_contributor = torch::empty({ viewsnum, 1, pad_img_h, pad_img_w }, opt_c);

    at::Tensor fragment_count = torch::zeros({ viewsnum,1,points_num }, packed_params.options().dtype(torch::kI32));
    at::Tensor fragment_weight_sum = torch::zeros({ viewsnum,1,points_num }, packed_params.options().dtype(torch::kFloat32));

    {
        int tiles_per_block = 4;
        dim3 Block3d(std::ceil(render_tile_num / float(tiles_per_block)), viewsnum, 1);
        dim3 Thread3d(32, tiles_per_block);
        switch (ENCODE(enable_statistic, enable_trans, enable_depth))
        {
        case ENCODE(false,false,false):
            DISPATCH_RASTER_FORWARD_KERNEL(false, false, false)
            break;
        case ENCODE(true, false, false):
            DISPATCH_RASTER_FORWARD_KERNEL(true, false, false)
            break;
        case ENCODE(false, true, false):
            DISPATCH_RASTER_FORWARD_KERNEL(false, true, false)
            break;
        case ENCODE(false, false, true):
            DISPATCH_RASTER_FORWARD_KERNEL(false, false, true)
            break;
        case ENCODE(true, true, false):
            DISPATCH_RASTER_FORWARD_KERNEL(true, true, false)
            break;
        case ENCODE(true, false, true):
            DISPATCH_RASTER_FORWARD_KERNEL(true, false, true)
            break;
        case ENCODE(false, true, true):
            DISPATCH_RASTER_FORWARD_KERNEL(false, true, true)
            break;
        case ENCODE(true, true, true):
            DISPATCH_RASTER_FORWARD_KERNEL(true, true, true)
            break;
        default:
            break;
        }
        CUDA_CHECK_ERRORS;
    }

    return { output_img ,output_transmitance,output_depth ,output_last_contributor,packed_params,fragment_count,fragment_weight_sum };
}


std::vector<at::Tensor> rasterize_forward_packed(
    at::Tensor sorted_points,
    at::Tensor start_index,
    at::Tensor packed_params,
    std::optional<at::Tensor>  specific_tiles_arg,
    int64_t img_h,
    int64_t img_w,
    int64_t tile_h,
    int64_t tile_w,
    bool enable_statistic,
    bool enable_trans,
    bool enable_depth
)
{
    at::DeviceGuard guard(packed_params.device());

    int64_t viewsnum = start_index.sizes()[0];
    int tilesnum_x = std::ceil(img_w / float(tile_w));
    int tilesnum_y = std::ceil(img_h / float(tile_h));
    int pad_img_w = tilesnum_x * tile_w;
    int pad_img_h = tilesnum_y * tile_h;
    int64_t tilesnum = tilesnum_x * tilesnum_y;
    int64_t render_tile_num = tilesnum;
    at::Tensor specific_tiles;
    if (specific_tiles_arg.has_value())
    {
        specific_tiles = *specific_tiles_arg;
        render_tile_num = specific_tiles.sizes()[1];
    }
    else
    {
        specific_tiles = torch::empty({ 0,0 }, packed_params.options().dtype(torch::kInt32));
    }
    //raster

    torch::TensorOptions opt_img = torch::TensorOptions().dtype(torch::kFloat32).layout(torch::kStrided).device(start_index.device()).requires_grad(true);
    at::Tensor output_img = torch::empty({ viewsnum, 3, pad_img_h, pad_img_w }, opt_img);

    torch::TensorOptions opt_t = torch::TensorOptions().dtype(torch::kFloat32).layout(torch::kStrided).device(start_index.device()).requires_grad(enable_trans);
    at::Tensor output_transmitance = torch::empty({ viewsnum, 1, pad_img_h, pad_img_w }, opt_t);

    at::Tensor output_depth = torch::empty({ 0, 0, 0, 0 }, opt_t);
    if (enable_depth)
    {
        output_depth = torch::empty({ viewsnum,1,  pad_img_h, pad_img_w }, opt_t.requires_grad(true));
    }

    torch::TensorOptions opt_c = torch::TensorOptions().dtype(torch::kShort).layout(torch::kStrided).device(start_index.device()).requires_grad(false);
    at::Tensor output_last_contributor = torch::empty({ viewsnum, 1, pad_img_h, pad_img_w }, opt_c);

    int points_num = packed_params.size(1);
    at::Tensor fragment_count = torch::zeros({ viewsnum,1,points_num }, packed_params.options().dtype(torch::kI32));
    at::Tensor fragment_weight_sum = torch::zeros({ viewsnum,1,points_num }, packed_params.options().dtype(torch::kFloat32));

    {
        int tiles_per_block = 4;
        dim3 Block3d(std::ceil(render_tile_num / float(tiles_per_block)), viewsnum, 1);
        dim3 Thread3d(32, tiles_per_block);
        switch (ENCODE(enable_statistic, enable_trans, enable_depth))
        {
        case ENCODE(false, false, false):
            DISPATCH_RASTER_FORWARD_KERNEL(false, false, false)
            break;
        case ENCODE(true, false, false):
            DISPATCH_RASTER_FORWARD_KERNEL(true, false, false)
            break;
        case ENCODE(false, true, false):
            DISPATCH_RASTER_FORWARD_KERNEL(false, true, false)
            break;
        case ENCODE(false, false, true):
            DISPATCH_RASTER_FORWARD_KERNEL(false, false, true)
            break;
        case ENCODE(true, true, false):
            DISPATCH_RASTER_FORWARD_KERNEL(true, true, false)
            break;
        case ENCODE(true, false, true):
            DISPATCH_RASTER_FORWARD_KERNEL(true, false, true)
            break;
        case ENCODE(false, true, true):
            DISPATCH_RASTER_FORWARD_KERNEL(false, true, true)
            break;
        case ENCODE(true, true, true):
            DISPATCH_RASTER_FORWARD_KERNEL(true, true, true)
            break;
        default:
            break;
        }
        CUDA_CHECK_ERRORS;
    }

    return { output_img ,output_transmitance,output_depth ,output_last_contributor,fragment_count,fragment_weight_sum };
}


struct BackwardRegisterBuffer
{
    half2 r;
    half2 g;
    half2 b;
    half2 t;
    half2 alpha;

    __device__ void composite(const RGBA16x2& color, half2 pixel_alpha)
    {
        r += pixel_alpha * (color.r - r);
        g += pixel_alpha * (color.g - g);
        b += pixel_alpha * (color.b - b);
    }
};


__device__ __forceinline__ float projected_opacity_score(const RGBA16x2& color, const BackwardRegisterBuffer& suffix)
{
    // Project the RGB derivative before squaring. Weight by primitive opacity, independent of the pixel footprint.
    half2 projected = half2(0, 0);
    projected += (color.r - suffix.r) * suffix.t;
    projected += (color.g - suffix.g) * suffix.t;
    projected += (color.b - suffix.b) * suffix.t;
    float x = __half2float(projected.x), y = __half2float(projected.y);
    float opacity = __half2float(color.a.x);
    return (opacity * opacity) * (x * x + y * y);
}

__device__ __forceinline__ float rgb_leave_one_out_score(
    const RGBA16x2& color, const BackwardRegisterBuffer& suffix, half2 alpha)
{
    const half2 r = (color.r - suffix.r) * suffix.t;
    const half2 g = (color.g - suffix.g) * suffix.t;
    const half2 b = (color.b - suffix.b) * suffix.t;
    const float rx = __half2float(r.x), ry = __half2float(r.y);
    const float gx = __half2float(g.x), gy = __half2float(g.y);
    const float bx = __half2float(b.x), by = __half2float(b.y);
    const float ax = __half2float(alpha.x), ay = __half2float(alpha.y);
    return ax * ax * (rx * rx + gx * gx + bx * bx) + ay * ay * (ry * ry + gy * gy + by * by);
}

enum class RasterScore { None, ProjectedOpacity, RgbTiles };

template <int tile_size_y, int tile_size_x,bool enable_statistic, bool enable_trans_grad, bool enable_depth_grad, RasterScore score_mode>
__global__ void raster_backward_kernel(
    const torch::PackedTensorAccessor32<int32_t, 2, torch::RestrictPtrTraits> sorted_points,    //[batch,tile]  p.s. tile_id 0 is invalid!
    const torch::PackedTensorAccessor32<int32_t, 2, torch::RestrictPtrTraits> start_index,    //[batch,tile]  p.s. tile_id 0 is invalid!
    const PackedParams* __restrict__ packed_params,         //[batch,point_num]
    const torch::PackedTensorAccessor32<int32_t, 2, torch::RestrictPtrTraits> specific_tiles,          //[batch,tiles_num]
    const torch::PackedTensorAccessor32<float, 4, torch::RestrictPtrTraits> final_transmitance,    //[batch,1,img_h,img_w]
    const torch::PackedTensorAccessor32<short, 4, torch::RestrictPtrTraits> last_contributor,    //[batch,1,img_h,img_w]
    const torch::PackedTensorAccessor32<float, 4, torch::RestrictPtrTraits> d_img,    //[batch,3,img_h,img_w]
    const torch::PackedTensorAccessor32<float, 4, torch::RestrictPtrTraits> d_trans_img,    //[batch,1,img_h,img_w]
    const torch::PackedTensorAccessor32<float, 4, torch::RestrictPtrTraits> d_depth_img,    //[batch,1,img_h,img_w]
    PackedGrad* __restrict__ packed_grad,         //[batch,point_num,9]
    torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> out_err_sum,  //[batch,1,point_num]
    torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> out_err_square_sum,  //[batch,1,point_num]
    int tiles_num_x, int img_h, int img_w,int pointsnum,
    float* __restrict__ pruning_scores)
{
    constexpr int VECTOR_SIZE = 2;
    constexpr int PIXELS_PER_THREAD = (tile_size_x * tile_size_y) / (32 * VECTOR_SIZE);//half2: 32 pixel per warp->64 pixel per warp
    constexpr float SCALER = 128.0f;
    constexpr float INV_SCALER = 1.0f / 128;//the recovery of gradient is move to "unpack_gradient" kernel 

    __shared__ half2 shared_img_grad[3][PIXELS_PER_THREAD][4 * 32];
    __shared__ half2 shared_trans_grad_buffer[PIXELS_PER_THREAD][4 * 32];
    __shared__ unsigned int shared_last_contributor[PIXELS_PER_THREAD][4 * 32];//ushort2

    const int batch_id = blockIdx.y;
    int tile_id = blockIdx.x * blockDim.y + threadIdx.y + 1;// +1, tile_id 0 is invalid
    if (specific_tiles.size(1) != 0)
    {
        if (blockIdx.x * blockDim.y + threadIdx.y < specific_tiles.size(1))
        {
            tile_id = specific_tiles[batch_id][blockIdx.x * blockDim.y + threadIdx.y];
        }
        else
        {
            tile_id = 0;
        }
    }
    packed_params += batch_id * pointsnum;
    if constexpr (score_mode != RasterScore::RgbTiles)
        packed_grad += batch_id * pointsnum;

    if (tile_id > 0 && tile_id < start_index.size(1) - 1)
    {

        int start_index_in_tile = start_index[batch_id][tile_id];
        if constexpr (score_mode == RasterScore::RgbTiles)
        {
            // An empty tile can mark the end of its predecessor at the next tile's first slot.
            if (start_index_in_tile >= start_index[batch_id][tile_id + 1])
                return;
        }
        int index_in_tile = 0;
        const int pixel_x = ((tile_id - 1) % tiles_num_x) * tile_size_x + threadIdx.x % tile_size_x;
        const int pixel_y = ((tile_id - 1) / tiles_num_x) * tile_size_y + threadIdx.x / tile_size_x * PIXELS_PER_THREAD * VECTOR_SIZE;

        if (start_index_in_tile != -1)
        {
            BackwardRegisterBuffer reg_buffer[PIXELS_PER_THREAD];
            //int lst[pixels_per_thread];
            #pragma unroll
            for (int i = 0; i < PIXELS_PER_THREAD; i++)
            {
                reg_buffer[i].r = half2(0.0f, 0.0f);
                reg_buffer[i].g = half2(0.0f, 0.0f);
                reg_buffer[i].b = half2(0.0f, 0.0f);

                float t0 = final_transmitance[batch_id][0][pixel_y + 2 * i][pixel_x];
                float t1 = final_transmitance[batch_id][0][pixel_y + 2 * i + 1][pixel_x];
                reg_buffer[i].t = half2(t0 * SCALER, t1 * SCALER);
                if (enable_trans_grad)
                {
                    shared_trans_grad_buffer[i][threadIdx.y * blockDim.x + threadIdx.x] = reg_buffer[i].t * 
                        half2(d_trans_img[batch_id][0][pixel_y + 2 * i][pixel_x], d_trans_img[batch_id][0][pixel_y + 2 * i + 1][pixel_x]);
                }

                if constexpr (score_mode != RasterScore::RgbTiles)
                {
                    #pragma unroll
                    for (int channel = 0; channel < 3; ++channel)
                        shared_img_grad[channel][i][threadIdx.y * blockDim.x + threadIdx.x] = half2(
                            d_img[batch_id][channel][pixel_y + 2 * i][pixel_x],
                            d_img[batch_id][channel][pixel_y + 2 * i + 1][pixel_x]);
                }
                if (enable_trans_grad)
                {
                    shared_img_grad[3][i][threadIdx.y * blockDim.x + threadIdx.x] = half2(
                        d_trans_img[batch_id][0][pixel_y + 2 * i][pixel_x],
                        d_trans_img[batch_id][0][pixel_y + 2 * i + 1][pixel_x]);
                }
                unsigned short last0 = last_contributor[batch_id][0][pixel_y + 2 * i][pixel_x];
                last0 = last0 == 0 ? 0 : last0 - 1;
                unsigned short last1 = last_contributor[batch_id][0][pixel_y + 2 * i + 1][pixel_x];
                last1 = last1 == 0 ? 0 : last1 - 1;
                index_in_tile = max(max(index_in_tile, last0), last1);
                shared_last_contributor[i][threadIdx.y * blockDim.x + threadIdx.x] = (last1 << 16 | last0);
            }
            index_in_tile = tile_warp_reduce_max(index_in_tile);
            const int* points_in_tile = &sorted_points[batch_id][start_index_in_tile];
            for (; (index_in_tile >= 0); index_in_tile--)
            {
                float cur_val;
                float cur_diff;
                float second_diff;
                float2 d{ 0,0 };
                int point_id = points_in_tile[index_in_tile];
                PackedParams params = packed_params[point_id];
                //Forward Difference
                {
                    float2 xy{ params.pixel_x,params.pixel_y};
                    d.x = xy.x - pixel_x;
                    d.y = xy.y - pixel_y;
                    float bxcy = params.inv_cov11 * d.y + params.inv_cov01 * d.x;
                    float axby = params.inv_cov00 * d.x + params.inv_cov01 * d.y;
                    cur_val = -0.5f * (d.x * axby + d.y * bxcy);
                    cur_diff = bxcy - 0.5f * params.inv_cov11;
                    second_diff = - params.inv_cov11;
                    
                }

                RGBA16x2 point_color_x2;
                point_color_x2.r = half2(params.rg.x, params.rg.x);
                point_color_x2.g = half2(params.rg.y, params.rg.y);
                point_color_x2.b = half2(params.ba.x, params.ba.x);
                point_color_x2.a = half2(params.ba.y, params.ba.y);
                

                half2 grad_r = half2(0, 0);
                half2 grad_g = half2(0, 0);
                half2 grad_b = half2(0, 0);
                half2 err_square = half2(0, 0);
                half2 grad_a = half2(0, 0);
                float grad_bxcy = 0;
                float grad_neg_half_c = 0;
                float grad_basic = 0;
                float score = 0.0f;
                #pragma unroll
                for (int i = 0; i < PIXELS_PER_THREAD; i++)
                {

                    half2 power;
                    power.x = cur_val;
                    cur_val += cur_diff;
                    cur_diff += second_diff;
                    power.y = cur_val;
                    cur_val += cur_diff;
                    cur_diff += second_diff;

                    half2 G = fast_exp_approx(power);
                    half2 alpha = point_color_x2.a * G;
                    alpha = __hmin2(half2(255.0f / 256, 255.0f / 256), alpha);

                    unsigned int valid_mask = 0xffffffffu;
                    //valid_mask &= __hle2_mask(power, half2(1.0f / (1 << 24), 1.0f / (1 << 24)));//1 ULP:2^(-14) * (0 + 1/1024)
                    valid_mask &= __hge2_mask(alpha, half2(1.0f / 256, 1.0f / 256));
                    valid_mask &= __vcmpleu2(index_in_tile << 16 | index_in_tile, shared_last_contributor[i][threadIdx.y * blockDim.x + threadIdx.x]);

                    if (tile_any(valid_mask!=0))
                    {
                        reinterpret_cast<unsigned int*>(&alpha)[0] &= valid_mask;
                        reinterpret_cast<unsigned int*>(&G)[0] &= valid_mask;

                        reg_buffer[i].t = __hmin2(half2(SCALER, SCALER), reg_buffer[i].t * h2rcp(half2(1.0f,1.0f) - alpha));//0-2^(-10)
                        if constexpr (score_mode == RasterScore::RgbTiles)
                        {
                            score += rgb_leave_one_out_score(point_color_x2, reg_buffer[i], alpha);
                            reg_buffer[i].composite(point_color_x2, alpha);
                            continue;
                        }
                        grad_r += alpha * reg_buffer[i].t * shared_img_grad[0][i][threadIdx.y * blockDim.x + threadIdx.x];
                        grad_g += alpha * reg_buffer[i].t * shared_img_grad[1][i][threadIdx.y * blockDim.x + threadIdx.x];
                        grad_b += alpha * reg_buffer[i].t * shared_img_grad[2][i][threadIdx.y * blockDim.x + threadIdx.x];


                        half2 d_alpha = half2(0,0);
                        d_alpha += (point_color_x2.r - reg_buffer[i].r) * reg_buffer[i].t * shared_img_grad[0][i][threadIdx.y * blockDim.x + threadIdx.x];
                        d_alpha += (point_color_x2.g - reg_buffer[i].g) * reg_buffer[i].t * shared_img_grad[1][i][threadIdx.y * blockDim.x + threadIdx.x];
                        d_alpha += (point_color_x2.b - reg_buffer[i].b) * reg_buffer[i].t * shared_img_grad[2][i][threadIdx.y * blockDim.x + threadIdx.x];
                        if constexpr (score_mode == RasterScore::ProjectedOpacity)
                            score += projected_opacity_score(point_color_x2, reg_buffer[i]);
                        reg_buffer[i].composite(point_color_x2, alpha);
                        if (enable_trans_grad)
                        {
                            d_alpha -= shared_trans_grad_buffer[i][threadIdx.y * blockDim.x + threadIdx.x] * h2rcp(half2(1.0f, 1.0f) - alpha);
                        }

                        grad_a += d_alpha * G;
                        half2 d_G = point_color_x2.a * d_alpha;
                        half2 d_power = G * d_G;//G * point_alpha * d_alpha
                        if (enable_statistic)
                        {
                            half2 cur_err = grad_a;
                            //err += cur_err;
                            err_square += (cur_err * half2(INV_SCALER, INV_SCALER) * cur_err);
                        }
                        half2 grad_bxcy_x2 = d_power * half2(2 * i, 2 * i + 1);
                        half2 grad_neg_half_c_x2 = d_power * half2(2 * i, 2 * i + 1) * half2(2 * i, 2 * i + 1);
                        half2 grad_basic_x2 = d_power;
                        grad_bxcy += ((float)grad_bxcy_x2.x + (float)grad_bxcy_x2.y);
                        grad_neg_half_c+= ((float)grad_neg_half_c_x2.x + (float)grad_neg_half_c_x2.y);
                        grad_basic += ((float)grad_basic_x2.x + (float)grad_basic_x2.y);
                    }
                }
                
                if constexpr (score_mode != RasterScore::None)
                {
                    score *= INV_SCALER * INV_SCALER;
                    warp_reduce_sum<float, false>(score);
                    if (threadIdx.x == 0)
                    {
                        if constexpr (score_mode == RasterScore::RgbTiles)
                            pruning_scores[batch_id * sorted_points.size(1) + start_index_in_tile + index_in_tile] = score;
                        else
                            atomicAdd(&pruning_scores[batch_id * pointsnum + point_id], score);
                    }
                }
                if constexpr (score_mode == RasterScore::RgbTiles)
                    continue;

                PackedGrad* grad_addr = packed_grad + point_id;
                //unsigned mask = __ballot_sync(0xffffffff, grad_opacity!=0);
                if (tile_any(grad_a.x!=half(0)|| grad_a.y!=half(0)))
                {
                    half2 rg{ grad_r.x + grad_r.y ,grad_g.x + grad_g.y };
                    half2 ba{ grad_b.x + grad_b.y ,grad_a.x + grad_a.y };
                    warp_reduce_sum<half2, false>(rg);
                    warp_reduce_sum<half2, false>(ba);
                    if (threadIdx.x == 0)
                    {
                        atomicAdd(&grad_addr->r, float(rg.x));
                        atomicAdd(&grad_addr->g, float(rg.y));
                        atomicAdd(&grad_addr->b, float(ba.x));
                        atomicAdd(&grad_addr->a, float(ba.y));
                    }
                    if (enable_statistic)
                    {
                        //float err_sum{ float(err.x + err.y) * INV_SCALER };
                        //warp_reduce_sum<float, false>(err_sum);
                        float err_square_sum{ float(err_square.x + err_square.y) * INV_SCALER };
                        warp_reduce_sum<float, false>(err_square_sum);
                        if (threadIdx.x == 0)
                        {
                            atomicAdd(&out_err_square_sum[batch_id][0][point_id], err_square_sum);
                            //atomicAdd(&out_err_sum[batch_id][0][point_id], err_sum);
                        }
                    }

                    float3 grad_invcov{ 0,0,0 };
                    //basic = -0.5f * (params.inv_cov00 * d.x * d.x + params.inv_cov11 * d.y * d.y + 2 * params.inv_cov01 * d.x * d.y);
                    //bxcy = params.inv_cov11 * d.y + params.inv_cov01 * d.x;
                    //neg_half_c = -0.5f * params.inv_cov11;
                    grad_invcov.x = -0.5f * d.x * d.x * grad_basic;
                    grad_invcov.y = (-d.x * d.y * grad_basic + d.x * grad_bxcy) * 0.5f;
                    grad_invcov.z = -0.5f * d.y * d.y * grad_basic + d.y * grad_bxcy - 0.5f * grad_neg_half_c;

                    warp_reduce_sum<float, false>(grad_invcov.x);
                    warp_reduce_sum<float, false>(grad_invcov.y);
                    warp_reduce_sum<float, false>(grad_invcov.z);
                    if (threadIdx.x == 0)
                    {
                        atomicAdd(&grad_addr->inv_cov00, grad_invcov.x);
                        atomicAdd(&grad_addr->inv_cov01, grad_invcov.y);
                        atomicAdd(&grad_addr->inv_cov11, grad_invcov.z);
                    }

                    float d_dx = (-params.inv_cov00 * d.x - params.inv_cov01 * d.y) * grad_basic + params.inv_cov01 * grad_bxcy;
                    float d_dy = (-params.inv_cov11 * d.y - params.inv_cov01 * d.x) * grad_basic + params.inv_cov11 * grad_bxcy;
                    float2 d_ndc_xy{ d_dx ,d_dy };
                    warp_reduce_sum<float2, false>(d_ndc_xy);
                    if (threadIdx.x == 0)
                    {
                        atomicAdd(&grad_addr->dx, d_ndc_xy.x);
                        atomicAdd(&grad_addr->dy, d_ndc_xy.y);
                    }
                }
            }
        }
    }
}

__global__ void unpack_gradient(
    const torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> packed_grad,//[batch,point_num,property_num]
    const float* grad_inv_scaler,int img_h,int img_w,
    torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> d_ndc,         //[batch,4,point_num]
    torch::PackedTensorAccessor32<float, 4, torch::RestrictPtrTraits> d_cov2d_inv,      //[batch,2,2,point_num]
    torch::PackedTensorAccessor32<float, 3, torch::RestrictPtrTraits> d_color,          //[batch,3,point_num]
    torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> d_opacity          //[1,point_num]
)
{
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    constexpr float INV_SCALER = 1.0f / 128;//transmitance scale for fp16
    if (index < packed_grad.size(1))
    {
        float inv_scaleer = grad_inv_scaler[0] * INV_SCALER;
        PackedGrad* grads = (PackedGrad*)&packed_grad[blockIdx.y][index][0];
        d_ndc[blockIdx.y][0][index] = grads->dx * 0.5f * img_w * inv_scaleer;
        d_ndc[blockIdx.y][1][index] = grads->dy * 0.5f * img_h * inv_scaleer;
        d_ndc[blockIdx.y][2][index] = 0.0f;
        d_ndc[blockIdx.y][3][index] = 0.0f;
        d_cov2d_inv[blockIdx.y][0][0][index] = grads->inv_cov00 * inv_scaleer;
        d_cov2d_inv[blockIdx.y][0][1][index] = grads->inv_cov01 * inv_scaleer;
        d_cov2d_inv[blockIdx.y][1][0][index] = grads->inv_cov01 * inv_scaleer;
        d_cov2d_inv[blockIdx.y][1][1][index] = grads->inv_cov11 * inv_scaleer;
        d_color[blockIdx.y][0][index] = grads->r * inv_scaleer;
        d_color[blockIdx.y][1][index] = grads->g * inv_scaleer;
        d_color[blockIdx.y][2][index] = grads->b * inv_scaleer;
        if (blockIdx.y == 0)//todo fix
        {
            d_opacity[0][index] = grads->a * inv_scaleer;
        }
    }
}


#define RASTER_BACKWARD_PARAMS sorted_points.packed_accessor32<int32_t, 2, torch::RestrictPtrTraits>(),\
start_index.packed_accessor32<int32_t, 2, torch::RestrictPtrTraits>(),\
reinterpret_cast<PackedParams*>(packed_params.data_ptr<float>()),\
specific_tiles.packed_accessor32<int32_t, 2, torch::RestrictPtrTraits>(),\
final_transmitance.packed_accessor32<float, 4, torch::RestrictPtrTraits >(),\
last_contributor.packed_accessor32<short, 4, torch::RestrictPtrTraits>(),\
d_img.packed_accessor32<float, 4, torch::RestrictPtrTraits>(),\
d_trans_img.packed_accessor32<float, 4, torch::RestrictPtrTraits>(),\
d_depth_img.packed_accessor32<float, 4, torch::RestrictPtrTraits>(),\
reinterpret_cast<PackedGrad*>(packed_grad.data_ptr<float>()),\
err_sum.packed_accessor32<float, 3, torch::RestrictPtrTraits >(),\
err_square_sum.packed_accessor32<float, 3, torch::RestrictPtrTraits >(),\
tilesnum_x, img_h, img_w, packed_params.size(1), score_data

#define LAUNCH_RASTER_BACKWARD_KERNEL(TILE_H, TILE_W, STATISTIC, TRANS, DEPTH) \
    raster_backward_kernel<TILE_H, TILE_W, STATISTIC, TRANS, DEPTH, collect_pruning_score ? RasterScore::ProjectedOpacity : RasterScore::None><<<Block3d, Thread3d>>> (RASTER_BACKWARD_PARAMS);

#define DISPATCH_RASTER_BACKWARD_KERNEL(STATISTIC, TRANS, DEPTH) \
    if (tile_h == 8 && tile_w == 16) { \
        LAUNCH_RASTER_BACKWARD_KERNEL(8, 16, STATISTIC, TRANS, DEPTH); } \
    else if (tile_h == 12 && tile_w == 16) { \
        LAUNCH_RASTER_BACKWARD_KERNEL(12, 16, STATISTIC, TRANS, DEPTH); } \
    else if (tile_h == 16 && tile_w == 16) { \
        LAUNCH_RASTER_BACKWARD_KERNEL(16, 16, STATISTIC, TRANS, DEPTH); } \
    else if (tile_h == 8 && tile_w == 8) { \
        LAUNCH_RASTER_BACKWARD_KERNEL(8, 8, STATISTIC, TRANS, DEPTH); }


template<bool collect_pruning_score>
std::vector<at::Tensor> rasterize_backward(
    at::Tensor sorted_points,
    at::Tensor start_index,
    at::Tensor packed_params,
    std::optional<at::Tensor> specific_tiles_arg,
    at::Tensor final_transmitance,
    at::Tensor last_contributor,
    at::Tensor d_img,
    std::optional<at::Tensor> d_trans_img_arg,
    std::optional<at::Tensor> d_depth_img_arg,
    std::optional<at::Tensor> grad_inv_sacler_arg,
    int64_t img_h,
    int64_t img_w,
    int64_t tile_h,
    int64_t tile_w,
    bool enable_statistic
)
{
    at::DeviceGuard guard(packed_params.device());

    int64_t viewsnum = start_index.sizes()[0];
    int tilesnum_x = std::ceil(img_w / float(tile_w));
    int tilesnum_y = std::ceil(img_h / float(tile_h));
    int64_t tilesnum = tilesnum_x * tilesnum_y;
    int64_t render_tile_num = tilesnum;
    at::Tensor specific_tiles;
    if (specific_tiles_arg.has_value())
    {
        specific_tiles = *specific_tiles_arg;
        render_tile_num = specific_tiles.sizes()[1];
    }
    else
    {
        specific_tiles = torch::empty({ 0,0 }, packed_params.options().dtype(torch::kInt32));
    }
    at::Tensor d_trans_img;
    if (d_trans_img_arg.has_value())
    {
        d_trans_img = *d_trans_img_arg;
    }
    else
    {
        d_trans_img = torch::empty({ 0,0,0,0 }, d_img.options());
    }
    at::Tensor d_depth_img;
    if (d_depth_img_arg.has_value())
    {
        d_depth_img = *d_depth_img_arg;
    }
    else
    {
        d_depth_img = torch::empty({ 0,0,0,0 }, d_img.options());
    }
    at::Tensor grad_inv_sacler;
    if (grad_inv_sacler_arg.has_value())
    {
        grad_inv_sacler = *grad_inv_sacler_arg;
    }
    else
    {
        grad_inv_sacler = torch::ones({ 1 }, d_img.options());
    }
    int batch_num = packed_params.size(0);
    int points_num = packed_params.size(1);
    at::Tensor packed_grad = torch::zeros({ batch_num,points_num,sizeof(PackedGrad)/sizeof(float)}, packed_params.options());
    at::Tensor err_square_sum = torch::zeros({ batch_num,1,points_num }, packed_params.options());
    at::Tensor err_sum = torch::zeros({ batch_num,1,points_num }, packed_params.options());
    at::Tensor pruning_scores;
    float* score_data = nullptr;
    if constexpr (collect_pruning_score)
    {
        pruning_scores = torch::zeros({batch_num, points_num}, packed_params.options());
        score_data = pruning_scores.data_ptr<float>();
    }
    
    int tiles_per_block = 4;
    dim3 Block3d(std::ceil(render_tile_num / float(tiles_per_block)), viewsnum, 1);
    dim3 Thread3d(32, tiles_per_block);
    
    switch (ENCODE(enable_statistic, d_trans_img_arg.has_value(), d_depth_img_arg.has_value()))
    {
    case ENCODE(false, false, false):
        DISPATCH_RASTER_BACKWARD_KERNEL(false, false, false)
        break;
    case ENCODE(true, false, false):
        DISPATCH_RASTER_BACKWARD_KERNEL(true, false, false)
        break;
    case ENCODE(false, true, false):
        DISPATCH_RASTER_BACKWARD_KERNEL(false, true, false)
        break;
    case ENCODE(false, false, true):
        DISPATCH_RASTER_BACKWARD_KERNEL(false, false, true)
        break;
    case ENCODE(true, true, false):
        DISPATCH_RASTER_BACKWARD_KERNEL(true, true, false)
        break;
    case ENCODE(true, false, true):
        DISPATCH_RASTER_BACKWARD_KERNEL(true, false, true)
        break;
    case ENCODE(false, true, true):
        DISPATCH_RASTER_BACKWARD_KERNEL(false, true, true)
        break;
    case ENCODE(true, true, true):
        DISPATCH_RASTER_BACKWARD_KERNEL(true, true, true)
        break;
    default:
        break;
    }

    CUDA_CHECK_ERRORS;

    at::Tensor d_ndc = torch::empty({ batch_num,4,points_num }, packed_params.options());
    at::Tensor d_cov2d_inv = torch::empty({ batch_num,2,2,points_num }, packed_params.options());
    at::Tensor d_color = torch::empty({ batch_num,3,points_num }, packed_params.options());
    at::Tensor d_opacity = torch::empty({ 1,points_num }, packed_params.options());

    dim3 UnpackBlock3d(std::ceil(points_num / 512.0f), batch_num, 1);
    unpack_gradient<<<UnpackBlock3d,512>>>(
        packed_grad.packed_accessor32<float, 3, torch::RestrictPtrTraits>(),
        (float*)grad_inv_sacler.data_ptr(),img_h,img_w,
        d_ndc.packed_accessor32<float, 3, torch::RestrictPtrTraits >(),
        d_cov2d_inv.packed_accessor32<float, 4, torch::RestrictPtrTraits >(),
        d_color.packed_accessor32<float, 3, torch::RestrictPtrTraits >(),
        d_opacity.packed_accessor32<float, 2, torch::RestrictPtrTraits >());
    CUDA_CHECK_ERRORS;

    if constexpr (collect_pruning_score)
        return {d_ndc, d_cov2d_inv, d_color, d_opacity, err_sum, err_square_sum, pruning_scores};
    return { d_ndc ,d_cov2d_inv ,d_color,d_opacity,err_sum,err_square_sum };
}

template decltype(rasterize_backward<false>) rasterize_backward<false>;
template decltype(rasterize_backward<true>) rasterize_backward<true>;

template <typename T, size_t N>
static torch::PackedTensorAccessor32<T, N, torch::RestrictPtrTraits> empty_raster_accessor()
{
    const int32_t shape[N] = {};
    return {nullptr, shape, shape};
}

at::Tensor rasterize_rgb_score(
    at::Tensor sorted_points, at::Tensor start_index, at::Tensor packed_params,
    std::optional<at::Tensor> specific_tiles, at::Tensor transmittance, at::Tensor last_contributor,
    int64_t tile_h, int64_t tile_w)
{
    const auto device = packed_params.device();
    TORCH_CHECK(packed_params.is_cuda() && sorted_points.device() == device && start_index.device() == device
                && transmittance.device() == device && last_contributor.device() == device
                && (!specific_tiles || specific_tiles->device() == device), "RGB scoring requires forward buffers on the same GPU");
    at::DeviceGuard guard(device);
    TORCH_CHECK(packed_params.dim() == 3 && packed_params.size(2) == sizeof(PackedParams) / sizeof(float)
                && packed_params.is_contiguous(), "Expected contiguous packed raster parameters");
    const auto batch = packed_params.size(0);
    TORCH_CHECK(transmittance.dim() == 4 && transmittance.size(0) == batch && transmittance.size(1) == 1
                && transmittance.sizes() == last_contributor.sizes(), "Expected matching padded transmittance and contributor images");
    TORCH_CHECK((tile_h == 8 && tile_w == 8) || (tile_w == 16 && (tile_h == 8 || tile_h == 12 || tile_h == 16)),
                "Unsupported RGB scoring tile size");
    const int height = transmittance.size(2), width = transmittance.size(3);
    TORCH_CHECK(height % tile_h == 0 && width % tile_w == 0, "Expected forward images padded to the tile size");
    const int tiles_x = width / tile_w;
    const int64_t tile_count = tiles_x * (height / tile_h);
    TORCH_CHECK(sorted_points.dim() == 2 && sorted_points.size(0) == batch && start_index.dim() == 2
                && start_index.size(0) == batch && start_index.size(1) == tile_count + 2
                && (!specific_tiles || (specific_tiles->dim() == 2 && specific_tiles->size(0) == batch)),
                "Expected binning tables for the same views and tile grid");

    auto scores = torch::zeros(sorted_points.sizes(), packed_params.options().requires_grad(false));
    const auto tile_order = specific_tiles ? specific_tiles->packed_accessor32<int32_t, 2, torch::RestrictPtrTraits>()
                                           : empty_raster_accessor<int32_t, 2>();
    const int64_t num_tiles = specific_tiles ? specific_tiles->size(1) : tile_count;
    if (scores.numel() == 0 || packed_params.size(1) == 0 || num_tiles == 0)
        return scores;

    // The RGB specialization reads only forward buffers and writes one value per binning-table slot.
    const auto no_image_grad = empty_raster_accessor<float, 4>();
    const auto no_statistics = empty_raster_accessor<float, 3>();
    const dim3 threads(32, 4), blocks((num_tiles + 3) / 4, batch);
    const auto stream = c10::cuda::getCurrentCUDAStream();
#define LAUNCH_RGB_SCORE(H, W) \
    raster_backward_kernel<H, W, false, false, false, RasterScore::RgbTiles><<<blocks, threads, 0, stream>>>( \
        sorted_points.packed_accessor32<int32_t, 2, torch::RestrictPtrTraits>(), \
        start_index.packed_accessor32<int32_t, 2, torch::RestrictPtrTraits>(), \
        reinterpret_cast<const PackedParams*>(packed_params.data_ptr<float>()), tile_order, \
        transmittance.packed_accessor32<float, 4, torch::RestrictPtrTraits>(), \
        last_contributor.packed_accessor32<short, 4, torch::RestrictPtrTraits>(), \
        no_image_grad, no_image_grad, no_image_grad, nullptr, no_statistics, no_statistics, \
        tiles_x, height, width, packed_params.size(1), scores.data_ptr<float>())
    if (tile_w == 8)       { LAUNCH_RGB_SCORE(8, 8); }
    else if (tile_h == 8)  { LAUNCH_RGB_SCORE(8, 16); }
    else if (tile_h == 12) { LAUNCH_RGB_SCORE(12, 16); }
    else                   { LAUNCH_RGB_SCORE(16, 16); }
#undef LAUNCH_RGB_SCORE
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}
