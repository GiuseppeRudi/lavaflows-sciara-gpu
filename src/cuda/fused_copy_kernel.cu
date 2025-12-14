#include "../include/cuda/fused_copy_kernel.cuh"

__global__ void fused_copy_kernel(
    double* __restrict__ Sh_dst,  const double* __restrict__ Sh_src,
    double* __restrict__ ST_dst,  const double* __restrict__ ST_src,
    double* __restrict__ Sz_dst,  const double* __restrict__ Sz_src,
    int totalElements)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < totalElements; i += stride) {
        if (Sh_dst) Sh_dst[i] = Sh_src[i];
        if (ST_dst) ST_dst[i] = ST_src[i];
        if (Sz_dst) Sz_dst[i] = Sz_src[i];
    }
}
