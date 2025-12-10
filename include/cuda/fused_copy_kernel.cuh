#pragma once

__global__ void fused_copy_kernel(
    double* __restrict__ Sh_dst,  const double* __restrict__ Sh_src,
    double* __restrict__ ST_dst,  const double* __restrict__ ST_src,
    double* __restrict__ Sz_dst,  const double* __restrict__ Sz_src,
    int totalElements);