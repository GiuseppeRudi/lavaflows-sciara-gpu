#include "include/cuda/reduce_kernel.cuh"
#pragma once
#include <cuda_runtime.h>


double reduceOnGPU(double *d_buf, size_t rows, size_t cols);