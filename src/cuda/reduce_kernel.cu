#include "../../include/cuda/reduce_kernel.cuh"
#include <thrust/reduce.h>
#include <thrust/device_ptr.h>

double reduce_kernel(double* __restrict__ d_buf, size_t rows, size_t cols) {

    cudaGetLastError();
    size_t N = rows * cols;
    thrust::device_ptr<double> dev_ptr(d_buf);
    double sum = thrust::reduce(dev_ptr, dev_ptr + N, 0.0, thrust::plus<double>());

    return sum;
}