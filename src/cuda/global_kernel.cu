//
// Created by giu20 on 15/11/2025.
//

#include "../../include/cuda/global_kernel.cuh"
#include "../../include/model/MassBalanceParams.hpp"
#include "../../include/core/buffer.h"
#include "../../include/core/constants.h"
#include <iostream>
using namespace std;

__global__
void global_kernel(
    double* temperatureCurrent,
    double* temperatureNext,
    unsigned int cols,
    unsigned int rows,
    unsigned int nHotBottomRows,
    unsigned int nHotTopRows)
{
    // rows of the matrix saved in register in each single threads
    unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;

    // cols of the matrix
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;

    // check the out of bound 
    if ((i >= nHotTopRows && i< (rows - nHotBottomRows)) && (j >=1) && (j <  (cols -1)) )
    {
        temperatureNext[i * cols + j] = (1.0) / (20.0) * ((4 * (temperatureCurrent[i * cols + (j + 1)] + \
                                                           temperatureCurrent[i * cols + (j - 1)] + \
                                                           temperatureCurrent[(i -1 ) * cols + j] + \
                                                           temperatureCurrent[(i + 1) * cols + j] ) ) + \
                                                          temperatureCurrent[(i + 1) * cols + (j+1)] + \
                                                          temperatureCurrent[(i + 1) * cols + (j-1)] + \
                                                          temperatureCurrent[(i - 1) * cols + (j+1)] + \
                                                          temperatureCurrent[(i - 1) * cols + (j-1)]);
    }

    __syncthreads();
}

__global__ void mass_balance_kernel_global(MassBalanceParams* mb) {
    unsigned i = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= mb->rows || j >= mb->cols) {
        return;
    }

    const int inflowsIndices[8] = {3, 2, 1, 0, 6, 7, 4, 5};
    double inFlow;
    double outFlow;
    double neigh_t;

    double initial_h = GET(mb->Sh, mb->cols, i, j);
    double initial_t = GET(mb->ST, mb->cols, i, j);
    double h_next = initial_h;
    double t_next = initial_h * initial_t;

    // if (i <= 10 && j <= 10) {
    //     printf("Cell (%d,%d) initial_h=%f initial_t=%f\n", i, j, initial_h, initial_t);
    // }

    for (int n = 1; n < MOORE_NEIGHBORS; ++n) {
        int ni = i + mb->Xi[n];
        int nj = j + mb->Xj[n];

        if (ni < 0 || nj < 0 || ni >= mb->rows || nj >= mb->cols) {
            continue;
        }

        neigh_t = GET(mb->ST, mb->cols, ni, nj);

        inFlow  = BUF_GET(mb->Mf, mb->rows, mb->cols, inflowsIndices[n - 1], ni, nj);
        outFlow = BUF_GET(mb->Mf, mb->rows, mb->cols, n - 1, i, j);

        // if (i <= 10 && j <= 10) {
        //     printf("  n=%d -> ni=%d nj=%d inFlow=%f outFlow=%f neigh_t=%f\n", n, ni, nj, inFlow, outFlow, neigh_t);
        // }

        h_next += inFlow - outFlow;
        t_next += (inFlow * neigh_t - outFlow * initial_t);
    }

    if (h_next > 0.0) {
        t_next /= h_next;
        SET(mb->ST_next, mb->cols, i, j, t_next);
        SET(mb->Sh_next, mb->cols, i, j, h_next);
    }

    if (i <= 10 && j <= 10) {
        printf("  Final: h_next=%f t_next=%f\n", h_next, t_next);
    }
}