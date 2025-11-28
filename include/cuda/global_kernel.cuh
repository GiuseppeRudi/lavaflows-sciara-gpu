//
// Created by giu20 on 15/11/2025.
//
#include "../../include/model/MassBalanceParams.hpp"

#pragma once

__global__
void global_kernel(
    double* temperatureCurrent,
    double* temperatureNext,
    unsigned int cols,
    unsigned int rows,
    unsigned int nHotBottomRows,
    unsigned int nHotTopRows);

__global__ void mass_balance_kernel_global(MassBalanceParams* mb);