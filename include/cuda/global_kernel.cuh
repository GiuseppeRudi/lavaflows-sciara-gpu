//
// Created by giu20 on 15/11/2025.
//
#include "../../include/model/MassBalanceParams.hpp"

#include "../model/outFlowsParams.hpp"
#pragma once

__global__
void computeOutflows( const outFlowsParams* p);


__global__
void mass_balance_kernel_global(MassBalanceParams* mb);