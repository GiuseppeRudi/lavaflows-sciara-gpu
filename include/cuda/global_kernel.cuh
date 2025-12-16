//
// Created by giu20 on 15/11/2025.
//
#include "../../include/model/MassBalanceParams.hpp"
#include "../model/outFlowsParams.hpp"
#pragma once

namespace global{
__global__
void compute_outflows( const outFlowsParams* __restrict__ p);


__global__
void mass_balance( const MassBalanceParams* __restrict__ mb);

}


