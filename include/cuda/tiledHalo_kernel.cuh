//
// Created by giu20 on 17/11/2025.
//

#pragma once

#include "../../include/model/MassBalanceParams.hpp"
#include "../model/outFlowsParams.hpp"

namespace tiledHalo{
__global__
void compute_outflows( const outFlowsParams*  __restrict__ p);


__global__
void mass_balance( const MassBalanceParams* __restrict__ mb);
}

