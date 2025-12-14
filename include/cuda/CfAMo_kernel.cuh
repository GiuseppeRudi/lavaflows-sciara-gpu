//
// Created by giu20 on 15/11/2025.
//
#include "../../include/model/MassBalanceParams.hpp"
#include "../model/outFlowsParams.hpp"
#pragma once

namespace cfamo{
__global__ void outFlows_balance( const OutflowsBalanceParams* __restrict__ ob);
}


