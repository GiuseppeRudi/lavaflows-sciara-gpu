//
// Created by giu20 on 17/11/2025.
//
#pragma once

#include "../../include/model/MassBalanceParams.hpp"
#include "../../include/model/TempSolidifParams.hpp"
#include "../model/outFlowsParams.hpp"

namespace tiled{
__global__
void compute_outflows( const outFlowsParams* __restrict__ p);


__global__
void mass_balance( const MassBalanceParams* __restrict__ mb);


__global__
void computeNewTemperatureAndSolidification(const TempSolidifParams* __restrict__ ts);
}

