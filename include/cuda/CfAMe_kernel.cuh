
#include "../../include/model/MassBalanceParams.hpp"
#include "../../include/model/TempSolidifParams.hpp"
#include "../../include/model/OutflowsBalanceParams.hpp"
#include "../model/outFlowsParams.hpp"
#pragma once

namespace cfame{
__global__
void outFlows_balance( const OutflowsBalanceParams* __restrict__ ob);


__global__
void computeNewTemperatureAndSolidification(const TempSolidifParams* __restrict__ ts);
}

