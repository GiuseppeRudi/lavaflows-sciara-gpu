
#include "../../include/model/MassBalanceParams.hpp"
#include "../../include/model/TempSolidifParams.hpp"
#include "../model/outFlowsParams.hpp"
#pragma once

namespace cfame{
__global__
void outFlows_balance( const outFlowsParams* p, const MassBalanceParams* mb);


__global__
void computeNewTemperatureAndSolidification(const TempSolidifParams* ts);
}


