
#include "../../include/model/MassBalanceParams.hpp"
#include "../../include/model/TempSolidifParams.hpp"
#include "../model/outFlowsParams.hpp"
#pragma once

namespace cfame{
__global__
void compute_outflows( const outFlowsParams* p);


__global__
void mass_balance( const MassBalanceParams* mb);


__global__
void computeNewTemperatureAndSolidification(const TempSolidifParams* ts);
}


