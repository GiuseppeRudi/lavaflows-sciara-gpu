
#include "../../include/model/OutflowsBalanceParams.hpp"
#pragma once

namespace cfame{
__global__
void outFlows_balance( const OutflowsBalanceParams* __restrict__ ob);

}

