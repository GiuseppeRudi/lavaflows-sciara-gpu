#pragma once

#include "../model/TempSolidifParams.hpp"

__global__
void computeNewTemperatureAndSolidification(const TempSolidifParams* __restrict__ ts);