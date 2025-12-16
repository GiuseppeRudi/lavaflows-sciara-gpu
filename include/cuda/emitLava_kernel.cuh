#pragma once
#include "../model/LavaEmitParams.hpp"

__global__
void emitLava_kernel( LavaEmitParams* __restrict__ p);