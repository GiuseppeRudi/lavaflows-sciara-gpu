#include "../../include/cuda/emitLava_kernel.cuh"
#include "../../include/model/LavaEmitParams.hpp"
#include "../../include/core/buffer.h"
#include "../../include/model/vent.cuh"
#include "../../include/model/ConstantParams.hpp"
#include "../../main.cu"

#include <iostream>
using namespace std;

__global__
void emitLava_kernel(LavaEmitParams *p)
{

    int c  = d_params_const.cols;

    // Solo il thread 0 lavora
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    
    // Loop su tutti i vents
    for (int idx = 0; idx < p->num_vents; idx++) {
        TVent &v = p->vents[idx];

        int i = v.y();
        int j = v.x();

        double old_h = GET(p->Sh, c, i, j);
        double th = v.thickness(*p->elapsed_time, d_params_const.Pclock, 
                                (unsigned int)d_params_const.emission_time, d_params_const.Pac);
        double new_h = old_h + th;

        SET(p->Sh_next, c, i, j, new_h);
        SET(p->ST_next, c, i, j, d_params_const.PTvent);

        // Non serve atomicAdd perché c'è un solo thread
        *p->total_emitted_lava += th;
    }
}