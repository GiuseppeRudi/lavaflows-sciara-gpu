#include "../../include/cuda/emitLava_kernel.cuh"
#include "../../include/model/LavaEmitParams.hpp"
#include "../../include/core/buffer.h"
#include "../../include/model/vent.cuh"
#include <iostream>
using namespace std;

__global__
void emitLava_kernel(LavaEmitParams *p)
{
    // Solo il thread 0 lavora
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    
    // Loop su tutti i vents
    for (int idx = 0; idx < p->num_vents; idx++) {
        TVent &v = p->vents[idx];

        int i = v.y();
        int j = v.x();

        double old_h = GET(p->Sh, p->cols, i, j);
        double th = v.thickness(*p->elapsed_time, p->Pclock, 
                                (unsigned int)p->emission_time, p->Pac);
        double new_h = old_h + th;

        SET(p->Sh_next, p->cols, i, j, new_h);
        SET(p->ST_next, p->cols, i, j, p->PTvent);

        // Non serve atomicAdd perché c'è un solo thread
        *p->total_emitted_lava += th;
    }
}