#include "../../include/cuda/emitLava_kernel.cuh"
#include "../../include/model/LavaEmitParams.hpp"
#include "../../include/core/buffer.h"
#include "../../include/model/vent.cuh"
#include "../../include/model/ConstantParams.hpp"

#include <iostream>
using namespace std;

__global__
void emitLava_kernel(LavaEmitParams *p) {

    if(threadIdx.x == 0) *p->elapsed_time+=d_params_const.Pclock;
    int c  = d_params_const.cols;
    
    // for (int idx = 0; idx < p->num_vents; idx++) {
    TVent &v = p->vents[threadIdx.x];

    int i = v.y();
    int j = v.x();

    double old_h = GET(p->Sh, c, i, j);
    double th = v.thickness(*p->elapsed_time, d_params_const.Pclock, 
                            (unsigned int)d_params_const.emission_time, d_params_const.Pac);

            
    
    
    double new_h = old_h + th;

    SET(p->Sh_next, c, i, j, new_h);
    SET(p->ST_next, c, i, j, d_params_const.PTvent);

        
    // *p->total_emitted_lava += th;
}