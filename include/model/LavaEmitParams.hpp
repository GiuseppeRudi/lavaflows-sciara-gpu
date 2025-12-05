#pragma once
#include "vent.cuh"   

struct LavaEmitParams {
    double *Sh;
    double *Sh_next;
    double *ST;
    double *ST_next;
    double *total_emitted_lava;   
    double *elapsed_time;         
    TVent *vents;
    int num_vents;
};
