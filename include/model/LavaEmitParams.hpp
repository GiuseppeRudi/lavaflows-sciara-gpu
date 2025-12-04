#pragma once
#include "vent.cuh"   

struct LavaEmitParams {
    int rows, cols;
    double Pclock; 
    double emission_time; 
    double Pac; 
    double PTvent;
    double *Sh;
    double *Sh_next;
    double *ST;
    double *ST_next;

    double *total_emitted_lava;   
    double *elapsed_time;         

    TVent *vents;
    int num_vents;
};
