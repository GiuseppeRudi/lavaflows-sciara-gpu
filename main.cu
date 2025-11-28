//
// Created by giu20 on 15/11/2025.
//

#include "../include/cuda/kernel_config.cuh"
#include "cuda_runtime.h"
#include "malloc.h"
#include <iostream>
#include <stdio.h>
#include "include/cuda/global_kernel.cuh"
#include "include/core/kernelMode.h"
#include "include/model/Sciara.h"
#include "include/core/args.h"
#include "include/core/io.h"
#include "include/core/buffer.h"
#include "include/utils/util.hpp"
#include "include/core/core.hpp"
#include "include/model/LavaEmitParams.hpp"
#include "include/model/MassBalanceParams.hpp"
#include "include/core/swapCA.h"
#include "include/cuda/cuda_check.cuh"

using namespace std;


int main(int argc, char** argv)
{
    KernelMode mode = KernelMode::GLOBAL;

    Sciara* sciara;

    // cudaMallocManaged
    init(sciara);

    // cuda kernel 
    dim3 blockSize(BLOCK_DIM_X, BLOCK_DIM_Y);
    dim3 gridSize(GRID_SIZE_X, GRID_SIZE_Y);

    // ARGS
    int max_steps = atoi(argv[MAX_STEPS_ID]);
    int reduceInterval = atoi(argv[REDUCE_INTERVL_ID]);
    double thickness_threshold = atof(argv[THICKNESS_THRESHOLD_ID]);
    loadConfiguration(argv[INPUT_PATH_ID], sciara);


    double total_current_lava = -1;
    simulationInitialize(sciara);

    util::Timer timer;


    while ((max_steps > 0 && sciara->simulation->step < max_steps) || (sciara->simulation->elapsed_time <= sciara->simulation->effusion_duration) || (total_current_lava == -1 || total_current_lava > thickness_threshold))
    {
        sciara->simulation->elapsed_time += sciara->parameters->Pclock;
        sciara->simulation->step++;

        LavaEmitParams lp;
        lp.rows = sciara->domain->rows;
        lp.cols = sciara->domain->cols;
        lp.Pclock = sciara->parameters->Pclock;
        lp.emission_time = sciara->simulation->emission_time;
        lp.Pac = sciara->parameters->Pac;
        lp.PTvent = sciara->parameters->PTvent;

        lp.Sh = sciara->substates->Sh;
        lp.Sh_next = sciara->substates->Sh_next;
        lp.ST  = sciara->substates->ST;
        lp.ST_next  = sciara->substates->ST_next;

        std::cout << "=== Simulation Step " << sciara->simulation->step << " - Elapsed Time: " << sciara->simulation->elapsed_time << " ===\n";
        
        emitLavaAllVents(lp, sciara->simulation->vent, sciara->simulation->elapsed_time, sciara->simulation->total_emitted_lava);
            
        cout << "End emitLava \n";

        swapCA(&sciara->substates->Sh, &sciara->substates->Sh_next);
        swapCA(&sciara->substates->ST, &sciara->substates->ST_next);

        // outflows_kernel_global<<<gridSize, blockSize>>>(sciara-

        MassBalanceParams* mb;

        cudaMallocManaged(&mb, sizeof(MassBalanceParams));

        mb->rows = sciara->domain->rows;
        mb->cols = sciara->domain->cols;
        mb->Xi = sciara->X->Xi;
        mb->Xj = sciara->X->Xj;
        mb->Sh = sciara->substates->Sh;
        mb->Sh_next = sciara->substates->Sh_next;
        mb->ST = sciara->substates->ST;
        mb->ST_next = sciara->substates->ST_next;
        mb->Mf = sciara->substates->Mf;

        cout << "cudaMallocManaged for MassBalanceParams\n";

        cout << "Launching mass_balance_kernel_global<<<" << gridSize.x << ", " << gridSize.y << ">, <" << blockSize.x << ", " << blockSize.y << ">\n";
        mass_balance_kernel_global<<<gridSize, blockSize>>>(mb);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(mb));

        swapCA(&sciara->substates->Sh, &sciara->substates->Sh_next);
        swapCA(&sciara->substates->ST, &sciara->substates->ST_next);


        if(sciara->simulation->step > 30){
            return 1;
        }

        // Global reduction
        if (sciara->simulation->step % reduceInterval == 0)
        total_current_lava = reduceAdd(sciara->domain->rows, sciara->domain->cols, sciara->substates->Sh);
    }

    return 0;
}
