#include "../include/cuda/kernel_config.cuh"
#include "cuda_runtime.h"
#include "malloc.h"
#include <iostream>
#include <stdio.h>

#include "include/cuda/global_kernel.cuh"
#include "include/cuda/tiled_kernel.cuh"
#include "include/cuda/tiledHalo_kernel.cuh"
#include "include/cuda/CfAMe_kernel.cuh"
#include "include/cuda/CfAMo_kernel.cuh"
#include "include/cuda/emitLava_kernel.cuh"
#include "include/cuda/reduce_kernel.cuh"

#include "include/core/kernelMode.h"
#include "include/model/Sciara.cuh"
#include "include/core/args.h"
#include "include/core/io.h"
#include "include/core/buffer.h"
#include "include/utils/util.hpp"
#include "include/core/core.hpp"
#include "include/model/LavaEmitParams.hpp"
#include "include/model/MassBalanceParams.hpp"
#include "include/model/outFlowsParams.hpp"
#include "include/cuda/cuda_check.cuh"
#include "include/model/TempSolidifParams.hpp"
using namespace std;

#include "include/core/sciara_fv2.hpp"


int main(int argc, char** argv)
{

    KernelMode mode = KernelMode::GLOBAL;

    Sciara* sciara ;
    init(sciara);

    // cuda kernel 
    dim3 blockSize(BLOCK_DIM_X, BLOCK_DIM_Y);
    dim3 gridSize(GRID_SIZE_X, GRID_SIZE_Y);

    dim3 blockSizeCfame(BLOCK_DIM_X+2, BLOCK_DIM_Y+2);

    // ARGS
    int max_steps = atoi(argv[MAX_STEPS_ID]);
    int reduceInterval = atoi(argv[REDUCE_INTERVL_ID]);
    double thickness_threshold = atof(argv[THICKNESS_THRESHOLD_ID]);
    loadConfiguration(argv[INPUT_PATH_ID], sciara);

    double total_current_lava = -1;
    simulationInitialize(sciara);

    TVent *d_vents;
    int num_vents = sciara->simulation->vent.size();

    if (num_vents > 0) {
        cudaMallocManaged(&d_vents, num_vents * sizeof(TVent));
        
        for (int i = 0; i < num_vents; i++) {
            d_vents[i] = sciara->simulation->vent[i];
        }
    }

    LavaEmitParams *lp;
    cudaMallocManaged(&lp, sizeof(LavaEmitParams));
    lp->rows          = sciara->domain->rows;
    lp->cols          = sciara->domain->cols;
    lp->Pclock        = sciara->parameters->Pclock;
    lp->emission_time = sciara->simulation->emission_time;
    lp->Pac           = sciara->parameters->Pac;
    lp->PTvent        = sciara->parameters->PTvent;
    lp->Sh            = sciara->substates->Sh;
    lp->Sh_next       = sciara->substates->Sh_next;
    lp->ST            = sciara->substates->ST;
    lp->ST_next       = sciara->substates->ST_next;
    lp->elapsed_time  = sciara->simulation->elapsed_time;
    lp->total_emitted_lava = sciara->simulation->total_emitted_lava;
    lp->vents     = d_vents;
    lp->num_vents = num_vents;

    outFlowsParams *o;
    MassBalanceParams* mb;
    OutflowsBalanceParams *ob;

    if (mode == KernelMode::CFAME) {
        CUDA_CHECK(cudaMallocManaged(&ob, sizeof(OutflowsBalanceParams)));
        ob -> r = sciara->domain->rows;
        ob -> c = sciara->domain->cols;
        ob -> Xi = sciara->X->Xi;
        ob -> Xj = sciara->X->Xj;
        ob -> Sz = sciara->substates->Sz;
        ob -> Sh = sciara->substates->Sh;
        ob -> ST = sciara->substates->ST;
        ob -> Mf = sciara->substates->Mf;
        ob -> Pc = sciara->parameters->Pc;
        ob -> _a = sciara->parameters->a;
        ob -> _b = sciara->parameters->b;
        ob -> _c = sciara->parameters->c;
        ob -> _d = sciara->parameters->d;
        ob -> Sh_next = sciara->substates->Sh_next;
        ob -> ST_next = sciara->substates->ST_next;
    } else {
        CUDA_CHECK(cudaMallocManaged(&o, sizeof(outFlowsParams)));
        o -> r = sciara->domain->rows;
        o -> c = sciara->domain->cols;
        o -> Xi = sciara->X->Xi;
        o -> Xj = sciara->X->Xj;
        o -> Sz = sciara->substates->Sz;
        o -> Sh = sciara->substates->Sh;
        o -> ST = sciara->substates->ST;
        o -> Mf = sciara->substates->Mf;
        o -> Pc = sciara->parameters->Pc;
        o -> _a = sciara->parameters->a;
        o -> _b = sciara->parameters->b;
        o -> _c = sciara->parameters->c;
        o -> _d = sciara->parameters->d;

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
    }

    TempSolidifParams* ts;
    cudaMallocManaged(&ts, sizeof(TempSolidifParams));
    ts->rows    = sciara->domain->rows;
    ts->cols    = sciara->domain->cols;
    ts->Pepsilon= sciara->parameters->Pepsilon;
    ts->Psigma  = sciara->parameters->Psigma;
    ts->Pclock  = sciara->parameters->Pclock;
    ts->Pcool   = sciara->parameters->Pcool;
    ts->Prho    = sciara->parameters->Prho;
    ts->Pcv     = sciara->parameters->Pcv;
    ts->Pac     = sciara->parameters->Pac;
    ts->PTsol   = sciara->parameters->PTsol;
    ts->Sz      = sciara->substates->Sz;
    ts->Sz_next = sciara->substates->Sz_next;
    ts->Sh      = sciara->substates->Sh;
    ts->Sh_next = sciara->substates->Sh_next;
    ts->ST      = sciara->substates->ST;
    ts->ST_next = sciara->substates->ST_next;
    ts->Mf      = sciara->substates->Mf;
    ts->Mhs     = sciara->substates->Mhs;
    ts->Mb      = sciara->substates->Mb;

    util::Timer timer;

    size_t nbytes = sciara->domain->rows * sciara->domain->cols * sizeof(double);
    int dev = 0; // il device id

    cudaStream_t stream1, stream2, stream3;
    cudaStreamCreate(&stream1);
    cudaStreamCreate(&stream2);
    cudaStreamCreate(&stream3);

    cudaMemPrefetchAsync(sciara->substates->Sh,    nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->Sh_next, nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->ST,    nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->ST_next, nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->Sz,    nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->Sz_next, nbytes, dev, 0);
    cudaDeviceSynchronize();

    while ((max_steps > 0 && sciara->simulation->step < max_steps) || (*sciara->simulation->elapsed_time <= sciara->simulation->effusion_duration) || (total_current_lava == -1 || total_current_lava > thickness_threshold)) {
        *sciara->simulation->elapsed_time += sciara->parameters->Pclock;
        sciara->simulation->step++;
        if (sciara->simulation->step % 1000 == 0) {
            std::cout << "=== Simulation Step " << sciara->simulation->step << " ===\n";
            printf("Elapsed time [s]: %lf\n", static_cast<double>(timer.getTimeMilliseconds()) / 1000.0);
        }


        emitLava_kernel<<<1, 1>>>(lp);

        cudaMemcpyAsync(sciara->substates->Sh, sciara->substates->Sh_next, 
                        nbytes, cudaMemcpyDeviceToDevice, stream1);
        cudaMemcpyAsync(sciara->substates->ST, sciara->substates->ST_next, 
                        nbytes, cudaMemcpyDeviceToDevice, stream2);
        cudaStreamSynchronize(stream1);
        cudaStreamSynchronize(stream2);
       
        switch (mode) {
            case KernelMode::GLOBAL: global::compute_outflows<<<gridSize, blockSize>>>(o); break;
            case KernelMode::TILED: tiled::compute_outflows<<<gridSize, blockSize>>>(o); break;
            case KernelMode::TILED_HALO: tiledHalo::compute_outflows<<<gridSize, blockSize>>>(o); break;
            case KernelMode::CFAMO: cfamo::compute_outflows<<<gridSize, blockSize>>>(o); break;
            case KernelMode::CFAME: break;
        }

        switch (mode) {
            case KernelMode::GLOBAL: global::mass_balance<<<gridSize, blockSize>>>(mb); break;
            case KernelMode::TILED: tiled::mass_balance<<<gridSize, blockSize>>>(mb); break;
            case KernelMode::TILED_HALO: tiledHalo::mass_balance<<<gridSize, blockSize>>>(mb); break;
            case KernelMode::CFAMO: cfamo::mass_balance<<<gridSize, blockSize>>>(mb); break;
            case KernelMode::CFAME: cfame::outFlows_balance<<<gridSize, blockSizeCfame>>>(ob); break;
        }


        cudaMemcpyAsync(sciara->substates->Sh, sciara->substates->Sh_next, 
                nbytes, cudaMemcpyDeviceToDevice, stream1);
        cudaMemcpyAsync(sciara->substates->ST, sciara->substates->ST_next, 
                        nbytes, cudaMemcpyDeviceToDevice, stream2);
        cudaStreamSynchronize(stream1);
        cudaStreamSynchronize(stream2);

        switch (mode) {
            case KernelMode::GLOBAL: global::computeNewTemperatureAndSolidification<<<gridSize,blockSize>>>(ts); break;
            case KernelMode::TILED: tiled::computeNewTemperatureAndSolidification<<<gridSize,blockSize>>>(ts); break;
            case KernelMode::TILED_HALO: tiledHalo::computeNewTemperatureAndSolidification<<<gridSize,blockSize>>>(ts); break;
            case KernelMode::CFAMO: cfamo::computeNewTemperatureAndSolidification<<<gridSize,blockSize>>>(ts); break;
            case KernelMode::CFAME: cfame::computeNewTemperatureAndSolidification<<<gridSize,blockSize>>>(ts); break;
        }

        cudaMemcpyAsync(sciara->substates->Sz, sciara->substates->Sz_next, 
                        nbytes, cudaMemcpyDeviceToDevice, stream1);
        cudaMemcpyAsync(sciara->substates->Sh, sciara->substates->Sh_next, 
                        nbytes, cudaMemcpyDeviceToDevice, stream2);
        cudaMemcpyAsync(sciara->substates->ST, sciara->substates->ST_next, 
                        nbytes, cudaMemcpyDeviceToDevice, stream3);
        cudaStreamSynchronize(stream1);
        cudaStreamSynchronize(stream2);
        cudaStreamSynchronize(stream3);

        // Global reduction
        if (sciara->simulation->step % reduceInterval == 0)
            total_current_lava = reduceOnGPU(sciara->substates->Sh, sciara->domain->rows, sciara->domain->cols);
            // total_current_lava = reduceAdd(

        if (sciara->simulation->step % 1000 == 0) {
            printf("Emitted lava [m]: %lf\n", *(sciara->simulation->total_emitted_lava));
            printf("Current lava [m]: %lf\n", total_current_lava);
        }

    }

    printf("Saving output to %s...\n", argv[OUTPUT_PATH_ID]);
    saveConfiguration(argv[OUTPUT_PATH_ID], sciara);

    // printf("Releasing memory...\n");
    // finalize(sciara);

    return 0;
}

// allo step 4686 la current lava inizia a variare da quella sequenziale
// allo step 63 c'è la prima solidificazione
// allo step ~~ 7900 non viene più emessa lava