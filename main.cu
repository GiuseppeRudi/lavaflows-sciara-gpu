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
#include "include/cuda/tempSolidi_kernel.cuh"
#include "include/cuda/fused_copy_kernel.cuh"

#include "include/core/kernelMode.h"
#include "include/model/Sciara.cuh"
#include "include/model/Sciara.cuh"
#include "include/core/args.h"
#include "include/core/io.h"
#include "include/core/buffer.h"
#include "include/utils/util.hpp"
#include "include/core/core.hpp"

#include "include/model/ConstantParams.cuh"
#include "include/model/LavaEmitParams.hpp"
#include "include/model/MassBalanceParams.hpp"
#include "include/model/outFlowsParams.hpp"
#include "include/cuda/cuda_check.cuh"
#include "include/model/TempSolidifParams.hpp"
using namespace std;


int main(int argc, char** argv) {

    KernelMode mode = KernelMode::CFAMO;
    printf("=== %s MODE ===\n",toString(mode));
    printf("=== BlockSize: %dx%d ===\n",BLOCK_DIM_X,BLOCK_DIM_Y);
    cudaSetDevice(1);

    Sciara* sciara ;
    init(sciara);

    dim3 blockSize(BLOCK_DIM_X, BLOCK_DIM_Y);
    dim3 gridSize(GRID_SIZE_X, GRID_SIZE_Y);
    dim3 blockSizeCfa(TILE_X_HALO, TILE_Y_HALO);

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
    lp->Sh = sciara->substates->Sh;
    lp->Sh_next = sciara->substates->Sh_next;
    lp->ST = sciara->substates->ST;
    lp->ST_next = sciara->substates->ST_next;
    lp->elapsed_time = sciara->simulation->elapsed_time;
    lp->total_emitted_lava = sciara->simulation->total_emitted_lava;
    lp->vents = d_vents;
    lp->num_vents = num_vents;

    outFlowsParams *o;
    MassBalanceParams* mb;
    OutflowsBalanceParams *ob;

    if (mode == KernelMode::CFAME || mode == KernelMode::CFAMO) {
        CUDA_CHECK(cudaMallocManaged(&ob, sizeof(OutflowsBalanceParams)));
        ob -> Sz = sciara->substates->Sz;
        ob -> Sh = sciara->substates->Sh;
        ob -> ST = sciara->substates->ST;
        ob -> Mf = sciara->substates->Mf;
        ob -> Sh_next = sciara->substates->Sh_next;
        ob -> ST_next = sciara->substates->ST_next;
    } else {
        CUDA_CHECK(cudaMallocManaged(&o, sizeof(outFlowsParams)));
        o -> Sz = sciara->substates->Sz;
        o -> Sh = sciara->substates->Sh;
        o -> ST = sciara->substates->ST;
        o -> Mf = sciara->substates->Mf;

        cudaMallocManaged(&mb, sizeof(MassBalanceParams));
        mb->Sh = sciara->substates->Sh;
        mb->Sh_next = sciara->substates->Sh_next;
        mb->ST = sciara->substates->ST;
        mb->ST_next = sciara->substates->ST_next;
        mb->Mf = sciara->substates->Mf;
    }

    TempSolidifParams* ts;
    cudaMallocManaged(&ts, sizeof(TempSolidifParams));
    ts->Sz = sciara->substates->Sz;
    ts->Sz_next = sciara->substates->Sz_next;
    ts->Sh = sciara->substates->Sh;
    ts->Sh_next = sciara->substates->Sh_next;
    ts->ST = sciara->substates->ST;
    ts->ST_next = sciara->substates->ST_next;
    ts->Mf = sciara->substates->Mf;
    ts->Mhs = sciara->substates->Mhs;
    ts->Mb = sciara->substates->Mb;

    size_t nbytes = sciara->domain->rows * sciara->domain->cols * sizeof(double);
    int dev = 1; 

    int totalElements = sciara->domain->rows * sciara->domain->cols;
    dim3 copyBlock(BLOCK_DIM_X*BLOCK_DIM_Y);
    dim3 copyGrid(GRID_SIZE_X*GRID_SIZE_Y);
    
    cudaStream_t stream[4];
    for(int i = 0; i < 4; i++) cudaStreamCreate(&stream[i]);
    
    ConstantParams h_params;
    h_params.rows = sciara->domain->rows;
    h_params.cols = sciara->domain->cols;
    h_params.Pclock = sciara->parameters->Pclock;
    h_params.emission_time = sciara->simulation->emission_time;
    h_params.PTvent = sciara->parameters->PTvent;
    h_params.Pc = sciara->parameters->Pc;
    h_params._a = sciara->parameters->a;
    h_params._b = sciara->parameters->b;
    h_params._c = sciara->parameters->c;
    h_params._d = sciara->parameters->d;
    h_params.Pepsilon = sciara->parameters->Pepsilon;
    h_params.Psigma = sciara->parameters->Psigma;
    h_params.Pcool = sciara->parameters->Pcool;
    h_params.Prho = sciara->parameters->Prho;
    h_params.Pcv = sciara->parameters->Pcv;
    h_params.PTsol = sciara->parameters->PTsol;
    h_params.Pac = sciara->parameters->Pac;
    static const int h_inflowsIndices[NUMBER_OF_OUTFLOWS] = {3, 2, 1, 0, 6, 7, 4, 5};

    memcpy(h_params.Xi, sciara->X->Xi, MOORE_NEIGHBORS * sizeof(int));
    memcpy(h_params.Xj, sciara->X->Xj, MOORE_NEIGHBORS * sizeof(int));
    

    cudaMemcpyToSymbol(d_params_const, &h_params, sizeof(ConstantParams));
    cudaMemcpyToSymbol(
        inflowsIndices,
        h_inflowsIndices,
        sizeof(h_inflowsIndices)
    );

    cudaMemPrefetchAsync(sciara->substates->Sh,    nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->Sh_next, nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->ST,    nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->ST_next, nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->Sz,    nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->Sz_next, nbytes, dev, 0);
    cudaDeviceSynchronize();

    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    cudaStream_t mainStream;
    cudaStreamCreate(&mainStream);
    
    double *h_current_lava_pinned;
    cudaHostAlloc(&h_current_lava_pinned, sizeof(double), cudaHostAllocMapped);
    *h_current_lava_pinned = -1.0;
    
    cudaStreamBeginCapture(mainStream, cudaStreamCaptureModeGlobal);
    
    emitLava_kernel<<<1, 2, 0, mainStream>>>(lp);
    
    fused_copy_kernel<<<copyGrid, copyBlock, 0, mainStream>>>(
        sciara->substates->Sh, sciara->substates->Sh_next,
        sciara->substates->ST, sciara->substates->ST_next,
        nullptr, nullptr,
        totalElements
    );
    
    if (mode == KernelMode::GLOBAL) {
        global::compute_outflows<<<gridSize, blockSize, 0, mainStream>>>(o);
        global::mass_balance<<<gridSize, blockSize, 0, mainStream>>>(mb);
    } 
    else if (mode == KernelMode::TILED) {
        tiled::compute_outflows<<<gridSize, blockSize, 0, mainStream>>>(o);
        tiled::mass_balance<<<gridSize, blockSize, 0, mainStream>>>(mb);
    } 
    else if (mode == KernelMode::TILED_HALO) {
        tiledHalo::compute_outflows<<<gridSize, blockSize, 0, mainStream>>>(o);
        tiledHalo::mass_balance<<<gridSize, blockSize, 0, mainStream>>>(mb);
    }
    else if (mode == KernelMode::CFAME) {
        cfame::outFlows_balance<<<gridSize, blockSizeCfa, 0, mainStream>>>(ob);
    }
    else if (mode == KernelMode::CFAMO) {
        cfamo::outFlows_balance<<<gridSize, blockSizeCfa, 0, mainStream>>>(ob);
    } 
    
    fused_copy_kernel<<<copyGrid, copyBlock, 0, mainStream>>>(
        sciara->substates->Sh, sciara->substates->Sh_next,
        sciara->substates->ST, sciara->substates->ST_next,
        nullptr, nullptr,
        totalElements
    );
    
    computeNewTemperatureAndSolidification<<<gridSize, blockSize, 0, mainStream>>>(ts);
    
    fused_copy_kernel<<<copyGrid, copyBlock, 0, mainStream>>>(
        sciara->substates->Sz, sciara->substates->Sz_next,
        sciara->substates->Sh, sciara->substates->Sh_next,
        sciara->substates->ST, sciara->substates->ST_next,
        totalElements
    );
    
    cudaStreamEndCapture(mainStream, &graph);

    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
    cudaGraphDestroy(graph); 
    
    total_current_lava = -1;
    bool should_continue = true;
    int batch_size = 1000; 

    // util::Timer timer;

    float totalKernelTimeMs = 0.0f;
    
    while (should_continue) {
        cudaEvent_t batchStart, batchStop;
        cudaEventCreate(&batchStart);
        cudaEventCreate(&batchStop);
        
        sciara->simulation->step+=batch_size;
        
        cudaEventRecord(batchStart, mainStream);

        for (int i = 0; i < batch_size; i++) cudaGraphLaunch(graphExec, mainStream);

        cudaEventRecord(batchStop, mainStream);
        cudaEventSynchronize(batchStop);

        float batchTime = 0.0f;
        cudaEventElapsedTime(&batchTime, batchStart, batchStop);

        totalKernelTimeMs += batchTime;
        
        cudaStreamSynchronize(mainStream);
        
        total_current_lava = reduce_kernel(sciara->substates->Sh, sciara->domain->rows, sciara->domain->cols);
        
        // std::cout << "=== Simulation Step " << sciara->simulation->step << " ===\n";
        // printf("Elapsed time [s]: %lf\n", static_cast<double>(timer.getTimeMilliseconds()) / 1000.0);
        // printf("Current lava [m]: %lf\n", total_current_lava);
        
        bool condition1 = (max_steps > 0 && sciara->simulation->step < max_steps);
        bool condition2 = (*sciara->simulation->elapsed_time <= sciara->simulation->effusion_duration);
        bool condition3 = (total_current_lava == -1 || total_current_lava > thickness_threshold);
        
        should_continue = (condition1 || condition2 || condition3);
        //if(sciara->simulation->step == 15000 && mode != KernelMode::CFAMO) batch_size = 460;
        //if(sciara->simulation->step == 15000 && mode == KernelMode::CFAMO) batch_size = 784;

        cudaEventDestroy(batchStart);
        cudaEventDestroy(batchStop);
    }

    printf("=== Total GPU kernel time: %.3f ms (%.6f s) ===\n", totalKernelTimeMs, totalKernelTimeMs / 1000.0f);
    
    cudaDeviceSynchronize();
    
    //std::cout << "Simulation completed at step " << sciara->simulation->step << "\n";
    // printf("Final elapsed time [s]: %lf\n",  static_cast<double>(timer.getTimeMilliseconds()) / 1000.0);

    cudaGraphExecDestroy(graphExec);
    cudaStreamDestroy(mainStream);
    cudaFreeHost(h_current_lava_pinned);

    printf("Saving output to %s...\n", argv[OUTPUT_PATH_ID]);
    saveConfiguration(argv[OUTPUT_PATH_ID], sciara);

    printf("Releasing memory...\n");
    finalize(sciara);
    
    return 0;
}

// At step 4686, the current lava starts deviating from the sequential pattern
// At step 63, the first solidification occurs
// Around step 7900, lava emission stops
// Around step 15784, the simulation ends (CFAMO)
// Around step 15460, the simulation ends (OTHERS)
