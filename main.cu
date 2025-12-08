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


#include "include/core/kernelMode.h"
#include "include/model/Sciara.cuh"
#include "include/core/args.h"
#include "include/core/io.h"
#include "include/core/buffer.h"
#include "include/utils/util.hpp"
#include "include/core/core.hpp"

#include "include/model/ConstantParams.hpp"
#include "include/model/LavaEmitParams.hpp"
#include "include/model/MassBalanceParams.hpp"
#include "include/model/outFlowsParams.hpp"
#include "include/cuda/cuda_check.cuh"
#include "include/model/TempSolidifParams.hpp"
using namespace std;

#include "include/core/sciara_fv2.hpp"


__global__ void fused_copy_kernel(
    double* __restrict__ Sh_dst,  const double* __restrict__ Sh_src,
    double* __restrict__ ST_dst,  const double* __restrict__ ST_src,
    double* __restrict__ Sz_dst,  const double* __restrict__ Sz_src,
    int totalElements)
{
    // Grid-stride loop per massimo utilizzo GPU
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Numero di coppie double2
    int vec2Count = totalElements / 2;
    
    // Cast a double2 (assumendo allineamento valido da cudaMallocManaged)
    double2* Sh_dst_vec = reinterpret_cast<double2*>(Sh_dst);
    const double2* Sh_src_vec = reinterpret_cast<const double2*>(Sh_src);
    double2* ST_dst_vec = reinterpret_cast<double2*>(ST_dst);
    const double2* ST_src_vec = reinterpret_cast<const double2*>(ST_src);
    double2* Sz_dst_vec = reinterpret_cast<double2*>(Sz_dst);
    const double2* Sz_src_vec = reinterpret_cast<const double2*>(Sz_src);
    
    // Copia vettoriale con grid-stride loop
    for (int i = idx; i < vec2Count; i += stride) {
        if (Sh_dst) Sh_dst_vec[i] = Sh_src_vec[i];
        if (ST_dst) ST_dst_vec[i] = ST_src_vec[i];
        if (Sz_dst) Sz_dst_vec[i] = Sz_src_vec[i];
    }
    
    // Gestisci ultimo elemento dispari (se totalElements è dispari)
    if (totalElements & 1) {  // Bitwise più veloce di %
        int lastIdx = totalElements - 1;
        if (idx == 0) {
            if (Sh_dst) Sh_dst[lastIdx] = Sh_src[lastIdx];
            if (ST_dst) ST_dst[lastIdx] = ST_src[lastIdx];
            if (Sz_dst) Sz_dst[lastIdx] = Sz_src[lastIdx];
        }
    }
}


int main(int argc, char** argv) {

    KernelMode mode = KernelMode::CFAME;
    cudaSetDevice(1);

    Sciara* sciara ;
    init(sciara);

    // cuda kernel 
    dim3 blockSize(BLOCK_DIM_X, BLOCK_DIM_Y);
    dim3 gridSize(GRID_SIZE_X, GRID_SIZE_Y);
    dim3 blockSizeCfa(TILE_Y_HALO, TILE_X_HALO);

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
    int dev = 0; 

    int totalElements = sciara->domain->rows * sciara->domain->cols;
    dim3 copyBlock(256);
    dim3 copyGrid((totalElements + copyBlock.x - 1) / copyBlock.x);
    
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
    memcpy(h_params.Xi, sciara->X->Xi, MOORE_NEIGHBORS * sizeof(int));
    memcpy(h_params.Xj, sciara->X->Xj, MOORE_NEIGHBORS * sizeof(int));


    cudaMemcpyToSymbol(d_params_const, &h_params, sizeof(ConstantParams));

    cudaMemPrefetchAsync(sciara->substates->Sh,    nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->Sh_next, nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->ST,    nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->ST_next, nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->Sz,    nbytes, dev, 0);
    cudaMemPrefetchAsync(sciara->substates->Sz_next, nbytes, dev, 0);
    cudaDeviceSynchronize();

    // ============================================
    // PREPARAZIONE CUDA GRAPH
    // ============================================
    
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    cudaStream_t mainStream;
    cudaStreamCreate(&mainStream);
    
    // Host memory pinned per check asincrono
    double *h_current_lava_pinned;
    cudaHostAlloc(&h_current_lava_pinned, sizeof(double), cudaHostAllocMapped);
    *h_current_lava_pinned = -1.0;
    
    // ============================================
    // CATTURA DEL GRAPH (1 iterazione completa)
    // ============================================
    
    std::cout << "Capturing CUDA Graph...\n";
    cudaStreamBeginCapture(mainStream, cudaStreamCaptureModeGlobal);
    
    // 1. Emit Lava
    emitLava_kernel<<<1, 2, 0, mainStream>>>(lp);
    
    // 2. First Copy (Sh, ST)
    fused_copy_kernel<<<copyGrid, copyBlock, 0, mainStream>>>(
        sciara->substates->Sh, sciara->substates->Sh_next,
        sciara->substates->ST, sciara->substates->ST_next,
        nullptr, nullptr,
        totalElements
    );
    
    // 3. Compute Outflows & Mass Balance (basato su mode fissata)
    if (mode == KernelMode::GLOBAL) {
        global::compute_outflows<<<gridSize, blockSize, 0, mainStream>>>(o);
        global::mass_balance<<<gridSize, blockSize, 0, mainStream>>>(mb);
    } else if (mode == KernelMode::TILED) {
        tiled::compute_outflows<<<gridSize, blockSize, 0, mainStream>>>(o);
        tiled::mass_balance<<<gridSize, blockSize, 0, mainStream>>>(mb);
    } else if (mode == KernelMode::TILED_HALO) {
        tiledHalo::compute_outflows<<<gridSize, blockSize, 0, mainStream>>>(o);
        tiledHalo::mass_balance<<<gridSize, blockSize, 0, mainStream>>>(mb);
    } else if (mode == KernelMode::CFAMO) {
        cfamo::outFlows_balance<<<gridSize, blockSizeCfa, 0, mainStream>>>(ob);
    } else if (mode == KernelMode::CFAME) {
        cfame::outFlows_balance<<<gridSize, blockSizeCfa, 0, mainStream>>>(ob);
    }
    
    // 4. Second Copy (Sh, ST)
    fused_copy_kernel<<<copyGrid, copyBlock, 0, mainStream>>>(
        sciara->substates->Sh, sciara->substates->Sh_next,
        sciara->substates->ST, sciara->substates->ST_next,
        nullptr, nullptr,
        totalElements
    );
    
    // 5. Temperature and Solidification
    computeNewTemperatureAndSolidification<<<gridSize, blockSize, 0, mainStream>>>(ts);
    
    // 6. Final Copy (Sz, Sh, ST)
    fused_copy_kernel<<<copyGrid, copyBlock, 0, mainStream>>>(
        sciara->substates->Sz, sciara->substates->Sz_next,
        sciara->substates->Sh, sciara->substates->Sh_next,
        sciara->substates->ST, sciara->substates->ST_next,
        totalElements
    );
    
    cudaStreamEndCapture(mainStream, &graph);
    
    // Instantiate graph
    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
    cudaGraphDestroy(graph); // Non più necessario dopo instantiate
    
    std::cout << "Graph captured successfully!\n";
    
    // ============================================
    // MAIN SIMULATION LOOP CON GRAPH
    // ============================================
    
    total_current_lava = -1;
    bool should_continue = true;
    int batch_size = 100; // Lancia 100 iterazioni del graph prima di checkare
    
    std::cout << "Starting simulation with CUDA Graphs...\n";
    
    while (should_continue) {
        // Launch graph multiple times senza sincronizzazione
        int iterations_to_run = std::min(batch_size, 
                                         max_steps > 0 ? max_steps - sciara->simulation->step : batch_size);
        
        std::cout << "ewcc...\n";

        for (int i = 0; i < iterations_to_run; i++) {
            cudaGraphLaunch(graphExec, mainStream);
            
            std::cout << "dsddsd...\n";

            // Aggiorna stato HOST-side (no GPU sync necessaria!)
            *sciara->simulation->elapsed_time += sciara->parameters->Pclock;

            sciara->simulation->step++;
        }
        
        // Sync solo dopo il batch
        cudaStreamSynchronize(mainStream);
        
        // ============================================
        // CHECK CONDIZIONI DI USCITA (ogni batch)
        // ============================================
        
        std::cout << "cc...\n";

        // Check reduction ogni reduceInterval
        if (sciara->simulation->step % reduceInterval == 0 || 
            sciara->simulation->step % 1000 == 0) {
            total_current_lava = reduceOnGPU(sciara->substates->Sh, 
                                             sciara->domain->rows, 
                                             sciara->domain->cols);
        }
        std::cout << "dd...\n";

        
        // Print progress ogni 1000 step
        if (sciara->simulation->step % 1000 == 0) {
            std::cout << "=== Simulation Step " << sciara->simulation->step << " ===\n";
            printf("Elapsed time [s]: %lf\n", 
                   static_cast<double>(timer.getTimeMilliseconds()) / 1000.0);
            printf("Current lava [m]: %lf\n", total_current_lava);
        }
        
        // Valuta condizioni di uscita
        bool max_steps_reached = (max_steps > 0 && sciara->simulation->step >= max_steps);
        bool time_exceeded = (*sciara->simulation->elapsed_time > sciara->simulation->effusion_duration);
        bool lava_below_threshold = (total_current_lava != -1 && 
                                      total_current_lava <= thickness_threshold);
        
        should_continue = !max_steps_reached && 
                         (!time_exceeded || total_current_lava == -1 || total_current_lava > thickness_threshold);
        
        // Early exit se tutte le condizioni sono soddisfatte
        if (time_exceeded && lava_below_threshold && total_current_lava != -1) {
            should_continue = false;
        }
    }
    
    cudaDeviceSynchronize();
    
    std::cout << "Simulation completed at step " << sciara->simulation->step << "\n";
    printf("Final elapsed time [s]: %lf\n", 
           static_cast<double>(timer.getTimeMilliseconds()) / 1000.0);
    
    // Cleanup
    cudaGraphExecDestroy(graphExec);
    cudaStreamDestroy(mainStream);
    cudaFreeHost(h_current_lava_pinned);
    
    return 0;
}

// allo step 4686 la current lava inizia a variare da quella sequenziale
// allo step 63 c'è la prima solidificazione
// allo step ~~ 7900 non viene più emessa lava