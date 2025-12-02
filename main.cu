#include "../include/cuda/kernel_config.cuh"
#include "cuda_runtime.h"
#include "malloc.h"
#include <iostream>
#include <stdio.h>
#include "include/cuda/global_kernel.cuh"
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
#include "include/core/swapCA.h"
#include "include/cuda/cuda_check.cuh"
#include "include/model/TempSolidifParams.hpp"
using namespace std;

#include "include/core/sciara_fv2.hpp"


int main(int argc, char** argv)
{

    setvbuf(stdout, nullptr, _IONBF, 0);

    KernelMode mode = KernelMode::GLOBAL;

    Sciara* sciara;

    // cudaMallocManaged
    init(sciara);

    CUDA_CHECK(cudaDeviceSynchronize());


    // cuda kernel 
    dim3 blockSize(BLOCK_DIM_X, BLOCK_DIM_Y);
    dim3 gridSize(GRID_SIZE_X, GRID_SIZE_Y);

    // ARGS
    int max_steps = atoi(argv[MAX_STEPS_ID]);
    int reduceInterval = atoi(argv[REDUCE_INTERVL_ID]);
    double thickness_threshold = atof(argv[THICKNESS_THRESHOLD_ID]);
    loadConfiguration(argv[INPUT_PATH_ID], sciara);

    //   // Domain boundaries and neighborhood
    // int i_start = 0, i_end = sciara->domain->rows; // [i_start,i_end[: kernels application range along the rows
    // int j_start = 0, j_end = sciara->domain->cols; // [j_start,j_end[: kernels application range along the cols


    double total_current_lava = -1;
    simulationInitialize(sciara);

    util::Timer timer;

    printf("Thickness threshold [m]: %lf\n", thickness_threshold);


    while ((max_steps > 0 && sciara->simulation->step < max_steps) || (sciara->simulation->elapsed_time <= sciara->simulation->effusion_duration) || (total_current_lava == -1 || total_current_lava > thickness_threshold))
    {
        CUDA_CHECK(cudaDeviceSynchronize());

        sciara->simulation->elapsed_time += sciara->parameters->Pclock;
        sciara->simulation->step++;
        std::cout << "=== Simulation Step " << sciara->simulation->step << " ===\n";
        printf("Elapsed time [s]: %lf\n", static_cast<double>(timer.getTimeMilliseconds()) / 1000.0);
       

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

 

        fflush(stdout);
        fflush(stderr);

        emitLavaAllVents(lp, sciara->simulation->vent,
             sciara->simulation->elapsed_time, 
             sciara->simulation->total_emitted_lava);

        // for (int i = i_start; i < i_end; i++)
        //     for (int j = j_start; j < j_end; j++)
        //         emitLava(i, j,
        //                 sciara->domain->rows,
        //                 sciara->domain->cols,
        //                 sciara->simulation->vent,
        //                 sciara->simulation->elapsed_time,
        //                 sciara->parameters->Pclock,
        //                 sciara->simulation->emission_time,
        //                 sciara->simulation->total_emitted_lava,
        //                 sciara->parameters->Pac,
        //                 sciara->parameters->PTvent,
        //                 sciara->substates->Sh,
        //                 sciara->substates->Sh_next,
        //                 sciara->substates->ST_next);
    
        CUDA_CHECK(cudaDeviceSynchronize());

        memcpy(sciara->substates->Sh, sciara->substates->Sh_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);
        memcpy(sciara->substates->ST, sciara->substates->ST_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);

        CUDA_CHECK(cudaDeviceSynchronize());


        outFlowsParams *o;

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

        compute_outflows<<<gridSize, blockSize>>>(o);
        CUDA_CHECK(cudaPeekAtLastError());
        CUDA_CHECK(cudaFree(o));

        
        // for (int i = i_start; i < i_end; i++)
        //     for (int j = j_start; j < j_end; j++)
        //         computeOutflows_serial(i, j,
        //                         sciara->domain->rows,
        //                         sciara->domain->cols,
        //                         sciara->X->Xi,
        //                         sciara->X->Xj,
        //                         sciara->substates->Sz,
        //                         sciara->substates->Sh,
        //                         sciara->substates->ST,
        //                         sciara->substates->Mf,
        //                         sciara->parameters->Pc,
        //                         sciara->parameters->a,
        //                         sciara->parameters->b,
        //                         sciara->parameters->c,
        //                         sciara->parameters->d);

        CUDA_CHECK(cudaDeviceSynchronize());

        memcpy(sciara->substates->Sh, sciara->substates->Sh_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);
        memcpy(sciara->substates->ST, sciara->substates->ST_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);

        CUDA_CHECK(cudaDeviceSynchronize());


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

        mass_balance<<<gridSize, blockSize>>>(mb);
        CUDA_CHECK(cudaFree(mb));

        // for (int i = i_start; i < i_end; i++)
        //     for (int j = j_start; j < j_end; j++)
        //         massBalance_serial(i, j,
        //                     sciara->domain->rows,
        //                     sciara->domain->cols,
        //                     sciara->X->Xi,
        //                     sciara->X->Xj,
        //                     sciara->substates->Sh,
        //                     sciara->substates->Sh_next,
        //                     sciara->substates->ST,
        //                     sciara->substates->ST_next,
        //                     sciara->substates->Mf);

        CUDA_CHECK(cudaDeviceSynchronize());

        memcpy(sciara->substates->Sz, sciara->substates->Sz_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);
        memcpy(sciara->substates->Sh, sciara->substates->Sh_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);
        memcpy(sciara->substates->ST, sciara->substates->ST_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);

        CUDA_CHECK(cudaDeviceSynchronize());

        // for (int i = i_start; i < i_end; i++)
        //     for (int j = j_start; j < j_end; j++)
        //         computeNewTemperatureAndSolidification_serial(i, j,
        //                                             sciara->domain->rows,
        //                                             sciara->domain->cols,
        //                                             sciara->parameters->Pepsilon,
        //                                             sciara->parameters->Psigma,
        //                                             sciara->parameters->Pclock,
        //                                             sciara->parameters->Pcool,
        //                                             sciara->parameters->Prho,
        //                                             sciara->parameters->Pcv,
        //                                             sciara->parameters->Pac,
        //                                             sciara->parameters->PTsol,
        //                                             sciara->substates->Sz,
        //                                             sciara->substates->Sz_next,
        //                                             sciara->substates->Sh,
        //                                             sciara->substates->Sh_next,
        //                                             sciara->substates->ST,
        //                                             sciara->substates->ST_next,
        //                                             sciara->substates->Mf,
        //                                             sciara->substates->Mhs,
        //                                             sciara->substates->Mb);

   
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

        computeNewTemperatureAndSolidification<<<gridSize,blockSize>>>(ts);
        CUDA_CHECK(cudaPeekAtLastError());
        CUDA_CHECK(cudaFree(ts));

        CUDA_CHECK(cudaDeviceSynchronize());

        memcpy(sciara->substates->Sz, sciara->substates->Sz_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);
        memcpy(sciara->substates->Sh, sciara->substates->Sh_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);
        memcpy(sciara->substates->ST, sciara->substates->ST_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);

        CUDA_CHECK(cudaDeviceSynchronize());



        // Global reduction
        if (sciara->simulation->step % reduceInterval == 0)
            total_current_lava = reduceAdd(sciara->domain->rows, sciara->domain->cols, sciara->substates->Sh);

        printf("Emitted lava [m]: %lf\n", sciara->simulation->total_emitted_lava);
        printf("Current lava [m]: %lf\n", total_current_lava);
        // if(sciara->simulation->step > 300) return 1;

        CUDA_CHECK(cudaDeviceSynchronize());

    }
    double cl_time = static_cast<double>(timer.getTimeMilliseconds()) / 1000.0;
    printf("Step %d\n", sciara->simulation->step);
    printf("Elapsed time [s]: %lf\n", cl_time);
    printf("Emitted lava [m]: %lf\n", sciara->simulation->total_emitted_lava);
    printf("Current lava [m]: %lf\n", total_current_lava);

    printf("Saving output to %s...\n", argv[OUTPUT_PATH_ID]);
    saveConfiguration(argv[OUTPUT_PATH_ID], sciara);

    // printf("Releasing memory...\n");
    // finalize(sciara);

    return 0;
}
