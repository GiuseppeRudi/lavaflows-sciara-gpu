#include "../../include/cuda/global_kernel.cuh"
#include "../../include/core/buffer.h"
#include "../../include/model/OutflowsBalanceParams.hpp"
#include "../../include/core/buffer.h"
#include "../../include/core/constants.h"
#include "../../include/cuda/kernel_config.cuh"

#include <iostream>
using namespace std;

namespace cfame {
    __global__ void outFlows_balance( const OutflowsBalanceParams* __restrict__ ob) {

        dim3 chunkDim(blockDim.x-2, blockDim.y-2,1);

        // local index 
        int tc = threadIdx.x;
        int tr = threadIdx.y;

        // rows and cols
        int c = ob->c;
        int r = ob->r;

        // central cell
        int i = blockIdx.y * chunkDim.y + tr-1;
        int j = blockIdx.x * chunkDim.x + tc-1;

        // extern __shared__ uint8_t S[];
        // double* f_shared = (double*) S;

        __shared__ double f_shared[NUMBER_OF_OUTFLOWS][TILE_Y_HALO][TILE_X_HALO];

        for(int n = 0; n < NUMBER_OF_OUTFLOWS; ++n) {
            f_shared[n][tr][tc] = 0.0;
        }

            //BUF_SET(f_shared,  BLOCK_DIM_Y,  BLOCK_DIM_X, n, tr, tc, 0.0);
        
        if (i < 0 or i >= r or j < 0 or j >= c)
            return;
        
        if (GET(ob->Sh, c, i, j) > 0) {
            bool eliminated[MOORE_NEIGHBORS];
            double z[MOORE_NEIGHBORS];
            double h[MOORE_NEIGHBORS];
            double H[MOORE_NEIGHBORS];
            double theta[MOORE_NEIGHBORS];
            double w[MOORE_NEIGHBORS];
            double Pr[MOORE_NEIGHBORS];
            double f[MOORE_NEIGHBORS];
            bool loop;
            int counter;
            double sz0, sz, T, avg, rr, hc;
            
            // printf("  computeOutflows: h0=%f\n", GET(p->Sh, p->c, i, j));

            T = GET(ob->ST, c, i, j);
            rr = pow(10, ob->_a + ob->_b * T);
            hc = pow(10, ob->_c + ob->_d * T);

            // printf("computeOutflows: Cell (%d,%d) T=%f rr=%f hc=%f sz0=%f\n", i, j, T, rr, hc, sz0);

            sz0 = GET(ob->Sz, c, i, j);

            for (int k = 0; k < MOORE_NEIGHBORS; k++) {
                int ni = i + ob->Xi[k];
                int nj = j + ob->Xj[k];
                if (ni >= 0 && ni < r && nj >= 0 && nj < c) {
                    sz = GET(ob->Sz, c, ni, nj);
                    h[k] = GET(ob->Sh, c, ni, nj);

                    if (k < VON_NEUMANN_NEIGHBORS) z[k] = sz;
                    else z[k] = sz0 - (sz0 - sz) / sqrt(2.0);
                }
                // else {
                //     sz = -1;
                //     z[k] = sz;
                //     h[k] = -1;
                // }

                w[k] = ob->Pc;
                Pr[k] = rr;
            }

            H[0] = z[0];
            theta[0] = 0;
            eliminated[0] = false;

            for (int k = 1; k < MOORE_NEIGHBORS; k++) {
                if (z[0] + h[0] > z[k] + h[k]) { //  && z[k]!=-1 && h[k]!=-1
                    H[k] = z[k] + h[k];
                    theta[k] = atan(((z[0] + h[0]) - (z[k] + h[k])) / w[k]);
                    eliminated[k] = false;
                }
                else eliminated[k] = true;
            }

            do {
                loop = false;
                avg = h[0];
                counter = 0;

                for (int k = 0; k < MOORE_NEIGHBORS; k++) {
                    if (!eliminated[k]) {
                        avg += H[k];
                        counter++;
                    }
                }

                if (counter != 0) avg = avg / double(counter);

                for (int k = 0; k < MOORE_NEIGHBORS; k++){
                    if (!eliminated[k] && avg <= H[k]) {
                        eliminated[k] = true;
                        loop = true;
                    }
                }

            } while (loop);

            // printf("  computeOutflows: avg=%f counter=%d\n", avg, counter);

            double f_out = 0.0;
            for (int k = 1; k < MOORE_NEIGHBORS; k++) {
                if (!eliminated[k] && h[0] > hc * cos(theta[k])) {
                    f_out = Pr[k] * (avg - H[k]);
                    // f_shared[k-1][tr][tc] = f_out;

                    // double sh_next = f_shared[k-1][tr][tc];
                    f_shared[k-1][tr][tc] = f_out;
                    // double sh_next_shared_prev = BUF_GET(sh_next_shared, blockDim.y, blockDim.x, k - 1, tr, tc);
                    // BUF_SET(sh_next_shared, blockDim.y, blockDim.x, k - 1, tr, tc, sh_next_shared_prev + f_out);

                }
                else {
                    f_shared[k-1][tr][tc] = 0.0;
                }
            }
        }

        __syncthreads();




    if(tr > 0 and tr < chunkDim.y + 1 and  tc > 0 and tc < chunkDim.x + 1){

        const int inflowsIndices[NUMBER_OF_OUTFLOWS] = {3, 2, 1, 0, 6, 7, 4, 5};
        double inFlow;
        double outFlow;
        double neigh_t;

        double initial_h = GET(ob->Sh, c, i, j);
        double initial_t = GET(ob->ST, c, i, j);

        double h_next = initial_h;
        double t_next = initial_h * initial_t;
        for (int n = 1; n < MOORE_NEIGHBORS; ++n) {
            int ni = i + ob->Xi[n];
            int nj = j + ob->Xj[n];

            if (ni < 0 || nj < 0 || ni >= r || nj >= c) {
                continue;
            }

            int trXi = tr + ob->Xi[n];
            int tcXj = tc + ob->Xj[n];

            if (trXi < 0 || tcXj < 0 || trXi >= BLOCK_DIM_Y+2 || tcXj >= BLOCK_DIM_X+2) {
                continue;
            }
            
            neigh_t = GET(ob->ST, c, ni, nj);

            // inFlow  = BUF_GET(f_shared, BLOCK_DIM_Y, BLOCK_DIM_X, inflowsIndices[n - 1], trXi, tcXj);
            // outFlow = BUF_GET(f_shared, BLOCK_DIM_Y, BLOCK_DIM_X, n - 1, tr, tc);
            inFlow = f_shared[inflowsIndices[n - 1]][trXi][tcXj];
            outFlow = f_shared[n-1][tr][tc];

            // printf("Cell (%d,%d): neigh_t=%.4f, inFlow=%.4f, outFlow=%.4f, n=%d\n", i, j, neigh_t, inFlow, outFlow, n);

            h_next += inFlow - outFlow;
            t_next += (inFlow * neigh_t - outFlow * initial_t);
        }

        //if((i==114 && j==71) || (i==114 && j==77)) printf("Cell (%d,%d): h_next=%.4f, t_next=%.4f \n", i, j, h_next, t_next);

        if (h_next > 0.0) {
            t_next /= h_next;
            SET(ob->ST_next, c, i, j, t_next);
            SET(ob->Sh_next, c, i, j, h_next);
        }
    }
  
}


    __global__
    void computeNewTemperatureAndSolidification(const TempSolidifParams* __restrict__ ts) {
        int i = blockIdx.y * blockDim.y + threadIdx.y;
        int j = blockIdx.x * blockDim.x + threadIdx.x;

        if (i >= ts->rows || j >= ts->cols) return;

        double nT, aus;
        double z = GET(ts->Sz, ts->cols, i, j);
        double h = GET(ts->Sh, ts->cols, i, j);
        double T = GET(ts->ST, ts->cols, i, j);
        if (h > 0 && GET(ts->Mb, ts->cols, i, j) == false) {
            // aus = 1.0 + (3 * T * T * T * ts->Pepsilon * ts->Psigma * ts->Pclock * ts->Pcool) / (ts->Prho * ts->Pcv * h * ts->Pac);
            aus = 1.0 + (3 * pow(T, 3.0) * ts->Pepsilon * ts->Psigma * ts->Pclock * ts->Pcool) / (ts->Prho * ts->Pcv * h * ts->Pac);
            // nT = T / cbrt(aus);
            nT = T / pow(aus, 1.0 / 3.0);

            // printf("Cell (%d,%d): T=%.4f, h=%.4f, aus=%.4f, nT=%.4f, PTsol=%.4f\n", i,  j, T, h, aus, nT, ts->PTsol);

            // no solidification
            if (nT > ts->PTsol) SET(ts->ST_next, ts->cols, i, j, nT);
            else { // solidification 
                SET(ts->Sz_next, ts->cols, i, j, z + h);
                SET(ts->Sh_next, ts->cols, i, j, 0.0);
                SET(ts->ST_next, ts->cols, i, j, ts->PTsol);
                SET(ts->Mhs, ts->cols, i, j, GET(ts->Mhs, ts->cols, i, j) + h);
            }
        }
    }


}

