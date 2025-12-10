#include "../../include/cuda/global_kernel.cuh"
#include "../../include/core/buffer.h"
#include "../../include/model/OutflowsBalanceParams.hpp"
#include "../../include/core/buffer.h"
#include "../../include/core/constants.h"
#include "../../include/cuda/kernel_config.cuh"
#include "../../include/model/ConstantParams.hpp"

#include <iostream>
using namespace std;

namespace cfame {

    __global__ void outFlows_balance( const OutflowsBalanceParams* __restrict__ ob) {

        int tc = threadIdx.x;
        int tr = threadIdx.y;

        int c = d_params_const.cols;
        int r = d_params_const.rows;

        int i = blockIdx.y * TILE_Y + tr-1;
        int j = blockIdx.x * TILE_X + tc-1;

        __shared__ double f_shared[NUMBER_OF_OUTFLOWS][TILE_Y_HALO][TILE_X_HALO];

        for(int n = 0; n < NUMBER_OF_OUTFLOWS; ++n) {
            f_shared[n][tr][tc] = 0.0;
        }
        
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
            bool loop;
            int counter;
            double sz0, sz, T, avg, rr, hc;

            T = GET(ob->ST, c, i, j);
            rr = pow(10, d_params_const._a + d_params_const._b * T);
            hc = pow(10, d_params_const._c + d_params_const._d * T);
            sz0 = GET(ob->Sz, c, i, j);

            for (int k = 0; k < MOORE_NEIGHBORS; k++) {
                int ni = i + d_params_const.Xi[k];
                int nj = j + d_params_const.Xj[k];
                if (ni >= 0 && ni < r && nj >= 0 && nj < c) {
                    sz = GET(ob->Sz, c, ni, nj);
                    h[k] = GET(ob->Sh, c, ni, nj);

                    if (k < VON_NEUMANN_NEIGHBORS) z[k] = sz;
                    else z[k] = sz0 - (sz0 - sz) / sqrt(2.0);
                }
                else {
                    z[k] = -1;
                    h[k] = -1;
                }
                w[k] = d_params_const.Pc;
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


            double f_out = 0.0;
            for (int k = 1; k < MOORE_NEIGHBORS; k++) {
                if (!eliminated[k] && h[0] > hc * cos(theta[k])) {
                    f_out = Pr[k] * (avg - H[k]);
                    f_shared[k-1][tr][tc] = f_out;
                }
                else {
                    f_shared[k-1][tr][tc] = 0.0;
                }
            }
        }

        __syncthreads();

        if(tr > 0 and tr < TILE_Y + 1 and  tc > 0 and tc < TILE_X + 1){

            const int inflowsIndices[NUMBER_OF_OUTFLOWS] = {3, 2, 1, 0, 6, 7, 4, 5};
            double inFlow;
            double outFlow;
            double neigh_t;

            double initial_h = GET(ob->Sh, c, i, j);
            double initial_t = GET(ob->ST, c, i, j);

            double h_next = initial_h;
            double t_next = initial_h * initial_t;
            for (int n = 1; n < MOORE_NEIGHBORS; ++n) {
                
                int ni = i + d_params_const.Xi[n];
                int nj = j + d_params_const.Xj[n];

                if (ni < 0 || nj < 0 || ni >= r || nj >= c) {
                    continue;
                }

                int trXi = tr + d_params_const.Xi[n];
                int tcXj = tc + d_params_const.Xj[n];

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

            if (h_next > 0.0) {
                t_next /= h_next;
                SET(ob->ST_next, c, i, j, t_next);
                SET(ob->Sh_next, c, i, j, h_next);
            }
        }
  
    }

}

