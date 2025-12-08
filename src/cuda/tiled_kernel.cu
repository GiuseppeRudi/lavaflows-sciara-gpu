#include "../../include/cuda/global_kernel.cuh"
#include "../../include/model/outFlowsParams.hpp"
#include "../../include/core/buffer.h"
#include "../../include/model/MassBalanceParams.hpp"
#include "../../include/model/TempSolidifParams.hpp"
#include "../../include/core/buffer.h"
#include "../../include/core/constants.h"
#include "../../include/cuda/kernel_config.cuh"
#include "../../include/model/ConstantParams.hpp"
#include <iostream>
using namespace std;

namespace tiled {

    // outflows passed to pointer because it's a big struct
    __global__ void compute_outflows( const outFlowsParams* __restrict__ p) {

        // local index 
        int tc = threadIdx.x;
        int tr = threadIdx.y;

        // rows and cols
        int c = d_params_const.cols;
        int r = d_params_const.rows;


        // central cell
        int i = blockIdx.y * TILE_Y + tr;
        int j = blockIdx.x * TILE_X + tc;

        __shared__ double SzTiled[TILE_Y][TILE_X];
        __shared__ double ShTiled[TILE_Y][TILE_X];


        // boundary conditions
        bool inDomain = (i < r && j < c);

        if (inDomain) {
            SzTiled[tr][tc] = GET(p->Sz, c, i, j);
            ShTiled[tr][tc] = GET(p->Sh, c, i, j);
        } 

        __syncthreads();

        if (!inDomain) return;
        if(ShTiled[tr][tc]<=0 ) return;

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

        
        // in this case there is no need to create a tiled shared matrix 
        T = GET(p->ST, c, i, j);
        rr = pow(10, d_params_const._a + d_params_const._b * T);
        hc = pow(10, d_params_const._c + d_params_const._d * T);

        sz0 = SzTiled[tr][tc];

        for (int k = 0; k < MOORE_NEIGHBORS; k++) {

            int ni = i + d_params_const.Xi[k];
            int nj = j + d_params_const.Xj[k];

            // checks if the indexs exist in the global matrix 
            if (ni >= 0 && ni < r && nj >= 0 && nj < c) {

                int ltr = tr + d_params_const.Xi[k]; // local rows 
                int ltc = tc + d_params_const.Xj[k]; // local cols

                bool neighborInTile = (ltr >= 0 && ltr < TILE_Y && ltc >= 0 && ltc < TILE_X);

                // check if the indexes are inside the tiled matrix 
                if(!neighborInTile){
                    
                    sz = GET(p->Sz, c, ni, nj);
                    h[k] = GET(p->Sh, c, ni, nj);
                }
                else {
                    sz = SzTiled[ltr][ltc];
                    h[k] = ShTiled[ltr][ltc];
                }

                if (k < VON_NEUMANN_NEIGHBORS) z[k] = sz;
                else z[k] = sz0 - (sz0 - sz) / sqrt(2.0);
            }

            w[k] = d_params_const.Pc;
            Pr[k] = rr;
        }


        H[0] = z[0];
        theta[0] = 0;
        eliminated[0] = false;

        for (int k = 1; k < MOORE_NEIGHBORS; k++) {
            if (z[0] + h[0] > z[k] + h[k]) {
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

        for (int k = 1; k < MOORE_NEIGHBORS; k++) {
            if (!eliminated[k] && h[0] > hc * cos(theta[k])) {
                BUF_SET(p->Mf, r, c, k - 1, i, j, Pr[k] * (avg - H[k]));
            } else BUF_SET(p->Mf, r, c, k - 1, i, j, 0.0);
        }
    }

    __global__ void mass_balance( const MassBalanceParams* __restrict__ mb) {

        // local index 
        int tc = threadIdx.x;
        int tr = threadIdx.y;

        // rows and cols
        int c = d_params_const.cols;
        int r = d_params_const.rows;

        // central cell
        int i = blockIdx.y * TILE_Y + tr;
        int j = blockIdx.x * TILE_X + tc;

        __shared__ double StTiled[TILE_Y][TILE_X];
        __shared__ double MfTiled[NUMBER_OF_OUTFLOWS][TILE_Y][TILE_X];


        bool inDomain = (i < r && j < c);

        if (inDomain) {
            StTiled[tr][tc] = GET(mb->ST, c, i, j);
            for (int k = 0; k < NUMBER_OF_OUTFLOWS; ++k) {
                MfTiled[k][tr][tc] = BUF_GET(mb->Mf, r, c, k, i, j);
            }
        } 
        __syncthreads();

        if (!inDomain) return;

        const int inflowsIndices[NUMBER_OF_OUTFLOWS] = {3, 2, 1, 0, 6, 7, 4, 5};
        double inFlow;
        double outFlow;
        double neigh_t;

        // there is not need to create a shared tiled matrix
        double initial_h = GET(mb->Sh, c, i, j);


        double initial_t = StTiled[tr][tc];
        double h_next = initial_h;
        double t_next = initial_h * initial_t;


        for (int n = 1; n < MOORE_NEIGHBORS; ++n) {
            int ni = i + d_params_const.Xi[n];
            int nj = j + d_params_const.Xj[n];

            // check if the indexes are inside the global matrix
            if (ni < 0 || nj < 0 || ni >= r || nj >= c) continue;

            int ltr = tr + d_params_const.Xi[n]; // local rows 
            int ltc = tc + d_params_const.Xj[n]; // local cols

            bool neighborInTile = (ltr >= 0 && ltr < TILE_Y && ltc >= 0 && ltc < TILE_X);


            if(!neighborInTile){
                neigh_t = GET(mb->ST, c, ni, nj);
                inFlow  = BUF_GET(mb->Mf, r, c, inflowsIndices[n - 1], ni, nj);
            } 
            else {
                neigh_t = StTiled[ltr][ltc];
                inFlow  = MfTiled[inflowsIndices[n-1]][ltr][ltc];
            }
            outFlow = MfTiled[n-1][tr][tc];


            h_next += inFlow - outFlow;
            t_next += (inFlow * neigh_t - outFlow * initial_t);
        }

        if (h_next > 0) {
            t_next /= h_next;
            SET(mb->ST_next, c, i, j, t_next);
            SET(mb->Sh_next, c, i, j, h_next);
        }
    }
}

