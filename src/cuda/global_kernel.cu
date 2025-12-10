#include "../../include/cuda/global_kernel.cuh"
#include "../../include/model/outFlowsParams.hpp"
#include "../../include/core/buffer.h"
#include "../../include/model/MassBalanceParams.hpp"
#include "../../include/model/TempSolidifParams.hpp"
#include "../../include/model/ConstantParams.hpp"

#include "../../include/core/buffer.h"
#include "../../include/core/constants.h"
#include <iostream>
using namespace std;

namespace global {

    __global__ void compute_outflows( const outFlowsParams* p) {

        int i = blockIdx.y * blockDim.y + threadIdx.y;
        int j = blockIdx.x * blockDim.x + threadIdx.x;

        int c = d_params_const.cols;
        int r = d_params_const.rows;

        if(i < r && j < c) {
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

            if (GET(p->Sh, c, i, j) <= 0) return;
            
            T = GET(p->ST, c, i, j);
            rr = pow(10, d_params_const._a + d_params_const._b * T);
            hc = pow(10, d_params_const._c + d_params_const._d * T);
            sz0 = GET(p->Sz, c, i, j);

            for (int k = 0; k < MOORE_NEIGHBORS; k++) {
                int ni = (int)i + d_params_const.Xi[k];
                int nj = (int)j + d_params_const.Xj[k];
                if (ni >= 0 && ni < (int)r && nj >= 0 && nj < (int)c) {
                    sz = GET(p->Sz, c, ni, nj);
                    h[k] = GET(p->Sh, c, ni, nj);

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

    }

    __global__ void mass_balance( const MassBalanceParams* mb) {
        int  i = blockIdx.y * blockDim.y + threadIdx.y;
        int j = blockIdx.x * blockDim.x + threadIdx.x;

        int c = d_params_const.cols;
        int r = d_params_const.rows;

        if (i >= r || j >= c) return;

        const int inflowsIndices[NUMBER_OF_OUTFLOWS] = {3, 2, 1, 0, 6, 7, 4, 5};
        double inFlow;
        double outFlow;
        double neigh_t;

        double initial_h = GET(mb->Sh, c, i, j);
        double initial_t = GET(mb->ST, c, i, j);
        double h_next = initial_h;
        double t_next = initial_h * initial_t;

        for (int n = 1; n < MOORE_NEIGHBORS; ++n) {
            int ni = i + d_params_const.Xi[n];
            int nj = j + d_params_const.Xj[n];

            if (ni < 0 || nj < 0 || ni >= r || nj >= c)  continue;


            neigh_t = GET(mb->ST, c, ni, nj);

            inFlow  = BUF_GET(mb->Mf, r, c, inflowsIndices[n - 1], ni, nj);
            outFlow = BUF_GET(mb->Mf, r, c, n - 1, i, j);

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

