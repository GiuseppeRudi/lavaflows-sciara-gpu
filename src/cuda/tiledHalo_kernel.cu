#include "../../include/cuda/global_kernel.cuh"
#include "../../include/model/outFlowsParams.hpp"
#include "../../include/core/buffer.h"
#include "../../include/model/MassBalanceParams.hpp"
#include "../../include/model/TempSolidifParams.hpp"
#include "../../include/core/buffer.h"
#include "../../include/core/constants.h"
#include "../../include/cuda/kernel_config.cuh"
#include <iostream>
using namespace std;

namespace tiledHalo {

    // outflows passed to pointer because it's a big struct
    __global__ void compute_outflows( const outFlowsParams* __restrict__ p) {

        // local index 
        int tc = threadIdx.x;
        int tr = threadIdx.y;

        // rows and cols
        int c = p->c;
        int r = p->r;


        // central cell
        int i = blockIdx.y * TILE_Y + tr;
        int j = blockIdx.x * TILE_X + tc;

        __shared__ double SzTiled[TILE_Y_HALO][TILE_X_HALO];
        __shared__ double ShTiled[TILE_Y_HALO][TILE_X_HALO];


        // boundary conditions
        bool inDomain = (i < r && j < c);


        
        if (inDomain) {

            // copy the corresponding cell from the global matrix
            SzTiled[tr+HALO][tc+HALO] = GET(p->Sz, c, i, j);
            ShTiled[tr+HALO][tc+HALO] = GET(p->Sh, c, i, j);


            // if the thread is a boundary cell so copy the halo cells

            // TOP HALO
            if(tr==0 && i>0) { SzTiled[0][tc+HALO] = GET(p->Sz, c, i-1, j);
                               ShTiled[0][tc+HALO] = GET(p->Sh, c, i-1, j);}
    
            // BOTTOM HALO
            if(tr==TILE_Y-1 && i<r-1) { SzTiled[tr+(HALO*2)][tc+HALO] = GET(p->Sz, c, i+1, j);  
                                      ShTiled[tr+(HALO*2)][tc+HALO] = GET(p->Sh, c, i+1, j);}

            // LEFT  HALO
            if(tc==0 && j>0) { SzTiled[tr+HALO][0] = GET(p->Sz, c, i, j-1); 
                               ShTiled[tr+HALO][0] = GET(p->Sh, c, i, j-1); }

            // RIGHT HALO
            if(tc==TILE_X-1 && j<c-1) { SzTiled[tr+HALO][tc+(HALO*2)] = GET(p->Sz, c, i, j+1); 
                                      ShTiled[tr+HALO][tc+(HALO*2)] = GET(p->Sh, c, i, j+1);  }


            // DIAGONAL 

            // TOP-LEFT
            if(tr==0 && i>0 && tc==0 && j>0) { SzTiled[0][0] = GET(p->Sz, c, i-1, j-1); 
                                               ShTiled[0][0] = GET(p->Sh, c, i-1, j-1); }

            // BOTTOM-LEFT
            if(tr==TILE_Y-1 && i<r-1 && tc==0 && j>0) { SzTiled[tr+(HALO*2)][0] = GET(p->Sz, c, i+1, j-1); 
                                                      ShTiled[tr+(HALO*2)][0] = GET(p->Sh, c, i+1, j-1); }
            // TOP-RIGHT
            if(tr==0 && i>0 && tc==TILE_X-1 && j<c-1) { SzTiled[0][tc+(HALO*2)] = GET(p->Sz, c, i-1, j+1); 
                                                      ShTiled[0][tc+(HALO*2)] = GET(p->Sh, c, i-1, j+1); }
            // BOTTOM-RIGHT
            if(tr==TILE_Y-1 && i<r-1 && tc==TILE_X-1 && j<c-1) { SzTiled[tr+(HALO*2)][tc+(HALO*2)] = GET(p->Sz, c, i+1, j+1); 
                                                                 ShTiled[tr+(HALO*2)][tc+(HALO*2)] = GET(p->Sh, c, i+1, j+1); }
        } 

        
        __syncthreads();

        if (!inDomain) return;
        if (ShTiled[tr+HALO][tc+HALO] <= 0.0) return;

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

        
        // in this case there is no need to create a tiled shared matrix 
        T = GET(p->ST, p->c, i, j);
        rr = pow(10, p->_a + p->_b * T);
        hc = pow(10, p->_c + p->_d * T);

        sz0 = SzTiled[tr+HALO][tc+HALO];

        for (int k = 0; k < MOORE_NEIGHBORS; k++) {

            int ni = i + p->Xi[k];
            int nj = j + p->Xj[k];

            // checks if the indexs exist in the global matrix 
            if (ni >= 0 && ni < r && nj >= 0 && nj < c) {

                int ltr = tr+HALO + p->Xi[k]; // local rows 
                int ltc = tc+HALO + p->Xj[k]; // local cols
            
                sz = SzTiled[ltr][ltc];
                h[k] = ShTiled[ltr][ltc];
                

                if (k < VON_NEUMANN_NEIGHBORS) z[k] = sz;
                else z[k] = sz0 - (sz0 - sz) / sqrt(2.0);
            }

            w[k] = p->Pc;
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
        int c = mb->cols;
        int r = mb->rows;

        // central cell
        int i = blockIdx.y * TILE_Y + tr;
        int j = blockIdx.x * TILE_X + tc;

        __shared__ double StTiled[TILE_Y_HALO][TILE_X_HALO];
        __shared__ double MfTiled[NUMBER_OF_OUTFLOWS][TILE_Y_HALO][TILE_X_HALO];


        bool inDomain = (i < r && j < c);

        if (inDomain) {
            StTiled[tr+HALO][tc+HALO] = GET(mb->ST, c, i, j);
            for (int k = 0; k < NUMBER_OF_OUTFLOWS; ++k) {
                MfTiled[k][tr+HALO][tc+HALO] = BUF_GET(mb->Mf, r, c, k, i, j);
            }

            if(tr==0 && i>0) {
                StTiled[0][tc+HALO] = GET(mb->ST, c, i-1, j);
                for (int k = 0; k < NUMBER_OF_OUTFLOWS; ++k) {
                    MfTiled[k][0][tc+HALO] = BUF_GET(mb->Mf, r, c, k, i-1, j);
                }
            }
    
            // BOTTOM HALO
            if(tr==TILE_Y-1 && i<r-1) {
                StTiled[tr+(HALO*2)][tc+HALO] = GET(mb->ST, c, i+1, j);
                for (int k = 0; k < NUMBER_OF_OUTFLOWS; ++k) {
                    MfTiled[k][tr+(HALO*2)][tc+HALO] = BUF_GET(mb->Mf, r, c, k, i+1, j);
                }
            }

            // LEFT  HALO
            if(tc==0 && j>0) {
                StTiled[tr+HALO][0] = GET(mb->ST, c, i, j-1);
                for (int k = 0; k < NUMBER_OF_OUTFLOWS; ++k) {
                    MfTiled[k][tr+HALO][0] = BUF_GET(mb->Mf, r, c, k, i, j-1);
                }
            }

            // RIGHT HALO
            if(tc==TILE_X-1 && j<c-1) {
                StTiled[tr+HALO][tc+(HALO*2)] = GET(mb->ST, c, i, j+1);
                for (int k = 0; k < NUMBER_OF_OUTFLOWS; ++k) {
                    MfTiled[k][tr+HALO][tc+(HALO*2)] = BUF_GET(mb->Mf, r, c, k, i, j+1);
                }
            }

            // DIAGONAL 

            // TOP-LEFT
            if(tr==0 && i>0 && tc==0 && j>0) {
                StTiled[0][0] = GET(mb->ST, c, i-1, j-1);
                for (int k = 0; k < NUMBER_OF_OUTFLOWS; ++k) {
                    MfTiled[k][0][0] = BUF_GET(mb->Mf, r, c, k, i-1, j-1);
                }
            }

            // BOTTOM-LEFT
            if(tr==TILE_Y-1 && i<r-1 && tc==0 && j>0) {
                StTiled[tr+(HALO*2)][0] = GET(mb->ST, c, i+1, j-1);
                for (int k = 0; k < NUMBER_OF_OUTFLOWS; ++k) {
                    MfTiled[k][tr+(HALO*2)][0] = BUF_GET(mb->Mf, r, c, k, i+1, j-1);
                }
            }
            // TOP-RIGHT
            if(tr==0 && i>0 && tc==TILE_X-1 && j<c-1) {
                StTiled[0][tc+(HALO*2)] = GET(mb->ST, c, i-1, j+1);
                for (int k = 0; k < NUMBER_OF_OUTFLOWS; ++k) {
                    MfTiled[k][0][tc+(HALO*2)] = BUF_GET(mb->Mf, r, c, k, i-1, j+1);
                }
            }

            // BOTTOM-RIGHT
            if(tr==TILE_Y-1 && i<r-1 && tc==TILE_X-1 && j<c-1) {
                StTiled[tr+(HALO*2)][tc+(HALO*2)] = GET(mb->ST, c, i+1, j+1);
                for (int k = 0; k < NUMBER_OF_OUTFLOWS; ++k) {
                    MfTiled[k][tr+(HALO*2)][tc+(HALO*2)] = BUF_GET(mb->Mf, r, c, k, i+1, j+1);
                }
            }
        } 
        
        __syncthreads();

        if (!inDomain) return;

        const int inflowsIndices[NUMBER_OF_OUTFLOWS] = {3, 2, 1, 0, 6, 7, 4, 5};
        double inFlow;
        double outFlow;
        double neigh_t;

        // there is not need to create a shared tiled matrix
        double initial_h = GET(mb->Sh, mb->cols, i, j);

        double initial_t = StTiled[tr+HALO][tc+HALO];
        double h_next = initial_h;
        double t_next = initial_h * initial_t;


        for (int n = 1; n < MOORE_NEIGHBORS; ++n) {
            int ni = i + mb->Xi[n];
            int nj = j + mb->Xj[n];

            // check if the indexes are inside the global matrix
            if (ni < 0 || nj < 0 || ni >= mb->rows || nj >= mb->cols) continue;

            int ltr = tr + HALO + mb->Xi[n]; // local rows 
            int ltc = tc + HALO + mb->Xj[n]; // local cols

            neigh_t = StTiled[ltr][ltc];
            inFlow  = MfTiled[inflowsIndices[n-1]][ltr][ltc];
            outFlow = MfTiled[n-1][tr+HALO][tc+HALO];


            h_next += inFlow - outFlow;
            t_next += (inFlow * neigh_t - outFlow * initial_t);
        }

        if (h_next > 0) {
            t_next /= h_next;
            SET(mb->ST_next, mb->cols, i, j, t_next);
            SET(mb->Sh_next, mb->cols, i, j, h_next);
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

