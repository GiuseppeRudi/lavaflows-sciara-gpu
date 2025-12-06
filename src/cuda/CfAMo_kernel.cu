#include "../../include/cuda/global_kernel.cuh"
#include "../../include/core/buffer.h"
#include "../../include/core/constants.h"
#include "../../include/cuda/kernel_config.cuh"
#include "../../include/model/ConstantParams.hpp"
#include "../../include/model/OutflowsBalanceParams.hpp"
 
#include <iostream>
using namespace std;
 
 
namespace cfamo {
    __global__ void outFlows_balance( const OutflowsBalanceParams* __restrict__ ob) {
 
        dim3 chunkDim(blockDim.x-2, blockDim.y-2,1);
 
        // local index
        int tc = threadIdx.x;
        int tr = threadIdx.y;
 
        // rows and cols
        int c = d_params_const.cols;
        int r = d_params_const.rows;
 
        // central cell
        int i = blockIdx.y * chunkDim.y + tr-1;
        int j = blockIdx.x * chunkDim.x + tc-1;
 
        __shared__ double f_shared[TILE_Y_HALO][TILE_X_HALO];
        __shared__ double t_shared[TILE_Y_HALO][TILE_X_HALO];
        
        f_shared[tr][tc] = 0.0;
        t_shared[tr][tc] = 0.0;

        __syncthreads();


        double f_out_sum = 0.0;
   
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
                int ni = i + ob->Xi[k];
                int nj = j + ob->Xj[k];
                if (ni >= 0 && ni < r && nj >= 0 && nj < c) {
                    sz = GET(ob->Sz, c, ni, nj);
                    h[k] = GET(ob->Sh, c, ni, nj);
                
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
                if (z[0] + h[0] > z[k] + h[k]) { //  && z[k]!=-1 && h[k]!=-1
                    H[k] = z[k] + h[k];
                    theta[k] = atan(((z[0] + h[0]) - (z[k] + h[k])) / w[k]);
                    eliminated[k] = false;
                }
                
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
            double t = GET(ob->ST, c, i, j);

            for (int n = 1; n < MOORE_NEIGHBORS; n++) {

                int ti_n =  threadIdx.y + ob->Xi[n] ;
                int tj_n =  threadIdx.x + ob->Xj[n] ;
           
                if(!(ti_n < 0 or ti_n >= blockDim.y or tj_n < 0 or tj_n >= blockDim.x)){
                    if (!eliminated[n] && h[0] > hc * cos(theta[n])) {
                        f_out = Pr[n] * (avg - H[n]);
                        //printf("Cell (%d,%d) to Cell (%d,%d): f_out = %f\n", 114, 71, i + ob->Xi[n], j + ob->Xj[n], f_out);
                        f_out_sum += f_out ;
                        //printf("outflow from cell (%d,%d): f_out_sum = %f\n", 114, 71, f_out_sum);
                        f_shared[ti_n][tj_n] += f_out;
                        t_shared[ti_n][tj_n] += f_out * t;
                    }
                }
                __syncthreads();
            }
 
        }


        //if(i == 114 and j == 71)
        //printf("outflow from cell (%d,%d): f_out_sum = %f\n", 114, 71, f_out_sum);

        double initial_h = GET(ob->Sh, c, i, j);
        double initial_t = GET(ob->ST, c, i, j);

        double h_next = initial_h;
        double t_next = initial_h * initial_t;            
        if(tr > 0 and tr < chunkDim.y + 1 and  tc > 0 and tc < chunkDim.x + 1) {
 
            double inFlow_sum = f_shared[tr][tc];
            if(i == 114 and j == 71)
                //printf("outflow from cell (%d,%d): f_out_sum = %f\n", 114, 71, f_out_sum);
            h_next +=  (inFlow_sum - f_out_sum);
            t_next += (t_shared[tr][tc]) - f_out_sum * initial_t;
       
        }

        if (h_next > 0.0) {
            t_next /= h_next;
            SET(ob->ST_next, c, i, j, t_next);
            SET(ob->Sh_next, c, i, j, h_next);
        }
    }
}