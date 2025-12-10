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
 
        int tc = threadIdx.x;
        int tr = threadIdx.y;
 
        int c = d_params_const.cols;
        int r = d_params_const.rows;
 
        int i = blockIdx.y * TILE_Y + tr-1;
        int j = blockIdx.x * TILE_X + tc-1;
 
        __shared__ double f_shared[TILE_Y_HALO][TILE_X_HALO];
        __shared__ double t_shared[TILE_Y_HALO][TILE_X_HALO];
        
        f_shared[tr][tc] = 0.0;
        t_shared[tr][tc] = 0.0;

        __syncthreads();
        
        if (i < 0 or i >= r or j < 0 or j >= c)
            return;

        double initial_t = GET(ob->ST, c, i, j);
        double initial_h = GET(ob->Sh, c, i, j);
  
        bool has_lava = (initial_h > 0);
        double f_out_sum = 0.0;
        
        bool eliminated[MOORE_NEIGHBORS];
        double z[MOORE_NEIGHBORS];
        double h[MOORE_NEIGHBORS];
        double H[MOORE_NEIGHBORS];
        double theta[MOORE_NEIGHBORS];
        double sz0, sz, avg, rr, hc;
        int counter = 0 ;
    
        if (has_lava) {
            
           rr = pow(10, d_params_const._a + d_params_const._b * initial_t);
            hc = pow(10, d_params_const._c + d_params_const._d * initial_t);
            sz0 = GET(ob->Sz, c, i, j);
            
            h[0] = initial_h;  
            z[0] = sz0;        
            
            for (int k = 1; k < MOORE_NEIGHBORS; k++) { 
                int ni = i + d_params_const.Xi[k];
                int nj = j + d_params_const.Xj[k];
                if (ni >= 0 && ni < r && nj >= 0 && nj < c) {
                    double sz = GET(ob->Sz, c, ni, nj);
                    h[k] = GET(ob->Sh, c, ni, nj);
                    
                    if (k < VON_NEUMANN_NEIGHBORS) 
                        z[k] = sz;
                    else 
                        z[k] = sz0 - (sz0 - sz) / sqrt(2.0);
                } else {
                    h[k] = 0.0;
                    z[k] = sz0;
                }
            }
            
            H[0] = z[0];
            theta[0] = 0;
            eliminated[0] = false;
            
            for (int k = 1; k < MOORE_NEIGHBORS; k++) {
                if (z[0] + h[0] > z[k] + h[k]) { 
                    H[k] = z[k] + h[k];
                    theta[k] = atan(((z[0] + h[0]) - (z[k] + h[k])) / d_params_const.Pc);
                    eliminated[k] = false;
                } else {
                    eliminated[k] = true;
                }
            }
            
            bool loop;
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
                
                if (counter != 0) 
                    avg = avg / double(counter);
                
                for (int k = 0; k < MOORE_NEIGHBORS; k++) {
                    if (!eliminated[k] && avg <= H[k]) {
                        eliminated[k] = true;
                        loop = true;
                    }
                }
            } while (loop);
            
        } 
    
        for (int n = 1; n < MOORE_NEIGHBORS; n++) { 
            int ti_n = threadIdx.y + d_params_const.Xi[n];
            int tj_n = threadIdx.x + d_params_const.Xj[n];
            
            if (has_lava) {
                if (ti_n >= 0 && ti_n < blockDim.y && 
                    tj_n >= 0 && tj_n < blockDim.x) {
                    
                    if (!eliminated[n] && h[0] > hc * cos(theta[n])) {
                        double f_out = rr * (avg - H[n]);
                        f_out_sum += f_out;
                        
                        f_shared[ti_n][tj_n] += f_out;
                        t_shared[ti_n][tj_n] += f_out * initial_t;
                    }
                }
            }
            
            __syncthreads();
            
        }

        if(tr > 0 and tr < TILE_Y + 1 and tc > 0 and tc < TILE_X + 1) {
            
            double h_next = initial_h;
            double t_next = initial_h * initial_t;  
            double inFlow_sum = f_shared[tr][tc];
            
            h_next += (inFlow_sum - f_out_sum);
            t_next += (t_shared[tr][tc]) - (f_out_sum * initial_t);

            if (h_next > 0.0) {
                    t_next /= h_next;
                    SET(ob->ST_next, c, i, j, t_next);
                    SET(ob->Sh_next, c, i, j, h_next);
            }       
        } 
    }
}