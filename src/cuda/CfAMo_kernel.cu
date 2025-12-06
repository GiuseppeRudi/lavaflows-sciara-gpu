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
 
        // extern __shared__ uint8_t S[];
        // double* f_shared = (double*) S;
 
        __shared__ double f_shared[blockDim.y][blockDim.x];
        __shared__ double t_shared[blockDim.y][blockDim.x];
        
        f_shared[tr][tc] = 0.0;
        t_shared[tr][tc] = 0.0;
   
 
        //BUF_SET(f_shared,  BLOCK_DIM_Y,  BLOCK_DIM_X, n, tr, tc, 0.0);
       
        if (i < 0 or i >= r or j < 0 or j >= c)
            return;
        
        double f_out_sum = 0.0;
       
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
           
            // printf("  computeOutflows: h0=%f\n", GET(p->Sh, p->c, i, j));
 
            T = GET(ob->ST, c, i, j);
            rr = pow(10, d_params_const._a + d_params_const._b * T);
            hc = pow(10, d_params_const._c + d_params_const._d * T);
 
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
 
            // printf("  computeOutflows: avg=%f counter=%d\n", avg, counter);
 
            double f_out = 0.0;

            for (int n = 1; n < MOORE_NEIGHBORS; n++) {
                // Shifting local indexes
                int ti_n =  threadIdx.y + ob->Xi[n] ;
                int tj_n =  threadIdx.x + ob->Xj[n] ;
                double neigh_t = GET(ob->ST, c, ti_n, tj_n);
           
                if(!(ti_n < 0 or ti_n >= blockDim.y or tj_n < 0 or tj_n >= blockDim.x)){
                    if (!eliminated[n] && h[0] > hc * cos(theta[n])) {
                        f_out = Pr[n] * (avg - H[n]);
                        f_out_sum += f_out ;
                        f_shared[ti_n][tj_n] += f_out;
                        t_shared[ti_n][tj_n] += f_out * neigh_t;
                    }
                }
                __syncthreads();
            }
 
        }
 
                    // if(ti > 0 and ti < chunkDim.y + 1 and  tj > 0 and tj < chunkDim.x + 1){
                    //     double f_in_sum = GET(sh_next_shared, blockDim.x, ti, tj);
                    //     SET(Sh_next, c, i, j,GET(Sh_next, c, i, j) + f_in_sum - f_out_sum );
                    // }
 
        if(tr > 0 and tr < chunkDim.y + 1 and  tc > 0 and tc < chunkDim.x + 1) {
 
            double inFlow;
            double outFlow;
 
            double initial_h = GET(ob->Sh, c, i, j);
            double initial_t = GET(ob->ST, c, i, j);
 
            double h_next = initial_h;
            double t_next = initial_h * initial_t;
 
            // inFlow  = BUF_GET(f_shared, BLOCK_DIM_Y, BLOCK_DIM_X, inflowsIndices[n - 1], trXi, tcXj);
            // outFlow = BUF_GET(f_shared, BLOCK_DIM_Y, BLOCK_DIM_X, n - 1, tr, tc);
            inFlow = f_shared[tr][tc];
 
            // printf("Cell (%d,%d): neigh_t=%.4f, inFlow=%.4f, outFlow=%.4f, n=%d\n", i, j, neigh_t, inFlow, outFlow, n);
 
            h_next += inFlow - f_out_sum;
            t_next += (t_shared[tr][tc] - f_out_sum * initial_t);
       
 
            //if((i==114 && j==71) || (i==114 && j==77)) printf("Cell (%d,%d): h_next=%.4f, t_next=%.4f \n", i, j, h_next, t_next);
 
            if (h_next > 0.0) {
                t_next /= h_next;
                SET(ob->ST_next, c, i, j, t_next);
                SET(ob->Sh_next, c, i, j, h_next);
            }
        }
 
    }
}