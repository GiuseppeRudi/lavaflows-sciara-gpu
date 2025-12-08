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
        
        if (i < 0 or i >= r or j < 0 or j >= c)
            return;

        double initial_t = GET(ob->ST, c, i, j);
        double initial_h = GET(ob->Sh, c, i, j);

        bool has_lava = (initial_h > 0);
        double f_out_sum = 0.0;
        
        // Variabili locali - inizializzate anche per thread senza lava
        bool eliminated[MOORE_NEIGHBORS];
        double z[MOORE_NEIGHBORS];
        double h[MOORE_NEIGHBORS];
        double H[MOORE_NEIGHBORS];
        double theta[MOORE_NEIGHBORS];
        double sz0, sz, avg, rr, hc;
        int counter = 0 ;
    
        if (has_lava) {
            // ===== CALCOLI SOLO PER THREAD CON LAVA =====
            
           rr = pow(10, d_params_const._a + d_params_const._b * initial_t);
            hc = pow(10, d_params_const._c + d_params_const._d * initial_t);
            sz0 = GET(ob->Sz, c, i, j);
            
            // ✅ INIZIALIZZA LA CELLA CENTRALE (k=0)
            h[0] = initial_h;  // ← AGGIUNGI QUESTO!
            z[0] = sz0;        // ← AGGIUNGI QUESTO!
            
            // Carica dati dei vicini (k = 1 a 7)
            for (int k = 1; k < MOORE_NEIGHBORS; k++) {  // ← Parti da k=1!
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
                    // ✅ AGGIUNGI QUESTO per vicini fuori griglia
                    h[k] = 0.0;
                    z[k] = sz0;  // o un valore molto alto per eliminarli
                }
            }
            
            // Inizializza H, theta, eliminated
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
            
        } // fine if (has_lava)
    
    
        // ===== LOOP SUI VICINI - TUTTI I THREAD DEVONO ENTRARE =====
        for (int n = 1; n < MOORE_NEIGHBORS; n++) {
            
            // Calcola indici del vicino nella shared memory
            int ti_n = threadIdx.y + d_params_const.Xi[n];
            int tj_n = threadIdx.x + d_params_const.Xj[n];
            
            // Solo i thread con lava calcolano i flussi
            if (has_lava) {
                // Verifica che il vicino sia dentro il blocco
                if (ti_n >= 0 && ti_n < blockDim.y && 
                    tj_n >= 0 && tj_n < blockDim.x) {
                    
                    // Verifica condizioni per il flusso
                    if (!eliminated[n] && h[0] > hc * cos(theta[n])) {
                        double f_out = rr * (avg - H[n]);
                        f_out_sum += f_out;
                        
                        // Scrivi in shared memory
                        f_shared[ti_n][tj_n] += f_out;
                        t_shared[ti_n][tj_n] += f_out * initial_t;
                    }
                }
            }
            
            // TUTTI i thread (con o senza lava) devono sincronizzarsi
            __syncthreads();
            
        }

        if (i == 114 && j == 72 && has_lava) {
        printf("Cell (114,72) - Debug iniziale:\n");
        printf("  initial_h = %f\n", initial_h);
        printf("  h[0] = %f, z[0] = %f\n", h[0], z[0]);
        printf("  avg = %f, counter = %d\n", avg, counter);
        for (int k = 1; k < MOORE_NEIGHBORS; k++) {
            printf("  k=%d: h[%d]=%f, z[%d]=%f, eliminated=%d\n",
                k, k, h[k], k, z[k], eliminated[k]);
        }
    }



        if(tr > 0 and tr < chunkDim.y + 1 and tc > 0 and tc < chunkDim.x + 1) {
            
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