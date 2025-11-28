//
// Created by giu20 on 15/11/2025.
//

#include "../../include/core/constants.h"
#include "../../include/cuda/global_kernel.cuh"
#include "../../include/model/outFlowsParams.hpp"
#include "../../include/core/buffer.h"


// outflows passed to pointer because it's a big struct
__global__
void computeOutflows( const outFlowsParams* p)
{
  

    // central cell
    unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;

    // rows and cols
    unsigned int c = p->c;
    unsigned int r = p->r;
      
    
    // boundary conditions
    if(i < p->r && j < p->c)
    {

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


        if (GET(p->Sh, p->c, i, j) <= 0)
            return;

        T = GET(p->ST, p->c, i, j);
        rr = pow(10, p->_a + p->_b * T);
        hc = pow(10, p->_c + p->_d * T);

        sz0 = GET(p->Sz, c, i, j);

        for (int k = 1; k < MOORE_NEIGHBORS; k++)
        {
            if (0 <= i + p-> Xi[k] < r && 0<= j + p->Xj[k] <c)
            {
                sz = GET(p->Sz, c, i + p->Xi[k], j + p->Xj[k]);
                h[k] = GET(p->Sh, c, i + p->Xi[k], j + p->Xj[k]);


                if (k < VON_NEUMANN_NEIGHBORS)
                    z[k] = sz;
                else
                    z[k] = sz0 - (sz0 - sz) / sqrt(2.0);
            }
            else
            {
                // set sz = -1 for the boundary neighbors
                sz = -1;
                z[k] = sz;
                h[k] = -1;
            }

            w[k] = p->Pc;
            Pr[k] = rr;
        }

        H[0] = z[0];
        theta[0] = 0;
        eliminated[0] = false;

        for (int k = 1; k < MOORE_NEIGHBORS; k++){
            if (z[0] + h[0] > z[k] + h[k] && z[k]!=-1 && h[k]!=-1)
            {
            H[k] = z[k] + h[k];
            theta[k] = atan(((z[0] + h[0]) - (z[k] + h[k])) / w[k]);
            eliminated[k] = false;
            }
            else
            {
            // H[k] = 0;
            // theta[k] = 0;
            eliminated[k] = true;
            }
        }

        do
        {
            loop = false;
            avg = h[0];
            counter = 0;

            for (int k = 0; k < MOORE_NEIGHBORS; k++){
                if (!eliminated[k])
                {
                    avg += H[k];
                    counter++;
                }
            }

            if (counter != 0){
                avg = avg / double(counter);
                for (int k = 0; k < MOORE_NEIGHBORS; k++){
                    if (!eliminated[k] && avg <= H[k])
                    {
                        eliminated[k] = true;
                        loop = true;
                    }
                }
            }

        } while (loop);

        for (int k = 1; k < MOORE_NEIGHBORS; k++){
            if (!eliminated[k] && h[0] > hc * cos(theta[k]))
            BUF_SET(p->Mf, r, c, k - 1, i, j, Pr[k] * (avg - H[k]));
            else
            BUF_SET(p->Mf, r, c, k - 1, i, j, 0.0);
        }
    }

}
