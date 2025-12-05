
#include "../../include/cuda/tempSolidi_kernel.cuh"
#include "../../include/core/buffer.h"
#include "../../include/model/TempSolidifParams.hpp"
#include "../../include/model/ConstantParams.hpp"
#include "../../include/core/constants.h"

   __global__
    void computeNewTemperatureAndSolidification(const TempSolidifParams* ts) {
        int i = blockIdx.y * blockDim.y + threadIdx.y;
        int j = blockIdx.x * blockDim.x + threadIdx.x;

        int r = d_params_const.rows;
        int c = d_params_const.cols;

        if (i >= r || j >= c) return;

        double nT, aus;
        double z = GET(ts->Sz, c, i, j);
        double h = GET(ts->Sh, c, i, j);
        double T = GET(ts->ST, c, i, j);
        if (h > 0 && GET(ts->Mb, c, i, j) == false) {
            // aus = 1.0 + (3 * T * T * T * ts->Pepsilon * ts->Psigma * ts->Pclock * ts->Pcool) / (ts->Prho * ts->Pcv * h * ts->Pac);
            aus = 1.0 + (3 * pow(T, 3.0) * d_params_const.Pepsilon * d_params_const.Psigma * d_params_const.Pclock * d_params_const.Pcool) / (d_params_const.Prho * d_params_const.Pcv * h * d_params_const.Pac);
            nT = T / pow(aus, 1.0 / 3.0);
            // no solidification
            if (nT > d_params_const.PTsol) SET(ts->ST_next, c, i, j, nT);
            else { // solidification 
                SET(ts->Sz_next, c, i, j, z + h);
                SET(ts->Sh_next, c, i, j, 0.0);
                SET(ts->ST_next, c, i, j, d_params_const.PTsol);
                SET(ts->Mhs, c, i, j, GET(ts->Mhs, c, i, j) + h);
            }
        }
    }