#pragma once
#include "../core/constants.h"
struct ConstantParams {
    int rows, cols;
    double Pclock;
    double emission_time;
    double Pac;
    double PTvent;
    double Pc;
    double _a, _b, _c, _d;
    double Pepsilon;
    double Psigma;
    double Pcool;
    double Prho;
    double Pcv;
    double PTsol;
    int Xi[MOORE_NEIGHBORS];
    int Xj[MOORE_NEIGHBORS];
};

extern __constant__ ConstantParams d_params_const;

extern __constant__ int inflowsIndices[NUMBER_OF_OUTFLOWS];