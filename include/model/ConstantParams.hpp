#pragma once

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
};


extern __constant__ ConstantParams d_params_const;
