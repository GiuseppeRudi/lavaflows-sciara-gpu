#pragma once

struct TempSolidifParams {
    int rows, cols;
    double Pepsilon;
    double Psigma;
    double Pclock;
    double Pcool;
    double Prho;
    double Pcv;
    double Pac;
    double PTsol;
    double *Sz;
    double *Sz_next;
    double *Sh;
    double *Sh_next;
    double *ST;
    double *ST_next;
    double *Mf;
    double *Mhs;
    bool *Mb;
};
