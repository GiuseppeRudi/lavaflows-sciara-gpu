#pragma once

struct MassBalanceParams {
    int rows, cols;
    int *Xi;
    int *Xj;
    double *Sh;
    double *Sh_next;
    double *ST;
    double *ST_next;
    double *Mf;
};