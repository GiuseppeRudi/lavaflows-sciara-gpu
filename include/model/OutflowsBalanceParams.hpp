#pragma once

struct OutflowsBalanceParams
{
    int r, c;
    int *Xi, *Xj;
    double *Sz, *Sh, *ST;
    double *Sh_next;
    double *ST_next;
    double *Mf;
    double Pc;
    double _a, _b, _c, _d;
};