#pragma once

struct OutflowsBalanceParams
{
    int *Xi, *Xj;
    double *Sz, *Sh, *ST;
    double *Sh_next;
    double *ST_next;
    double *Mf;
};