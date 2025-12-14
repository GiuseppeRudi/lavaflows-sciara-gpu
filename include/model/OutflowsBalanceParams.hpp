#pragma once

struct OutflowsBalanceParams
{
    double *Sz, *Sh, *ST;
    double *Sh_next;
    double *ST_next;
    double *Mf;
};