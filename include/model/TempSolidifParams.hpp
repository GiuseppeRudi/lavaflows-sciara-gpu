#pragma once

struct TempSolidifParams {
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
