#include <stdbool.h>
#include "../../include/model/TempSolidifParams.hpp"
#include <vector>
using namespace std;

void computeNewTemperatureAndSolidification(
    const TempSolidifParams &ts,
    int i,
    int j);


void boundaryConditions(int i, int j,
                        int r,
                        int c,
                        double *Mf,
                        bool *Mb,
                        double *Sh,
                        double *Sh_next,
                        double *ST,
                        double *ST_next);

double reduceAdd(int r, int c, double *buffer);
