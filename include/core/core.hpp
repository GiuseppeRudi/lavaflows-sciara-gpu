#include <stdbool.h>
#include "../../include/model/vent.h"
#include "../../include/model/LavaEmitParams.hpp"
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


void emitLava(
    int i,
    int j,
    int r,
    int c,
    vector<TVent> &vent,
    double elapsed_time,
    double Pclock,
    double emission_time,
    double &total_emitted_lava,
    double Pac,
    double PTvent,
    double *Sh,
    double *Sh_next,
    double *ST_next);


void emitLavaAllVents(
    const LavaEmitParams &p,
    std::vector<TVent> &vents,
    double elapsed_time,
    double &total_emitted_lava);