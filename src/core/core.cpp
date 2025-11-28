#include <stdbool.h>
#include "../../include/model/LavaEmitParams.hpp"
#include "../../include/core/core.hpp"
#include <vector>
#include <cmath>
#include "../../include/core/buffer.h"
#include "../../include/model/vent.h"
#include <iostream>
using namespace std;


void computeNewTemperatureAndSolidification(
    int i,
    int j,
    int r,
    int c,
    double Pepsilon,
    double Psigma,
    double Pclock,
    double Pcool,
    double Prho,
    double Pcv,
    double Pac,
    double PTsol,
    double *Sz,
    double *Sz_next,
    double *Sh,
    double *Sh_next,
    double *ST,
    double *ST_next,
    double *Mf,
    double *Mhs,
    bool *Mb)
{
  double nT, aus;
  double z = GET(Sz, c, i, j);
  double h = GET(Sh, c, i, j);
  double T = GET(ST, c, i, j);

  if (h > 0 && GET(Mb, c, i, j) == false)
  {
    aus = 1.0 + (3 * pow(T, 3.0) * Pepsilon * Psigma * Pclock * Pcool) / (Prho * Pcv * h * Pac);
    nT = T / pow(aus, 1.0 / 3.0);

    if (nT > PTsol) // no solidification
      SET(ST_next, c, i, j, nT);
    else // solidification
    {
      SET(Sz_next, c, i, j, z + h);
      SET(Sh_next, c, i, j, 0.0);
      SET(ST_next, c, i, j, PTsol);
      SET(Mhs, c, i, j, GET(Mhs, c, i, j) + h);
    }
  }
}



void boundaryConditions(int i, int j,
                        int r,
                        int c,
                        double *Mf,
                        bool *Mb,
                        double *Sh,
                        double *Sh_next,
                        double *ST,
                        double *ST_next)
{
  return;
  if (GET(Mb, c, i, j))
  {
    SET(Sh_next, c, i, j, 0.0);
    SET(ST_next, c, i, j, 0.0);
  }
}

double reduceAdd(int r, int c, double *buffer)
{
  double sum = 0.0;
  for (int i = 0; i < r; i++)
    for (int j = 0; j < c; j++)
      sum += GET(buffer, c, i, j);

  return sum;
}



void emitLavaAllVents(
    const LavaEmitParams &p,
    std::vector<TVent> &vents,
    double elapsed_time,
    double &total_emitted_lava)
{
    for (auto &v : vents) {
        int i = v.y();
        int j = v.x();

        double th = v.thickness(elapsed_time, p.Pclock, p.emission_time, p.Pac);

        SET(p.Sh_next, p.cols, i, j,
            GET(p.Sh, p.cols, i, j) + th);
        SET(p.ST_next, p.cols, i, j, p.PTvent);

        total_emitted_lava += th;
    }
}
