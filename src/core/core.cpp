#include <stdbool.h>
#include "../../include/model/LavaEmitParams.hpp"
#include "../../include/core/core.hpp"
#include <vector>
#include <cmath>
#include "../../include/core/buffer.h"
#include "../../include/model/vent.h"
#include "../../include/model/TempSolidifParams.hpp"
#include <iostream>
using namespace std;


void computeNewTemperatureAndSolidification(const TempSolidifParams &ts, int i, int j) {
  double nT, aus;
  double z = GET(ts.Sz, ts.cols, i, j);
  double h = GET(ts.Sh, ts.cols, i, j);
  double T = GET(ts.ST, ts.cols, i, j);
  if (h > 0 && GET(ts.Mb, ts.cols, i, j) == false) {
    aus = 1.0 + (3 * pow(T, 3.0) * ts.Pepsilon * ts.Psigma * ts.Pclock * ts.Pcool) / (ts.Prho * ts.Pcv * h * ts.Pac);
    nT = T / pow(aus, 1.0 / 3.0);
    // no solidification
    if (nT > ts.PTsol) SET(ts.ST_next, ts.cols, i, j, nT);
    else { // solidification 
      SET(ts.Sz_next, ts.cols, i, j, z + h);
      SET(ts.Sh_next, ts.cols, i, j, 0.0);
      SET(ts.ST_next, ts.cols, i, j, ts.PTsol);
      SET(ts.Mhs, ts.cols, i, j, GET(ts.Mhs, ts.cols, i, j) + h);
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

        SET(p.Sh_next, p.cols, i, j, GET(p.Sh, p.cols, i, j) + th);
        SET(p.ST_next, p.cols, i, j, p.PTvent);

        total_emitted_lava += th;
    }
}
