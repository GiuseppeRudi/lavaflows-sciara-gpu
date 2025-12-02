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



void emitLavaAllVents(const LavaEmitParams &p)
{
    for (auto &v : *p.vents) {       
        int i = v.y();
        int j = v.x();

        double th = v.thickness(p.elapsed_time ? *p.elapsed_time: 0.0,   
                              p.Pclock,
                              p.emission_time,
                              p.Pac);
                              
        SET(p.Sh_next, p.cols, i, j,
            GET(p.Sh, p.cols, i, j) + th);

        SET(p.ST_next, p.cols, i, j, p.PTvent);

        *(p.total_emitted_lava) += th;
    }
}

