#include "../../include/model/ConstantParams.cuh"

__constant__ ConstantParams d_params_const;

__constant__ int inflowsIndices[NUMBER_OF_OUTFLOWS];