#pragma once

constexpr int COLS = 517;
constexpr int ROWS = 378;

constexpr int BLOCK_DIM_X = 8;
constexpr int BLOCK_DIM_Y = 16;

const int GRID_SIZE_X = ceil((float)COLS / BLOCK_DIM_X);
const int GRID_SIZE_Y = ceil((float)ROWS / BLOCK_DIM_Y);

constexpr int TILE_X = BLOCK_DIM_X;
constexpr int TILE_Y = BLOCK_DIM_Y;

constexpr int HALO = 1;

constexpr int TILE_X_HALO = TILE_X + (2 * HALO);
constexpr int TILE_Y_HALO = TILE_Y + (2 * HALO);
